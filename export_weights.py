"""
Pack a trained network into the compact binary format a C++ engine would embed,
report its size against the 64 KiB budget, and check that the packed weights
still play the same moves.

    python3 export_weights.py [--config configs/<name>.yml] [--model path.pt] [--out file.bin]

Format (little-endian):
    header: b"XNC1" + 20 x uint16 architecture fields (arch_header below), so the
            C engine (c/xnorc, c/package.sh) knows the network shape
    then the layers in network order:
    binary layer (XNORConv2d / XNORLinear):
        alpha   float16[out]                per-output-channel scale
        signs   bits[out * fan_in]          1 = +alpha, 0 = -alpha (8 weights per byte)
        bias    float16[out]                if the layer has one
    full-precision conv / linear (xnor_net False or full_precision_first_last):
        scale   float16[out]                symmetric int8 quantisation per output channel
        weights int8[out * fan_in]
        bias    float16[out]                if present
    batch norm: folded to y = x * s + t
        s, t    float16[channels] each

This replaces the 6-bits-per-character text format of bits_to_text.py: raw bits
are 25 % smaller before compression and ~5 % smaller after xz/7z.
"""
import settings
settings.use_config_from_argv()

import argparse
import copy
import lzma
import os
import random

import chess
import numpy as np
import torch
import torch.nn as nn

import encoder
from model_io import load_model
from settings import config
from xnor_cnn import XNORConv2d, XNORLinear

KIB = 1024
BUDGET = 64 * KIB
MAGIC = b"XNC1"


def arch_header():
    """20 little-endian uint16 fields describing the network (same order as c/src/net.c)."""
    fc = config.get("policy_head", "conv") == "fc"
    pk = config.get("policy_fc_conv_kernel_size", 1) if fc else config["policy_conv_kernel_size"]
    xnor = int(bool(config["xnor_net"]))
    fields = [1, xnor, int(bool(config.get("full_precision_first_last", False))), int(fc),
              config["num_blocks"], config["num_filters"], config["input_planes"],
              config["alpha_kernel_size"], config["resnet_kernel_size"],
              int(bool(config.get("resnet_batchnorm", True))), config["value_conv_kernel_size"],
              config["value_conv_output_channels"], config["value_linear_mid"],
              config["value_linear_out"], pk, config["policy_conv_output_channels"],
              config["policy_linear_output_channels"], xnor, 0, 0]
    return MAGIC + np.array(fields, dtype="<u2").tobytes()


def layers_in_order(model):
    out = []
    for name, m in model.named_modules():
        if isinstance(m, (XNORConv2d, XNORLinear)):
            out.append((name, m))
        elif isinstance(m, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            parent = name.rsplit(".", 1)[0] if "." in name else ""
            owner = model.get_submodule(parent) if parent else model
            if isinstance(owner, (XNORConv2d, XNORLinear)):
                continue            # the inner layer of a binary layer
            out.append((name, m))
    return out


def warm_up(model):
    """One eval forward so binary layers compute (and cache) sign(W) * alpha."""
    with torch.no_grad():
        model(torch.zeros(1, 16, 8, 8), policyMask=torch.ones(1, 72, 8, 8))


def pack(model):
    warm_up(model)
    parts, table = [arch_header()], []
    for name, m in layers_in_order(model):
        if isinstance(m, (XNORConv2d, XNORLinear)):
            inner = m.conv if isinstance(m, XNORConv2d) else m.linear
            w = inner.weight.detach().reshape(inner.weight.shape[0], -1).numpy()
            alpha = np.abs(w).mean(axis=1).astype("<f2")
            bits = np.packbits((w >= 0).reshape(-1).astype(np.uint8))
            blob = alpha.tobytes() + bits.tobytes()
            if inner.bias is not None:
                blob += inner.bias.detach().numpy().astype("<f2").tobytes()
            table.append((name, "binary", w.size, len(blob)))
        elif isinstance(m, (nn.Conv2d, nn.Linear)):
            w = m.weight.detach().reshape(m.weight.shape[0], -1).numpy()
            scale = np.maximum(np.abs(w).max(axis=1), 1e-12) / 127.0
            q = np.clip(np.round(w / scale[:, None]), -127, 127).astype(np.int8)
            blob = scale.astype("<f2").tobytes() + q.tobytes()
            if m.bias is not None:
                blob += m.bias.detach().numpy().astype("<f2").tobytes()
            table.append((name, "int8", w.size, len(blob)))
        else:   # BatchNorm2d
            s = (m.weight / torch.sqrt(m.running_var + m.eps)).detach().numpy()
            t = (m.bias.detach() - m.running_mean * torch.from_numpy(s)).numpy()
            blob = s.astype("<f2").tobytes() + t.astype("<f2").tobytes()
            table.append((name, "batchnorm", 2 * s.size, len(blob)))
        parts.append(blob)
    return b"".join(parts), table


def unpack_into(model, payload):
    """Inverse of pack(): returns a copy of `model` running on the packed weights."""
    clone = copy.deepcopy(model)
    warm_up(clone)
    pos = len(arch_header()) if payload[:4] == MAGIC else 0

    def take(n):
        nonlocal pos
        chunk = payload[pos:pos + n]
        pos += n
        return chunk

    for name, m in layers_in_order(clone):
        if isinstance(m, (XNORConv2d, XNORLinear)):
            inner = m.conv if isinstance(m, XNORConv2d) else m.linear
            out, n = inner.weight.shape[0], inner.weight.numel()
            alpha = np.frombuffer(take(2 * out), "<f2").astype(np.float32)
            signs = np.unpackbits(np.frombuffer(take((n + 7) // 8), np.uint8))[:n].astype(np.float32) * 2 - 1
            w = signs.reshape(out, -1) * alpha[:, None]
            inner.weight.data.copy_(torch.from_numpy(w).reshape(inner.weight.shape))
            if inner.bias is not None:
                inner.bias.data.copy_(torch.from_numpy(np.frombuffer(take(2 * out), "<f2").astype(np.float32)))
            m._cache_version = m.fp_weights._version      # keep the decoded weights
        elif isinstance(m, (nn.Conv2d, nn.Linear)):
            out, n = m.weight.shape[0], m.weight.numel()
            scale = np.frombuffer(take(2 * out), "<f2").astype(np.float32)
            q = np.frombuffer(take(n), np.int8).astype(np.float32)
            m.weight.data.copy_(torch.from_numpy(q.reshape(out, -1) * scale[:, None]).reshape(m.weight.shape))
            if m.bias is not None:
                m.bias.data.copy_(torch.from_numpy(np.frombuffer(take(2 * out), "<f2").astype(np.float32)))
        else:
            c = m.weight.numel()
            s = np.frombuffer(take(2 * c), "<f2").astype(np.float32)
            t = np.frombuffer(take(2 * c), "<f2").astype(np.float32)
            m.weight.data.copy_(torch.from_numpy(s))
            m.bias.data.copy_(torch.from_numpy(t))
            m.running_mean.zero_()
            m.running_var.fill_(1.0 - m.eps)
    assert pos == len(payload), "payload size mismatch"
    return clone


def compare(model, packed, n_positions=300, seed=0):
    rnd = random.Random(seed)
    boards = []
    while len(boards) < n_positions:
        b = chess.Board()
        for _ in range(rnd.randint(0, 60)):
            if b.is_game_over():
                break
            b.push(rnd.choice(list(b.legal_moves)))
        if not b.is_game_over():
            boards.append(b)
    v1, p1 = encoder.callNeuralNetworkBatched(boards, model)
    v2, p2 = encoder.callNeuralNetworkBatched(boards, packed)
    same = np.mean([np.argmax(a) == np.argmax(b) for a, b in zip(p1, p2)])
    return float(np.max(np.abs(v1 - v2))), float(same)


def xz_size(data):
    return len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--model")
    parser.add_argument("--out", help="output file (default: <model>.packed.bin)")
    args = parser.parse_args()

    model_path = args.model or config["model"]
    model = load_model(model_path)
    payload, table = pack(model)
    out = args.out or os.path.splitext(model_path)[0] + ".packed.bin"
    with open(out, "wb") as f:
        f.write(payload)

    print(f"{'layer':42s} {'format':9s} {'values':>9s} {'bytes':>8s}")
    for name, kind, n, size in table:
        print(f"{name:42s} {kind:9s} {n:9,d} {size:8,d}")
    packed_xz = xz_size(payload)
    print(f"\npacked weights: {len(payload):,} bytes raw, {packed_xz:,} bytes xz-compressed "
          f"= {packed_xz / BUDGET:.1%} of the 64 KiB submission budget")
    print(f"written to {out}")

    with torch.no_grad():
        dv, same = compare(model, unpack_into(model, payload))
    print(f"check: packed vs original network on 300 positions -> same best move {same:.1%}, "
          f"max value difference {dv:.4f}")


if __name__ == "__main__":
    main()
