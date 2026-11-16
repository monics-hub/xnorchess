"""
Convert a PyTorch checkpoint (train.py) into a C training checkpoint (.ckpt), so
the C bot can play it at full precision, keep training it, or be compared with
it layer by layer.

    ./xnor.sh c/tools/pt_to_ckpt.py [--config configs/<name>.yml] [--model x.pt] [--out x.ckpt]

The config must describe the checkpoint's architecture (as for every Python
script). The Adam state is not converted: continuing in C restarts the
optimizer moments (like load_from_existing_model).
For playing only, export_weights.py's .packed.bin is enough (and smaller).
"""
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

import settings  # noqa: E402
settings.use_config_from_argv()

import argparse  # noqa: E402
import struct  # noqa: E402

import numpy as np  # noqa: E402

from export_weights import arch_header  # noqa: E402
from model_io import load_model  # noqa: E402
from settings import config  # noqa: E402


def c_tensors(model):
    """state_dict entries the C network has (no shadow weights, no counters)."""
    state = model.state_dict()
    out = []
    for name, t in state.items():
        if name.endswith("num_batches_tracked"):
            continue
        prefix = name.rsplit(".", 2)[0] if name.count(".") >= 2 else ""
        if (name.endswith(".conv.weight") or name.endswith(".linear.weight")) and prefix + ".fp_weights" in state:
            continue                     # sign(W) * alpha copy of fp_weights, recomputed in C
        out.append((name, t.detach().cpu().float().numpy().reshape(-1)))
    return out


def write_ckpt(path, model, epoch=0, step=0):
    tensors = c_tensors(model)
    with open(path + ".tmp", "wb") as f:
        f.write(b"XNCK" + struct.pack("<I", 1))
        f.write(arch_header()[4:])
        f.write(struct.pack("<iqq", epoch, 0, step))
        f.write(struct.pack("<I", len(tensors)))
        for name, data in tensors:
            raw = name.encode()
            f.write(struct.pack("<H", len(raw)) + raw + struct.pack("<QB", data.size, 0))
            f.write(data.astype("<f4").tobytes())
    os.replace(path + ".tmp", path)
    return len(tensors)


def read_ckpt(path):
    """C checkpoint -> (header fields, {name: (data, adam_m, adam_v)})."""
    with open(path, "rb") as f:
        buf = f.read()
    assert buf[:4] == b"XNCK", "not a C checkpoint"
    pos = 8
    arch = np.frombuffer(buf, "<u2", 20, pos)
    pos += 40
    epoch, batch, step = struct.unpack_from("<iqq", buf, pos)
    pos += 20
    (count,) = struct.unpack_from("<I", buf, pos)
    pos += 4
    out = {}
    for _ in range(count):
        (ln,) = struct.unpack_from("<H", buf, pos)
        pos += 2
        name = buf[pos:pos + ln].decode()
        pos += ln
        n, adam = struct.unpack_from("<QB", buf, pos)
        pos += 9
        data = np.frombuffer(buf, "<f4", n, pos).copy()
        pos += 4 * n
        m = v = None
        if adam:
            m = np.frombuffer(buf, "<f4", n, pos).copy()
            v = np.frombuffer(buf, "<f4", n, pos + 4 * n).copy()
            pos += 8 * n
        out[name] = (data, m, v)
    return dict(arch=arch, epoch=epoch, batch=batch, step=step), out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--model", help="PyTorch checkpoint (default: `model` in the config)")
    parser.add_argument("--out", help="output .ckpt (default: next to the .pt)")
    args = parser.parse_args()
    src = args.model or config["model"]
    model = load_model(src, eval_mode=False)
    out = args.out or os.path.splitext(src)[0] + ".ckpt"
    n = write_ckpt(out, model)
    print(f"wrote {out}: {n} tensors from {src}")
    print(f"play it with:  c/xnorc play --model {out}")


if __name__ == "__main__":
    main()
