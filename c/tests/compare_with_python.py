"""
Checks that the C port computes the same thing as the PyTorch code.

    ./xnor.sh c/tests/compare_with_python.py [--config configs/<name>.yml] [--model x.pt]

1. inference : value and policy logits of random positions, PyTorch vs C, from
               the same full-precision weights (.pt -> .ckpt)
2. packed    : same with the float16/bit-packed weights (export_weights.py format)
3. training  : one training step on the same batch of prepared positions:
               losses, gradients (Adam first moment), batch-norm statistics and
               updated weights, PyTorch vs C

Without --model it uses `model` from the config if it exists, otherwise a freshly
initialised network. Needs c/bin/xnorc (built by c/xnorc) and, for part 3,
prepared data (<prepared_dir>/test.bin). Writes only to a temporary folder.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "tools")))

import settings  # noqa: E402
settings.use_config_from_argv()

import argparse  # noqa: E402
import random  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402

import chess  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import encoder  # noqa: E402
import train as pytrain  # noqa: E402
from CCRLDataset import PreparedPositions  # noqa: E402
from export_weights import pack, unpack_into  # noqa: E402
from model_io import build_model, load_model  # noqa: E402
from pt_to_ckpt import read_ckpt, write_ckpt  # noqa: E402
from settings import config  # noqa: E402

XNORC = os.path.abspath(os.path.join(HERE, "..", "bin", "xnorc"))


def random_boards(n, seed=0):
    rnd = random.Random(seed)
    boards = []
    while len(boards) < n:
        b = chess.Board()
        for _ in range(rnd.randint(0, 80)):
            if b.is_game_over():
                break
            b.push(rnd.choice(list(b.legal_moves)))
        if not b.is_game_over():
            boards.append(b)
    return boards


def python_outputs(model, boards):
    out = []
    with torch.no_grad():
        for b in boards:
            planes, _ = encoder.encodePositionForInference(b)
            value, logits = model.forward_raw(torch.from_numpy(planes)[None])
            moves = {}
            for m in b.legal_moves:
                mm = encoder.mirrorMove(m) if not b.turn else m
                p, r, f = encoder.moveToIdx(mm)
                moves[m.uci()] = float(logits[0, p * 64 + r * 8 + f])
            out.append((float(value[0, 0]), moves))
    return out


def c_outputs(weights, boards):
    cmd = [XNORC, "eval", "--model", weights] + [b.fen() for b in boards]
    lines = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().splitlines()
    out = []
    for line in lines:
        parts = line.split()
        moves = {}
        for item in parts[2:]:
            u, l = item.split(":")
            moves[u] = float(l)
        out.append((float(parts[1]), moves))
    return out


def compare_outputs(name, py, c):
    dv = max(abs(a[0] - b[0]) for a, b in zip(py, c))
    dl = max(abs(a[1][u] - b[1][u]) for a, b in zip(py, c) for u in a[1])
    same = np.mean([max(a[1], key=a[1].get) == max(b[1], key=b[1].get) for a, b in zip(py, c)])
    ok = dv < 1e-3 and dl < 1e-2 and same > 0.97
    print(f"{name:10s} {len(py)} positions: max |value diff| {dv:.2e}, max |logit diff| {dl:.2e}, "
          f"same best move {same:.1%}  -> {'OK' if ok else 'DIFFERENT'}")
    return ok


def training_step(src_model, tmp):
    data_path = os.path.join(config["prepared_dir"], "test.bin")
    if not os.path.exists(data_path):
        print("training   skipped: no prepared data (run prepare first)")
        return True
    data = PreparedPositions(data_path)
    B = 64
    idx = np.arange(B)
    lr = float(config["learning_rate"])
    before = os.path.join(tmp, "before.ckpt")
    after = os.path.join(tmp, "after_c.ckpt")
    write_ckpt(before, src_model)

    # PyTorch
    model = build_model()
    model.load_state_dict(src_model.state_dict())
    opt = pytrain.make_optimizer(model)
    v_loss, p_loss, _ = pytrain.train_step(model, opt, data.batch(idx), float(config["value_loss_weight"]))
    names = {id(p): n for n, p in model.named_parameters()}
    state = model.state_dict()

    # C
    res = subprocess.run([XNORC, "trainstep", before, after, str(lr), "test"] + [str(i) for i in idx],
                         check=True, capture_output=True, text=True).stdout.split()
    c_v, c_p = float(res[1]), float(res[3])
    _, c = read_ckpt(after)

    print(f"training   losses: value PyTorch {v_loss:.6f} C {c_v:.6f} | policy PyTorch {p_loss:.6f} C {c_p:.6f}")
    worst_g, worst_w, worst_bn, worst_name = 0.0, 0.0, 0.0, ""
    params = [p for group in opt.param_groups for p in group["params"]]
    # biases feeding a batch norm have a zero gradient (pure rounding noise): compare
    # every tensor relative to at least 1e-3 of the largest gradient of the network
    floor = 1e-3 * max(float(opt.state[p]["exp_avg"].abs().max()) for p in params)
    for group in opt.param_groups:
        for p in group["params"]:
            name = names[id(p)]
            m_py = opt.state[p]["exp_avg"].detach().numpy().reshape(-1)
            m_c = c[name][1]
            scale = max(np.abs(m_py).max(), floor)
            err = float(np.abs(m_py - m_c).max() / scale)
            if err > worst_g:
                worst_g, worst_name = err, name
            w_py = p.detach().numpy().reshape(-1)
            worst_w = max(worst_w, float(np.abs(w_py - c[name][0]).max()))
    for name, t in state.items():
        if "running_" in name:
            worst_bn = max(worst_bn, float(np.abs(t.numpy().reshape(-1) - c[name][0]).max()))
    ok_loss = abs(v_loss - c_v) < 1e-4 * max(1, v_loss) and abs(p_loss - c_p) < 1e-4 * max(1, p_loss)
    print(f"           gradients: worst difference {worst_g:.2e} of each tensor's largest gradient ({worst_name})")
    print(f"           batch-norm running stats: max diff {worst_bn:.2e}; "
          f"updated weights: max diff {worst_w:.2e} (Adam's first step moves each weight by ~lr = {lr:g})")
    ok = ok_loss and worst_g < 2e-2 and worst_bn < 1e-4
    print(f"           -> {'OK' if ok else 'DIFFERENT'}")
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--model")
    parser.add_argument("--positions", type=int, default=100)
    args = parser.parse_args()
    if not os.path.exists(XNORC):
        raise SystemExit(f"{XNORC} not found: build it first with c/xnorc")
    torch.manual_seed(1)
    path = args.model or config["model"]
    if os.path.exists(path):
        model = load_model(path, eval_mode=False)
        print(f"model: {path}")
    else:
        model = build_model()
        print("model: freshly initialised network (no checkpoint at `model`)")
    model.train()
    boards = random_boards(args.positions)
    with tempfile.TemporaryDirectory() as tmp:
        ok = training_step(model, tmp)

        ckpt = os.path.join(tmp, "m.ckpt")
        write_ckpt(ckpt, model)
        ref = build_model()
        ref.load_state_dict(model.state_dict())
        ref.eval()
        ok &= compare_outputs("inference", python_outputs(ref, boards), c_outputs(ckpt, boards))

        payload, _ = pack(ref)
        packed = os.path.join(tmp, "m.packed.bin")
        with open(packed, "wb") as f:
            f.write(payload)
        ok &= compare_outputs("packed", python_outputs(unpack_into(ref, payload), boards), c_outputs(packed, boards))
    print("ALL EQUIVALENT" if ok else "SOME DIFFERENCES (see above)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
