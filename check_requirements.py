"""
Measure the xnorchess bot against the Kaggle FIDE & Google Efficient Chess AI
Challenge limits and print PASS/FAIL with the percentage of each limit used.

    python3 check_requirements.py [--config configs/<name>.yml] [--model path.pt] [--plies N]

Limits: 64 KiB compressed submission, 5 MiB RAM, one 2.2 GHz core, 10 s per game
+ 0.1 s simple delay per move.

What it measures:
  1. Size:  (a) the network packed as bits (what a C++ engine would embed),
            (b) a pure-Python submission: the bot's .py files + packed weights,
            (c) the PyTorch install the Python bot needs at run time.
  2. RAM:   peak resident memory (VmHWM) of uci.py while it plays N plies
            with a Kaggle clock, sampled from /proc.
  3. Time:  average thinking time per move and network evaluations per second.
"""
import settings
settings.use_config_from_argv()

import argparse
import io
import lzma
import os
import subprocess
import sys
import tarfile
import threading
import time

import chess

from settings import config, PROJECT_DIR

KIB = 1024
SIZE_LIMIT = 64 * KIB
RAM_LIMIT_KB = 5 * 1024
PLAY_FILES = ["uci.py", "MCTS.py", "encoder.py", "alpha_net.py", "resnet.py", "xnor_cnn.py",
              "settings.py", "debug_dump.py", "model_io.py", "config.yml"]


def xz(data):
    return len(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))


def dir_size(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def python_submission_size(payload):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tar:
        for name in PLAY_FILES:
            tar.add(os.path.join(PROJECT_DIR, name), arcname=name)
        info = tarfile.TarInfo("weights.bin")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    return xz(buf.getvalue())


def vm_hwm_kb(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        pass
    return 0


def play_and_measure(model_path, plies):
    """Run uci.py, let it play `plies` moves against itself on a Kaggle clock."""
    cmd = [sys.executable, os.path.join(PROJECT_DIR, "uci.py")]
    if model_path:
        cmd += ["--model", model_path]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                            cwd=PROJECT_DIR, env=os.environ.copy())
    peak = [0]
    done = threading.Event()

    def sample():
        while not done.is_set():
            peak[0] = max(peak[0], vm_hwm_kb(proc.pid))
            time.sleep(0.02)
    threading.Thread(target=sample, daemon=True).start()

    def send(line):
        proc.stdin.write(line + "\n")
        proc.stdin.flush()

    def read_until(prefix):
        lines = []
        for line in proc.stdout:
            lines.append(line.strip())
            if line.startswith(prefix):
                return lines
        raise RuntimeError("uci.py exited early:\n" + "\n".join(lines))

    send("uci")
    read_until("uciok")
    send("isready")
    read_until("readyok")
    board = chess.Board()
    clock = {chess.WHITE: 10.0, chess.BLACK: 10.0}
    times, nps = [], []
    for _ in range(plies):
        if board.is_game_over():
            break
        moves = " ".join(m.uci() for m in board.move_stack)
        send("position startpos" + (f" moves {moves}" if moves else ""))
        send(f"go wtime {int(clock[chess.WHITE] * 1000)} btime {int(clock[chess.BLACK] * 1000)} "
             f"winc 0 binc 0")
        t0 = time.perf_counter()
        lines = read_until("bestmove")
        spent = time.perf_counter() - t0
        times.append(spent)
        clock[board.turn] -= max(0.0, spent - 0.1)
        for line in lines:
            if line.startswith("info") and " nps " in line:
                nps.append(int(line.split(" nps ")[1].split()[0]))
        board.push_uci(lines[-1].split()[1])
    send("quit")
    proc.wait(timeout=30)
    done.set()
    return max(peak[0], vm_hwm_kb(proc.pid)), times, nps


def row(name, limit, value, used, ok):
    print(f"{name:52s} {limit:>10s} {value:>14s} {used:>9s}   {'PASS' if ok else 'FAIL'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--model")
    parser.add_argument("--plies", type=int, default=10, help="moves played for the RAM/time test")
    args = parser.parse_args()

    import torch
    from export_weights import pack
    from model_io import load_model

    model_path = args.model or config["model"]
    print(f"model:  {model_path}\nconfig: {config['_config_file']}\n")
    payload, _ = pack(load_model(model_path))
    weights_xz = xz(payload)
    py_sub = python_submission_size(payload)
    torch_bytes = dir_size(os.path.dirname(torch.__file__))

    print("measuring RAM and speed while the bot plays "
          f"{args.plies} moves on a 10 s + 0.1 s clock ...")
    peak_kb, times, nps = play_and_measure(args.model, args.plies)
    avg_t = sum(times) / max(len(times), 1)
    avg_nps = sum(nps) / max(len(nps), 1)

    print(f"\n{'requirement':52s} {'limit':>10s} {'measured':>14s} {'% limit':>9s}   verdict")
    print("-" * 100)
    row("network weights, packed bits, xz (C++ port payload)", "64 KiB",
        f"{weights_xz / KIB:.1f} KiB", f"{weights_xz / SIZE_LIMIT:.0%}", weights_xz <= SIZE_LIMIT)
    row("Python bot: .py files + packed weights, xz", "64 KiB",
        f"{py_sub / KIB:.1f} KiB", f"{py_sub / SIZE_LIMIT:.0%}", py_sub <= SIZE_LIMIT)
    row("  ... plus the PyTorch it imports at run time", "64 KiB",
        f"{torch_bytes / 2**20:.0f} MiB", f"{torch_bytes / SIZE_LIMIT:.0%}", False)
    row("RAM: peak resident memory of the Python bot", "5 MiB",
        f"{peak_kb / 1024:.1f} MiB", f"{peak_kb / RAM_LIMIT_KB:.0%}", peak_kb <= RAM_LIMIT_KB)
    budget = 10.0 / 30 + 0.1      # ~30 moves from a 10 s clock + the free 0.1 s delay
    row("time: average thinking time per move (10 s game)", f"~{budget:.2f} s",
        f"{avg_t:.2f} s", f"{avg_t / budget:.0%}", avg_t <= budget * 1.1)
    print("-" * 100)
    print(f"speed: {avg_nps:,.0f} network evaluations/s on {config['uci_torch_threads']} thread(s) "
          f"(linrock's engine searches ~1-3 million positions/s on one core)")
    print("\nReading the table: the network itself fits the size budget, but the Python bot "
          "cannot be submitted\nas is -- the interpreter + PyTorch use far more than 5 MiB of RAM "
          "and are not part of the 64 KiB.\nPassing everything requires the C++ port (cpp/) "
          "embedding the packed weights.")


if __name__ == "__main__":
    main()
