#!/usr/bin/env python3
"""
Measure the C xnorchess bot against the Kaggle FIDE & Google Efficient Chess AI
Challenge limits; print PASS/FAIL and the percentage of each limit used. The same
measurements are taken of linrock's engine (../minifish/src/stockfish) so the two
can be compared under identical conditions.

    c/check_requirements.py [--config configs/<name>.yml] [--model weights] [--plies N]
                            [--no-build] [--no-container]

Limits: 64 KiB compressed submission, 5 MiB RAM, one 2.2 GHz core, 10 s per game
+ 0.1 s simple delay per move.

What it measures:
  1. Size: c/build/submission.tar.gz built by c/package.sh (engine + weights + main.py)
  2. RAM:  peak resident memory (VmHWM) of the submission engine while it plays N
           plies against itself on a Kaggle clock, read from /proc. VmHWM includes
           ~2.5 MB of shared C library pages; the private part (RssAnon) is shown too.
  3. 6 MiB container: the engine plays inside podman/docker with --memory=6m (the
           smallest limit the container runtime accepts) and half a CPU (~2.2 GHz).
  4. Time: thinking time per move vs the clock, and network evaluations per second.
Only Python's standard library is needed (runs on the host).
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CHESS = os.path.dirname(os.path.dirname(HERE))
ENGINE = os.path.join(HERE, "build", "e")
SUBMISSION = os.path.join(HERE, "build", "submission.tar.gz")
LINROCK = os.path.join(CHESS, "minifish", "src", "stockfish")
SIZE_LIMIT = 64 * 1024
RAM_LIMIT_KB = 5 * 1024
BASE_TIME, DELAY = 10.0, 0.1


def proc_status(pid):
    out = {}
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                k, v = line.split(":", 1)
                if k in ("VmHWM", "VmRSS", "RssAnon"):
                    out[k] = int(v.split()[0])
    except OSError:
        pass
    return out


class Engine:
    def __init__(self, cmd):
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def send(self, line):
        self.p.stdin.write(line + "\n")
        self.p.stdin.flush()

    def until(self, prefix, timeout=60):
        lines = []
        t0 = time.time()
        while time.time() - t0 < timeout:
            line = self.p.stdout.readline()
            if not line:
                return None, lines
            lines.append(line.strip())
            if line.startswith(prefix):
                return line.strip(), lines
        return None, lines

    def close(self):
        try:
            self.send("quit")
            self.p.wait(timeout=5)
        except Exception:
            self.p.kill()
        return self.p.returncode


def self_play(cmd, plies, sample_pid=True):
    """Engine plays both sides with Kaggle clocks. Returns measurements."""
    e = Engine(cmd)
    e.send("uci")
    if e.until("uciok")[0] is None:
        return None
    e.send("isready")
    e.until("readyok")
    clock = [BASE_TIME, BASE_TIME]
    moves, times, nps, peak_anon, hwm, alive = [], [], [], 0, 0, True
    for ply in range(plies):
        side = ply % 2
        e.send("position startpos" + (" moves " + " ".join(moves) if moves else ""))
        t0 = time.perf_counter()
        e.send(f"go wtime {int(clock[0] * 1000)} btime {int(clock[1] * 1000)} winc 0 binc 0")
        best, lines = e.until("bestmove", timeout=30)
        dt = time.perf_counter() - t0
        if best is None:
            alive = False
            break
        clock[side] -= max(0.0, dt - DELAY)
        times.append(dt)
        for l in lines:
            m = re.search(r" nps (\d+)", l)
            if m:
                nps.append(int(m.group(1)))
        if sample_pid:
            st = proc_status(e.p.pid)
            peak_anon = max(peak_anon, st.get("RssAnon", 0))
            hwm = max(hwm, st.get("VmHWM", 0))
        mv = best.split()[1]
        if mv in ("0000", "(none)"):
            break
        moves.append(mv)
    code = e.close()
    return dict(moves=len(times), times=times, nps=nps, peak_anon=peak_anon, hwm=hwm,
                alive=alive and code == 0, clock=min(clock))


def runtime():
    for rt in (os.environ.get("CONTAINER_RT"), "podman", "docker"):
        if rt and shutil.which(rt):
            return rt
    return None


def row(name, limit, value, used, ok):
    verdict = "PASS" if ok else ("FAIL" if ok is not None else "-")
    print(f"{name:48s} {limit:>10s} {value:>16s} {used:>9s}   {verdict}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--model")
    ap.add_argument("--plies", type=int, default=30)
    ap.add_argument("--no-build", action="store_true", help="use the existing c/build/ files")
    ap.add_argument("--no-container", action="store_true", help="skip the 6 MiB container test")
    args = ap.parse_args()

    if not args.no_build:
        cmd = [os.path.join(HERE, "package.sh")]
        if args.config:
            cmd += ["--config", args.config]
        if args.model:
            cmd += ["--model", args.model]
        print("building the submission (c/package.sh) ...")
        subprocess.run(cmd, check=True)
    if not os.path.exists(ENGINE) or not os.path.exists(SUBMISSION):
        sys.exit("c/build/e or c/build/submission.tar.gz missing: run c/package.sh")

    print(f"\nmeasuring: the engine plays {args.plies} plies against itself on a {BASE_TIME:g} s + "
          f"{DELAY:g} s delay clock ...")
    ours = self_play([ENGINE], args.plies)
    ref = self_play([LINROCK], args.plies) if os.path.exists(LINROCK) else None

    box = None
    rt = None if args.no_container else runtime()
    if rt:
        print(f"... and inside {rt} with --memory=6m --cpus=0.5 (Kaggle-like) ...")
        box = self_play([rt, "run", "-i", "--rm", "--network=none", "--memory=6m", "--memory-swap=6m",
                         "--cpus=0.5", "-v", f"{os.path.dirname(ENGINE)}:/sub:ro", "minifish-dev", "/sub/e"],
                        min(args.plies, 12), sample_pid=False)

    size = os.path.getsize(SUBMISSION)
    print(f"\n{'requirement':48s} {'limit':>10s} {'measured':>16s} {'% limit':>9s}   verdict")
    print("-" * 98)
    row("submission.tar.gz (engine + weights + main.py)", "64 KiB", f"{size:,} B",
        f"{100 * size / SIZE_LIMIT:.1f}%", size <= SIZE_LIMIT)
    if ours:
        row("RAM peak, VmHWM (incl. shared libc pages)", "5 MiB", f"{ours['hwm']:,} kB",
            f"{100 * ours['hwm'] / RAM_LIMIT_KB:.1f}%", ours["hwm"] <= RAM_LIMIT_KB)
        row("RAM private (RssAnon peak)", "5 MiB", f"{ours['peak_anon']:,} kB",
            f"{100 * ours['peak_anon'] / RAM_LIMIT_KB:.1f}%", ours["peak_anon"] <= RAM_LIMIT_KB)
    if box is not None:
        row("plays inside a 6 MiB container (0.5 CPU)", "6 MiB",
            f"{box['moves']} moves" + ("" if box["alive"] else " (killed)"), "", box["alive"])
    elif rt is None and not args.no_container:
        row("plays inside a 6 MiB container", "6 MiB", "no podman/docker", "", None)
    if ours and ours["times"]:
        avg = sum(ours["times"]) / len(ours["times"])
        budget = BASE_TIME / 30 + DELAY
        row("time per move (average)", f"{budget:.2f} s", f"{avg:.3f} s", f"{100 * avg / budget:.0f}%",
            avg <= budget * 1.05)
        row("clock left at the end (slowest side)", "> 0 s", f"{ours['clock']:.2f} s", "", ours["clock"] > 0)
    print("-" * 98)
    if ours and ours["nps"]:
        print(f"speed: {sum(ours['nps']) / len(ours['nps']):,.0f} network evaluations/s on one core of this machine")
    if ref:
        print(f"\nlinrock's engine measured the same way: VmHWM {ref['hwm']:,} kB "
              f"({100 * ref['hwm'] / RAM_LIMIT_KB:.1f}%), RssAnon {ref['peak_anon']:,} kB, "
              f"{sum(ref['times']) / max(1, len(ref['times'])):.3f} s per move")
        if ours:
            print(f"xnorchess-c vs linrock: VmHWM {ours['hwm'] - ref['hwm']:+,} kB, "
                  f"private memory {ours['peak_anon'] - ref['peak_anon']:+,} kB")
    print("\nNote: Kaggle's 5 MiB limit was 'not exact' (Kaggle's words). linrock's winning engine also "
          "shows a VmHWM\nabove 5,120 kB when measured like this, because VmHWM counts the shared C library; "
          "compare the two\nengines under the same measurement and use the 6 MiB container test as the practical check.")


if __name__ == "__main__":
    main()
