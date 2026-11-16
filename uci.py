"""
UCI engine wrapper for the xnorchess bot (MCTS + binary AlphaZero network).

Lets the bot play in any UCI arena: the minifish browser GUI, harness/match.py
(against linrock's engine), cutechess/fastchess, ...

    python3 uci.py [--config configs/<name>.yml] [--model path.pt]

Supported commands: uci, isready, ucinewgame, setoption (ignored), position,
go [wtime btime winc binc movestogo movetime nodes infinite], stop, quit.
`go nodes N` means N MCTS rollouts (network evaluations), not alpha-beta nodes,
so fixed-node matches against linrock are NOT comparable; use clock matches.

After every move it prints `info string peak_rss_kb=<n>`: the highest resident
memory of this process so far (Kaggle limit: 5 MiB = 5120 kB).
"""
import settings
settings.use_config_from_argv()

import argparse
import math
import resource
import sys
import threading
import time

import chess
import torch

import MCTS
from model_io import load_model
from settings import config

ENGINE_NAME = "xnorchess"


def send(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def peak_rss_kb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss   # kB on Linux


def q_to_cp(q):
    q = min(max(q, 1e-4), 1 - 1e-4)
    return int(round(-400 * math.log10(1 / q - 1)))


class Engine:
    def __init__(self, model_path):
        torch.set_num_threads(int(config["uci_torch_threads"]))
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        self.net = load_model(model_path)
        self.board = chess.Board()
        self.batch = int(config["threads"])
        self.stop_flag = threading.Event()
        self.search_thread = None
        self.lock = threading.Lock()

    # -- position ---------------------------------------------------------
    def set_position(self, tokens):
        if not tokens:
            return
        if tokens[0] == "startpos":
            board, rest = chess.Board(), tokens[1:]
        elif tokens[0] == "fen":
            fen_parts = []
            rest = tokens[1:]
            while rest and rest[0] != "moves":
                fen_parts.append(rest.pop(0))
            board = chess.Board(" ".join(fen_parts))
        else:
            return
        if rest and rest[0] == "moves":
            for uci in rest[1:]:
                board.push_uci(uci)
        self.board = board

    # -- time management --------------------------------------------------
    def budget(self, opts):
        """Seconds to think (None = until stopped) and an optional rollout cap."""
        if "nodes" in opts:
            return None, max(1, opts["nodes"] // self.batch)
        if "movetime" in opts:
            return opts["movetime"] / 1000.0, None
        if "infinite" in opts:
            return None, None
        side = "w" if self.board.turn == chess.WHITE else "b"
        if f"{side}time" in opts:
            left = opts[f"{side}time"] / 1000.0
            inc = opts.get(f"{side}inc", 0) / 1000.0
            moves_to_go = opts.get("movestogo", 30)
            overhead = config["uci_move_overhead_ms"] / 1000.0
            delay = config["uci_kaggle_delay_ms"] / 1000.0
            t = left / max(moves_to_go, 1) + 0.75 * inc + delay
            t = min(t, max(0.0, left - overhead) * 0.5 + delay)
            return max(0.01, t - overhead), None
        return None, int(config["rollouts"])

    # -- search -----------------------------------------------------------
    def search(self, opts):
        board = self.board.copy()
        start = time.perf_counter()
        if board.is_game_over():
            send("bestmove 0000")
            return
        moves = list(board.legal_moves)
        if len(moves) == 1:
            send(f"info string peak_rss_kb={peak_rss_kb()}")
            send(f"bestmove {moves[0].uci()}")
            return
        seconds, max_batches = self.budget(opts)
        with torch.no_grad():
            root = MCTS.Root(board, self.net)
            batches = 0
            while not self.stop_flag.is_set():
                root.parallelRollouts(board.copy(), self.net, self.batch)
                batches += 1
                if max_batches is not None and batches >= max_batches:
                    break
                if seconds is not None and time.perf_counter() - start >= seconds:
                    break
        elapsed = max(time.perf_counter() - start, 1e-6)
        best = root.maxNSelect()
        nodes = int(root.getN())
        send(f"info depth 1 nodes {nodes} nps {int(nodes / elapsed)} time {int(elapsed * 1000)} "
             f"score cp {q_to_cp(root.getQ())} pv {best.getMove().uci()}")
        send(f"info string peak_rss_kb={peak_rss_kb()}")
        send(f"bestmove {best.getMove().uci()}")

    def go(self, tokens):
        opts = {}
        i = 0
        while i < len(tokens):
            key = tokens[i]
            if key in ("wtime", "btime", "winc", "binc", "movestogo", "movetime", "nodes", "depth") \
                    and i + 1 < len(tokens):
                opts[key] = int(float(tokens[i + 1]))
                i += 2
            else:
                opts[key] = True
                i += 1
        self.wait()
        self.stop_flag.clear()
        self.search_thread = threading.Thread(target=self.search, args=(opts,), daemon=True)
        self.search_thread.start()

    def wait(self):
        if self.search_thread is not None:
            self.search_thread.join()
            self.search_thread = None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--model", help="checkpoint (default: `model` in the config)")
    args = parser.parse_args()

    engine = None
    for line in sys.stdin:
        tokens = line.split()
        if not tokens:
            continue
        cmd, rest = tokens[0], tokens[1:]
        if cmd == "uci":
            send(f"id name {ENGINE_NAME} ({config['num_blocks']}x{config['num_filters']}"
                 f"{' xnor' if config['xnor_net'] else ''})")
            send("id author xnorchess")
            send("uciok")
            if engine is None:
                engine = Engine(args.model)
        elif cmd == "isready":
            if engine is None:
                engine = Engine(args.model)
            send("readyok")
        elif cmd == "ucinewgame":
            pass
        elif cmd == "position":
            engine.wait()
            engine.set_position(rest)
        elif cmd == "go":
            engine.go(rest)
        elif cmd == "stop":
            if engine:
                engine.stop_flag.set()
                engine.wait()
        elif cmd == "ponderhit":
            pass
        elif cmd == "quit":
            if engine:
                engine.stop_flag.set()
                engine.wait()
            return
    # input closed without "quit" (e.g. a piped test): finish the running search
    if engine:
        engine.wait()


if __name__ == "__main__":
    main()
