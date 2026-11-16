"""
Step 1 of training: turn the CCRL PGN files into compact training files.

    python3 prepare_ccrl.py [--config configs/<name>.yml] [--split train|test|both]

Reads   <dataset_dir>/train/*.pgn and <dataset_dir>/test/*.pgn
Writes  <prepared_dir>/train.bin, <prepared_dir>/test.bin (+ .json summaries)

Every game is replayed once; `positions_per_game` positions are sampled from it
(0 = all of them) and stored as 32-byte records (see CCRLDataset.py). With
max_train_games / max_test_games > 0, games are taken evenly from every file.
"""
import settings
settings.use_config_from_argv()

import argparse
import json
import math
import os
import random
import re
import time
from multiprocessing import Pool

import chess
import chess.pgn
import numpy as np

import encoder
from CCRLDataset import RECORD, pack
from settings import config

RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}


def numeric_key(name):
    m = re.match(r"(\d+)", name)
    return (int(m.group(1)) if m else 1 << 30, name)


def process_file(job):
    """Worker: one PGN file -> numpy array of records."""
    path, max_games, per_game, skip, seed = job
    rnd = random.Random(seed)
    out = []
    games = skipped = 0
    with open(path, "r", errors="replace") as fh:
        while max_games is None or games < max_games:
            game = chess.pgn.read_game(fh)
            if game is None:
                break
            winner = RESULTS.get(game.headers.get("Result", "*"))
            if winner is None or game.errors:
                skipped += 1
                continue
            moves = list(game.mainline_moves())
            candidates = list(range(skip, len(moves)))
            if not candidates:
                skipped += 1
                continue
            games += 1
            if per_game and per_game < len(candidates):
                chosen = set(rnd.sample(candidates, per_game))
            else:
                chosen = set(candidates)
            board = game.board()
            for ply, move in enumerate(moves):
                if ply in chosen:
                    b, m, w = board, move, winner
                    if not board.turn:          # side to move's point of view
                        b, m, w = board.mirror(), encoder.mirrorMove(move), -winner
                    plane, rank, file = encoder.moveToIdx(m)
                    out.append(pack(b, plane * 64 + rank * 8 + file, w, ply))
                board.push(move)
    return np.array(out, dtype=RECORD), games, skipped


def prepare(split, max_games):
    src = os.path.join(config["dataset_dir"], split)
    if not os.path.isdir(src):
        raise SystemExit(f"Dataset folder not found: {src}\n"
                         f"Set dataset_dir in {config['_config_file']}")
    files = sorted((f for f in os.listdir(src) if f.endswith(".pgn")), key=numeric_key)
    per_file = math.ceil(max_games / len(files)) if max_games else None
    per_game = int(config["positions_per_game"])
    skip = int(config["skip_opening_plies"])
    seed = int(config.get("seed", 1))
    jobs = [(os.path.join(src, f), per_file, per_game, skip, seed * 100003 + i)
            for i, f in enumerate(files)]

    os.makedirs(config["prepared_dir"], exist_ok=True)
    out_path = os.path.join(config["prepared_dir"], f"{split}.bin")
    tmp_path = out_path + ".part"
    total_pos = total_games = total_skipped = 0
    start = time.time()
    with open(tmp_path, "wb") as out, Pool(int(config["prepare_workers"])) as pool:
        for i, (records, games, skipped) in enumerate(pool.imap(process_file, jobs), 1):
            records.tofile(out)
            total_pos += len(records)
            total_games += games
            total_skipped += skipped
            elapsed = time.time() - start
            eta = elapsed / i * (len(jobs) - i)
            print(f"[{split}] file {i}/{len(jobs)}  games {total_games:,}  positions {total_pos:,}  "
                  f"{elapsed/60:.1f} min elapsed, ~{eta/60:.1f} min left", flush=True)
    os.replace(tmp_path, out_path)
    summary = dict(split=split, games=total_games, skipped_games=total_skipped,
                   positions=total_pos, bytes=os.path.getsize(out_path),
                   positions_per_game=per_game, skip_opening_plies=skip,
                   max_games=max_games, source=src, minutes=round((time.time() - start) / 60, 1))
    with open(out_path.replace(".bin", ".json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[{split}] wrote {out_path}: {total_pos:,} positions from {total_games:,} games "
          f"({summary['bytes'] / 1e9:.2f} GB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", help="config file (default: config.yml)")
    parser.add_argument("--split", choices=["train", "test", "both"], default="both")
    args = parser.parse_args()
    print(f"config: {config['_config_file']}")
    if args.split in ("test", "both"):
        prepare("test", int(config["max_test_games"]))
    if args.split in ("train", "both"):
        prepare("train", int(config["max_train_games"]))


if __name__ == "__main__":
    main()
