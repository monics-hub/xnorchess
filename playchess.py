"""
Play in the terminal against the bot (or watch it play itself).

    python3 playchess.py [--config configs/<name>.yml] [--model path.pt]
                         [--mode h|s|p] [--color w|b] [--rollouts N] [--verbose]

Defaults come from the PLAYING section of the config. Enter your moves in UCI
notation (e2e4, e7e8q). For a graphical board and matches against linrock's
engine use uci.py through the minifish arena (see MANUAL.md).
"""
import settings
settings.use_config_from_argv()

import argparse
import time

import chess
import torch

import MCTS
from model_io import load_model
from settings import config


def parseColor(colorString):
    """
    Maps 'w' to True and 'b' to False.
    Args:
        colorString (string) a string representing white or black
    """
    if colorString in ("w", "W"):
        return True
    if colorString in ("b", "B"):
        return False
    raise SystemExit(f"Unrecognized color {colorString!r}: use w or b")


def think(board, net, num_rollouts, num_threads, verbose):
    """MCTS search from `board`; returns the most visited move."""
    starttime = time.perf_counter()
    with torch.no_grad():
        root = MCTS.Root(board, net)
        for _ in range(num_rollouts):
            root.parallelRollouts(board.copy(), net, num_threads)
    elapsed = time.perf_counter() - starttime
    if verbose:
        N = root.getN()
        print(root.getStatisticsString())
        print('total rollouts {} Q {:0.3f} duplicate paths {} elapsed {:0.2f} nps {:0.2f}'.format(
            int(N), root.getQ(), root.same_paths, elapsed, N / elapsed))
    return root.maxNSelect().getMove()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config")
    parser.add_argument("--model", help="checkpoint (default: `model` in the config)")
    parser.add_argument("--mode", choices=["h", "s", "p"], default=config["mode"])
    parser.add_argument("--color", default=config["color"])
    parser.add_argument("--rollouts", type=int, default=int(config["rollouts"]))
    parser.add_argument("--threads", type=int, default=int(config["threads"]))
    parser.add_argument("--fen", default=config.get("fen"))
    parser.add_argument("--verbose", action="store_true", default=bool(config["verbose"]))
    args = parser.parse_args()

    torch.set_num_threads(int(config["uci_torch_threads"]))
    net = load_model(args.model)
    color = parseColor(args.color)
    fen = args.fen if args.fen not in (None, "", "None", "null") else None
    board = chess.Board(fen) if fen else chess.Board()
    print(f"model: {args.model or config['model']}  "
          f"({config['num_blocks']}x{config['num_filters']}, xnor={config['xnor_net']})")

    while True:
        if board.is_game_over(claim_draw=True):
            print(board)
            print('Game over. Result: {}'.format(board.result(claim_draw=True)))
            if args.mode != 'h':
                break
            input('Press Enter for a new game ')
            board = chess.Board(fen) if fen else chess.Board()

        print('White\'s turn' if board.turn else 'Black\'s turn')
        print(board)

        if args.mode == 'h' and board.turn == color:
            legal = {m.uci(): m for m in board.legal_moves}
            move = None
            while move is None:
                text = input('Your move (e.g. e2e4): ').strip()
                move = legal.get(text)
                if move is None:
                    print('Illegal move. Legal moves: ' + ' '.join(sorted(legal)))
            board.push(move)
        else:
            move = think(board, net, args.rollouts, args.threads, args.verbose)
            print('best move {}'.format(board.san(move)))
            board.push(move)

        if args.mode == 'p':
            break


if __name__ == '__main__':
    main()
