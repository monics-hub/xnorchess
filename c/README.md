# xnorchess in C

The same bot as the Python code (binary-weight AlphaZero network + MCTS), written
in C like linrock's minifish so the two can be compared fairly. It reads the
**same settings files** (`xnorchess/config.yml`, `xnorchess/configs/*.yml`),
uses the **same training data** (`data/ccrl/*.bin`, byte-identical to what
`prepare_ccrl.py` writes) and the **same packed weight format**
(`export_weights.py`). Every path is relative, Linux/Unix style.

All commands below are run from the `xnorchess/` folder. (`./xnor.sh: No such
file or directory` means you are in another folder: `cd xnorchess` first, or
call it as `xnorchess/xnor.sh`.)

## Commands

`c/xnorc` builds the program on first use (inside the existing `minifish-dev`
container, so nothing is installed) and rebuilds it whenever the sources
change. Every command accepts `--config configs/<name>.yml`.

| command | what it does |
|---|---|
| `c/xnorc prepare [--split train\|test\|both]` | CCRL PGN → `<prepared_dir>/train.bin, test.bin` (~7 min for everything). Not needed if `./xnor.sh prepare_ccrl.py` already did it: the files are identical. |
| `c/xnorc train` | supervised training → `<models_dir>/<run_name>/epoch_<n>.ckpt`, `latest.ckpt`, `history_c.jsonl` |
| `c/xnorc train --resume` | continue `latest.ckpt` (weights, Adam state, epoch and batch) |
| `c/xnorc train --benchmark [N]` | time N batches and print the expected training time; saves nothing |
| `c/xnorc uci [--model file]` | UCI engine for the minifish GUI and `match.py` |
| `c/xnorc play [--mode h\|s\|p] [--color w\|b] [--rollouts N] [--fen FEN] [--verbose]` | play in the terminal (UCI `e2e4` or SAN `Nf3`) |
| `c/xnorc export [--model file] [--out file]` | packed weights + compressed size vs 64 KiB |
| `c/xnorc eval [--model file] "FEN" ...` | value and policy logits of positions |
| `c/xnorc selftest` | perft, SAN, record format, float16, gradients, XNOR rule |
| `c/xnorc config [--get key]` | show the settings in use (with absolute paths) |
| `c/package.sh [--config ..] [--model ..]` | Kaggle submission `c/build/submission.tar.gz` |
| `c/check_requirements.py [--model ..]` | size / RAM / time vs the Kaggle limits, next to linrock's engine |

## Training (start it yourself)

```bash
c/xnorc train --benchmark            # optional: how long it will take
c/xnorc train                        # default bot: 1 block x 24 filters, binary
```

- **Stop:** press Ctrl+C at any time. It finishes the current batch, saves
  `latest.ckpt` with its exact position and tells you how to continue.
  `latest.ckpt` is also refreshed every `c_save_every_minutes` (15).
- **Continue:** `c/xnorc train --resume` (same `--config` if you used one).
- **Other bot versions:** `c/xnorc train --config configs/xnor_2x32.yml`, and
  the same for `float_1x24`, `xnor_1x24_fp_ends`, `quick_test`. Each profile
  writes to its own `models/<run_name>/`, next to the Python `.pt` files of the
  same run (C files end in `.ckpt`, the C history is `history_c.jsonl`).
- **Settings:** edit `config.yml` exactly as for Python (see MANUAL.md section 4).
  `num_threads` is the number of training threads; this 4-core laptop gains
  nothing above 4.
- **Start from an existing network:** `load_from_existing_model: True` loads
  `c_model`. To start from a Python checkpoint, convert it first:
  `./xnor.sh c/tools/pt_to_ckpt.py --model models/xnor_1x24/latest.pt`.

Speed on this machine (i5-10310U, batch 256): about 5,000–6,000 positions/s,
so 10 epochs over the 20 M prepared positions take about **9–11 hours** for
the default bot. Your Python run took about 14 hours. The laptop's turbo varies
±15%, so `--benchmark` gives the figure for today.

## Playing

The engine plays with `c_model` (default `models/<run_name>/latest.ckpt`) or
with `--model`. That can be a C checkpoint, a `.packed.bin` from
`c/xnorc export`, or one from `./xnor.sh export_weights.py` (a network trained
in Python).

```bash
c/xnorc play                                      # you vs the bot in the terminal
cd ../minifish
.venv/bin/python gui/server.py --port 8000 --engine1 "../xnorchess/c/xnorc uci"
.venv/bin/python harness/match.py --engine1 "../xnorchess/c/xnorc uci" --engine2 src/stockfish --games 20 --pgn c_vs_linrock.pgn
```

Then open http://localhost:8000. Add `--config ../xnorchess/configs/<name>.yml`
or `--model <file>` inside the quotes to choose another network.

## Kaggle limits

```bash
c/check_requirements.py            # builds the submission, then measures
```

| requirement | measured (1x24 binary net) |
|---|---|
| submission.tar.gz (engine + weights + linrock's main.py) | 27.5 KB = 42% of 64 KiB: PASS |
| RAM peak, VmHWM | 5,020 kB = 98% of 5 MiB: PASS (linrock's engine, same test: 5,576 kB) |
| RAM private (RssAnon) | 2,348 kB (linrock: 2,860 kB) |
| plays inside a 6 MiB container, 0.5 CPU | PASS |
| time per move | 0.33 s of a 0.43 s budget: PASS |

Speed is about 7,500 network evaluations/s on one core, 7× the Python bot.
VmHWM includes about 2.5 MB of shared C-library pages. linrock's winning
engine also reads above 5,120 kB this way, so compare engines under the same
measurement. The search tree size is `mcts_memory_kb` in the config.

By hand: `c/package.sh` prints the sizes. The engine prints
`info string peak_rss_kb=` after every move (`printf 'go movetime 1000\n' | c/build/e`).

## Checking that C = Python

```bash
c/xnorc selftest
./xnor.sh c/tests/compare_with_python.py                       # your trained 1x24
./xnor.sh c/tests/compare_with_python.py --config configs/xnor_2x32.yml --model none
```

The comparison runs the same weights and data through PyTorch and C:
- inference: values and logits within 1e-6, same best move;
- packed weights: same result;
- one full training step: identical losses, gradients within 1e-4 relative,
  identical batch-norm statistics.

It passes for all five profiles. Data preparation produces byte-identical files.

## Files

```
c/
├── xnorc, build.sh, Makefile     run / build (minifish-dev container, or XNORC_NATIVE=1 for host gcc)
├── package.sh                    Kaggle submission (engine with embedded weights, -DMINIMAL)
├── check_requirements.py         Kaggle-limit checks (Python standard library only)
├── src/
│   ├── config.c     YAML settings loader (base: inheritance, relative paths)
│   ├── board.c      rules: legal moves, FEN, UCI/SAN, repetition / 50-move / material draws
│   ├── encode.c     16 input planes, 4608 move indices, 32-byte training records
│   ├── net.c        network, forward/backward, XNOR binarisation + gradient rule, batch norm, Adam
│   ├── netio.c      .ckpt training checkpoints, .packed.bin weights
│   ├── mcts.c       MCTS.py: PUCT, virtual loss, batched rollouts, fixed-size tree
│   ├── uci.c        UCI engine with uci.py's time management
│   ├── prepare.c    prepare_ccrl.py (PGN parser, multi-threaded)
│   ├── train.c      train.py (+ Ctrl+C save, mid-epoch resume)
│   ├── selftest.c, main.c, util.c (thread pool, AVX2 matrix multiply, float16)
├── tools/pt_to_ckpt.py           PyTorch .pt -> C .ckpt
└── tests/compare_with_python.py  C vs PyTorch equivalence test
```

The old C++ prototype in `../cpp/` was left untouched. It is replaced by this
folder and can be deleted when you are ready.
