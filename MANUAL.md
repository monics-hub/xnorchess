# xnorchess manual

xnorchess is an AlphaZero-style chess bot (Monte Carlo tree search + a small
residual network) whose network uses **binary weights** in the style of
XNOR-Net (Binary-Weight-Networks: every weight is `+alpha` or `-alpha`, one
`alpha` per output channel). It is trained with **supervised learning** on the
CCRL dataset (2.5 million engine games): the policy learns the move that was
played, the value learns the game result.

This manual covers: setup, preparing the data, starting the training,
choosing a bot version through the config, expected training times, playing
against the bot, matches against linrock's engine, and checking the Kaggle
limits (size, RAM, time).

Everything runs inside a container (podman, or docker), so nothing is
installed on your computer. Run all commands from the `xnorchess/` folder
unless stated otherwise.

---

## 1. Folder layout

```
Chess/
├── cclr/                 CCRL dataset: train/ and test/, 250 PGN files each (~8,000 games per file)
├── minifish/             the Kaggle arena replica + linrock's engine (minifish/src/stockfish)
└── xnorchess/            this bot
    ├── config.yml        all settings (paths are relative to this file)
    ├── configs/          ready-made bot versions (profiles that override config.yml)
    ├── xnor.sh           runs any script inside the container: ./xnor.sh <script.py> [args]
    ├── uci.sh            the bot as a UCI engine (for the GUI and match.py)
    ├── prepare_ccrl.py   step 1: PGN -> compact training files (data/ccrl/)
    ├── train.py          step 2: supervised training (models/<run_name>/)
    ├── playchess.py      play in the terminal
    ├── uci.py            UCI engine (MCTS + network, time management)
    ├── export_weights.py pack the network as bits (what a C++ engine would embed)
    ├── check_requirements.py  measure size / RAM / time against the Kaggle limits
    ├── alpha_net.py, resnet.py, xnor_cnn.py, MCTS.py, encoder.py   the bot itself
    ├── CCRLDataset.py    32-byte position format (+ a self-test)
    ├── model_io.py, settings.py, debug_dump.py   helpers
    ├── c/                the C port: same config, data and weights; trains, plays, packs for Kaggle
    │                     (c/README.md)
    ├── cpp/              the old unfinished C++ prototype (unchanged, replaced by c/)
    └── models/           checkpoints (your 2025 models are here too)
```

## 2. One-time setup

1. Container runtime: podman (already installed here) or docker. Scripts use
   podman when available; force docker with `CONTAINER_RT=docker`.
2. Build the image (Python 3.11, CPU PyTorch, numpy, python-chess, PyYAML):

   ```bash
   ./xnor.sh --build
   ```

3. Dataset: `config.yml` expects it in `../cclr` (that is `Chess/cclr/train` and
   `Chess/cclr/test`). If it lives elsewhere, change `dataset_dir`. Download
   (539 MiB): https://storage.lczero.org/files/ccrl-pgn.tar.bz2, then
   `tar -xjf ccrl-pgn.tar.bz2` and rename/move the folder.

Optional sanity checks (seconds):

```bash
./xnor.sh CCRLDataset.py
```
prints `selftest OK: ... positions decode exactly like encoder.encodePosition`.

## 3. Training (start it yourself)

### Step 1 — prepare the data (once per data setting)

```bash
./xnor.sh prepare_ccrl.py
```

Replays every game once and stores `positions_per_game` sampled positions per
game (32 bytes each) in `data/ccrl/train.bin` and `data/ccrl/test.bin`, with a
`.json` summary next to each. Progress and remaining time are printed per file.

| setting | positions | disk | time (8 threads) |
|---|---|---|---|
| `positions_per_game: 10` (default) | 20 million | 0.64 GB | ~30-45 min |
| `positions_per_game: 20` | 40 million | 1.3 GB | ~35-50 min |
| `positions_per_game: 0` (all, ~80/game) | ~160 million | ~5 GB | ~1 h |

Free disk on this machine is ~6.7 GB, so keep the default unless you free space.
`data/` is already in `.gitignore`.

### Step 2 — (optional) measure the real speed

```bash
./xnor.sh train.py --benchmark
```

Times 30 training batches on the prepared data and prints the expected time per
epoch and for the whole run. Saves nothing.

### Step 3 — train

```bash
./xnor.sh train.py
```

Output while training (every `log_every` batches): value loss, policy loss,
move accuracy on the batch, learning rate, positions/s and minutes left in the
epoch. At the end of every epoch it evaluates `val_positions` held-out
positions from `test.bin` and saves:

```
models/<run_name>/epoch_<n>.pt   every epoch
models/<run_name>/latest.pt      the newest (what `model:` points to by default)
models/<run_name>/history.jsonl  validation numbers per epoch
```

Long runs: start it inside `tmux`/`screen` or with
`nohup ./xnor.sh train.py > train.log 2>&1 &` so closing the terminal does not
stop it. If it stops, continue exactly where it was (weights, optimizer state,
epoch counter):

```bash
./xnor.sh train.py --resume
```

To fine-tune from another checkpoint instead, set
`load_from_existing_model: True` and `model: <that checkpoint>`.

What good progress looks like: validation move accuracy rising from ~5 % to
25-35 % and value MSE falling below ~0.55 within a few epochs (rough targets for
a network this small; bigger networks go higher).

### Quick end-to-end trial (minutes)

```bash
./xnor.sh prepare_ccrl.py --config configs/quick_test.yml
./xnor.sh train.py --config configs/quick_test.yml
```

Uses 20,000 games and 1 epoch, written to `data/ccrl_quick/` and
`models/quick_test/`, so it never touches the real data or models.

## 4. Choosing a bot version (config)

Every script accepts `--config <file>`; without it `config.yml` is used. A
profile only lists what differs from `config.yml` (`base: ../config.yml`), and
its `run_name` / `model` keep each version's checkpoints apart:

| profile | network | binary weights (packed) | training speed* | notes |
|---|---|---|---|---|
| `config.yml` | 1 block x 24 filters, conv policy 3x3 | 46k weights, **~7 KiB** | 6,400 pos/s | default |
| `configs/xnor_2x32.yml` | 2 x 32 | 79k weights, ~11 KiB | 4,700 pos/s | stronger, ~2x slower per move |
| `configs/xnor_1x24_fp_ends.yml` | 1 x 24, first and last layers full precision (int8), policy 1x1 | 32k weights, ~9.5 KiB | 9,100 pos/s | XNOR-Net paper's recipe |
| `configs/float_1x24.yml` | 1 x 24, no binarisation (int8 when packed) | 46k weights, ~46 KiB | 8,500 pos/s | reference: what binarisation costs |
| `configs/legacy_1x24_fc.yml` | your 2025 model `model_1x24x1000.pt` | 325k weights, ~47 KiB | — | plays the old checkpoint |
| `configs/quick_test.yml` | default network, tiny data | | | pipeline test |

\* measured on this machine, 8 threads, batch 256.

Train a version, then play it, always with the same `--config`:

```bash
./xnor.sh prepare_ccrl.py                      # data is shared by all versions
./xnor.sh train.py --config configs/xnor_2x32.yml
./xnor.sh playchess.py --config configs/xnor_2x32.yml
```

### The knobs that change the bot

| key | effect |
|---|---|
| `num_blocks`, `num_filters` | network size. Weights grow ~ `num_blocks * num_filters^2`; strength and time per move grow with it. Must match the checkpoint you load (see below). |
| `xnor_net` | `True` binary weights, `False` full precision. |
| `policy_head` | `conv` (new, 15,552 binary weights for 24 filters) or `fc` (2025 head, 294,912 weights = 91 % of the old network). |
| `policy_conv_kernel_size` | 3 sees the neighbouring squares; 1 is 9x smaller. |
| `resnet_batchnorm` | batch norm in the residual block (recommended by XNOR-Net; old checkpoints: `False`). |
| `full_precision_first_last` | keep the input and policy convolutions unbinarised (XNOR-Net recipe; costs size). |
| `positions_per_game`, `max_train_games` | how much data (more data = longer epochs, usually stronger). |
| `num_epochs`, `learning_rate`, `lr_final`, `batch_size` | the schedule (cosine decay from `learning_rate` to `lr_final`). |
| `value_loss_weight` | balance between learning results (value) and moves (policy). |
| `threads`, `rollouts` | MCTS: positions evaluated together, and batches per move in playchess.py. |
| `uci_torch_threads` | CPU threads while playing (1 = like Kaggle's single core). |

### Loading a checkpoint: 1x24 vs 1x20 and friends

The network is always built from the config, so `num_blocks`, `num_filters`,
`policy_head`, `xnor_net`, ... must match the checkpoint. New checkpoints record
their architecture: loading one with a different config stops with a message
listing the keys to change. For old checkpoints the message shows the
architecture read from the weights. Your 2025 files:

| checkpoint | settings |
|---|---|
| `models/model_1x24x1000.pt`, `model_1x24x2.pt` | `configs/legacy_1x24_fc.yml` (set `model:` for the second) |
| `models/model_1x20x1600.pt`, `model_2x28x100.pt` | saved by an older version of the code (different layer names); not loadable without a key-renaming converter |

## 5. Expected training time (this machine, CPU only)

Default data (`positions_per_game: 10`, 20 million positions), 10 epochs:

| version | per epoch | 10 epochs |
|---|---|---|
| default 1x24 binary | ~0.9-1.1 h | ~9-11 h |
| 2x32 binary | ~1.2-1.4 h | ~12-14 h |
| 1x24 full precision | ~0.7-0.8 h | ~7-8 h |
| 1x24 full-precision ends | ~0.6-0.7 h | ~6-7 h |
| quick_test | ~1 min | — |

Plus ~30-45 min of data preparation, done once. Speeds were measured with
`--benchmark`; reading real data adds roughly 10-20 %, so re-run
`./xnor.sh train.py --benchmark` after preparing for your exact figure. The
machine stays usable but slow; lower `num_threads` to leave cores free.

## 6. Playing against the bot

### In the terminal

```bash
./xnor.sh playchess.py
```
(you play white; `--color b` for black, `--mode s` to watch it play itself,
`--rollouts 200` to let it think longer, `--verbose` for search statistics).
Your 2025 model: `./xnor.sh playchess.py --config configs/legacy_1x24_fc.yml`.

### In the browser (minifish arena)

From the `minifish/` folder:

```bash
.venv/bin/python gui/server.py --port 8000 --engine1 "../xnorchess/uci.sh"
```

Open http://localhost:8000 and press "Play as White" or "Play as Black". Any
version: `--engine1 "../xnorchess/uci.sh --config configs/xnor_2x32.yml"`.
Paths after `uci.sh` are relative to the `xnorchess/` folder.

"Bot match" with xnorchess against linrock in the GUI:

```bash
.venv/bin/python gui/server.py --port 8000 --engine1 "../xnorchess/uci.sh" --engine2 src/stockfish
```

## 7. xnorchess vs linrock (minifish)

From the `minifish/` folder, with Kaggle's rules (10 s per game, 0.1 s simple
delay, colour-swapped pairs, repetition and 50-move draws):

```bash
.venv/bin/python harness/match.py --engine1 "../xnorchess/uci.sh" --engine2 src/stockfish --games 20 --pgn xnor_vs_linrock.pgn
```

It prints every result and a running Elo estimate with error bars, and saves
the games to the PGN file. Notes:

- Use clock matches, not `--nodes`: for xnorchess a "node" is one network
  evaluation of the tree search, for linrock one alpha-beta position, so equal
  node counts are not comparable.
- Each game starts a container; startup takes 2-3 s and is not counted on the
  clock.
- Under the Kaggle clock the bot thinks ~0.38 s per move (~400 network
  evaluations, ~1,100 per second on one thread); linrock's engine searches
  roughly a million positions per second, so expect heavy losses unless the
  network is much stronger. Measured with the 2025 model: 0-2.
- Under Kaggle's real limits (`XNOR_MEM=6m XNOR_CPUS=0.5 ../xnorchess/uci.sh`)
  the Python bot is killed while loading PyTorch (exit code 137): see section 8.
- Equal-strength comparisons between your own versions: play two `uci.sh
  --config ...` engines against each other the same way.

## 8. Checking the Kaggle limits

Limits: 64 KiB compressed submission, 5 MiB RAM, one 2.2 GHz core, 10 s per
game + 0.1 s delay.

### Everything at once

```bash
./xnor.sh check_requirements.py
```
(`--config` / `--model` to choose the bot, `--plies 20` for a longer RAM test).
It packs the network, compresses it, plays a few moves on a Kaggle clock while
sampling the process's memory, and prints a PASS/FAIL table with the
percentage of each limit used. Example (default 1x24 network):

```
requirement                                              limit     measured   % limit  verdict
network weights, packed bits, xz (C++ port payload)      64 KiB     7.0 KiB      11%   PASS
Python bot: .py files + packed weights, xz               64 KiB    24.1 KiB      38%   PASS
  ... plus the PyTorch it imports at run time            64 KiB     735 MiB      ...   FAIL
RAM: peak resident memory of the Python bot               5 MiB   243.7 MiB    4874%   FAIL
time: average thinking time per move (10 s game)        ~0.43 s      0.38 s      ~88%   PASS
```

Reading it: the **network fits the budget easily** (the new policy head cut it
from ~40 KiB to 7 KiB), but the **Python bot itself cannot pass**: the Python
interpreter + PyTorch need ~240 MiB of RAM (about 50x the limit) and hundreds of
MiB on disk. Passing everything needs the C++ port in `cpp/` reading the packed
weights produced by `export_weights.py` (next step of the project, not done yet).

### RAM by hand

- Every move, `uci.py` prints `info string peak_rss_kb=<n>`: the peak resident
  memory so far (5 MiB = 5120 kB). Try it:
  ```bash
  printf "uci\nisready\nposition startpos\ngo movetime 1000\n" | ./uci.sh
  ```
  (no `quit` at the end: `quit` stops the search at once; without it the bot
  finishes thinking, prints `bestmove` and exits).
- Any running process: `grep -E "VmHWM|VmRSS" /proc/<pid>/status`.
- A running container: `podman stats --no-stream`.
- The real limit: `XNOR_MEM=6m XNOR_CPUS=0.5 ./uci.sh` (6 MiB is podman's
  minimum). Exit code 137 means it was killed for exceeding the memory limit.

### Compression by hand

```bash
./xnor.sh export_weights.py
```
writes `models/<run_name>/latest.packed.bin`, prints the size of every layer and
checks that the packed network still picks the same moves. Then:

```bash
xz -9e -k -c models/xnor_1x24/latest.packed.bin | wc -c
```
gives the compressed bytes (65,536 = 64 KiB). With 7-Zip (linrock used it):

```bash
podman run --rm -v "$PWD:/w" -w /w minifish-dev bash -c "7z a -mx=9 /tmp/w.7z models/xnor_1x24/latest.packed.bin >/dev/null && stat -c%s /tmp/w.7z"
```

A whole Python submission (code + weights):

```bash
tar -cf - uci.py MCTS.py encoder.py alpha_net.py resnet.py xnor_cnn.py settings.py debug_dump.py model_io.py config.yml models/xnor_1x24/latest.packed.bin | xz -9e | wc -c
```

linrock's reference: his whole submission (engine + network) is 65,494 bytes
(`minifish/src/tar_gz_prep_v2.sh`).

## 9. What was fixed in 2026

- The binary network was trained on -1/+1 inputs but played on 0/1: the
  conversion now happens inside the network (`alpha_net.py`), so training and
  playing always agree. (2025 model, start position: Nf3 28 % again instead of a
  flat ~7 %.)
- `store_values: True` crashed while playing (`detach` without parentheses);
  the dumps are now written by `debug_dump.py` with the same file names the C++
  tests read. Default is `False` (debugging only, slow).
- `playchess.py` always built a 1x20 network: every size now comes from the
  config, which is set to 1x24.
- Windows absolute paths: all paths are relative to the config file, with `/`.
- `fen: None` in YAML is the text "None" (crash): now `fen: null`.
- The CCRL loader expected one game per file; the archive has ~8,000 per file.
  Replaced by `prepare_ccrl.py` + a compact 32-byte format.
- Policy head shrunk from 294,912 to 15,552 weights (AlphaZero-style
  convolutional head); the old head stays available (`policy_head: fc`).
- Training: gradients of the binary layers' shadow weights accumulated across
  steps, and residual layers were updated twice per step; both fixed.
- MCTS: policy softmax could overflow to NaN (now computed stably); draws by
  repetition, 50 moves and insufficient material are now seen by the search
  (Kaggle applies them automatically, and the old terminal code crashed on
  them); positions with more than 200 legal moves overflowed a buffer.
- Inference no longer re-binarises every weight on every evaluation.
- `text_to_bits.py` could not read files written by `bits_to_text.py` (header
  format); `analyze.py` exported all 294,912 policy weights as "alphas" instead
  of one per row, and skipped the first convolution.

## 9b. Python changes made with the C port (Nov 2026)

- `export_weights.py` now starts the packed file with a 44-byte header
  (`XNC1` + architecture), so the C engine can load networks trained in Python.
- `MCTS.py`: a leaf that is checkmate or stalemate is scored directly (0 / 0.5)
  instead of being sent to the network, so a mate in one is seen on the first
  visit. The C search does the same.
- `config.yml` has three C-only keys at the end (`c_model`, `mcts_memory_kb`,
  `c_save_every_minutes`); Python ignores them.

## 9c. The C bot

Everything in this manual (prepare, train, resume, profiles, play, matches
against linrock, Kaggle checks) also exists in C, driven by the same
`config.yml`. See **[c/README.md](c/README.md)**. In short:

```bash
c/xnorc train                 # or --resume, --benchmark, --config configs/<name>.yml
c/xnorc play
c/check_requirements.py
```

## 10. Commits

Nothing in this folder commits or pushes. Review the changes and commit them
yourself. `data/` and `arrays/` are already ignored by `.gitignore`; decide
whether new checkpoints in `models/` should be committed (a 1x24 checkpoint is
~0.8 MB).

## 11. Troubleshooting

| message | fix |
|---|---|
| `Checkpoint not found: .../models/xnor_1x24/latest.pt` | train first, or play an existing model: `--config configs/legacy_1x24_fc.yml` |
| `... was trained with a different architecture` / `does not match` | set the keys the message lists (or use the matching profile) |
| `No training data in .../data/ccrl` | run `./xnor.sh prepare_ccrl.py` (same `--config`) |
| `Dataset folder not found` | fix `dataset_dir` in the config |
| engine dies right away in the GUI/match | run `printf "uci\nisready\n" \| ../xnorchess/uci.sh` from `minifish/` to see the error |
| `No space left on device` | lower `positions_per_game` / `max_train_games`, or free disk |
