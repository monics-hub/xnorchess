# xnorchess

An AlphaZero-style chess bot (Monte Carlo tree search + a small residual
network) with **binary weights** (XNOR-Net's Binary-Weight-Networks), trained
by supervised learning on the CCRL dataset. Built for the
[FIDE & Google Efficient Chess AI Challenge](https://www.kaggle.com/competitions/fide-google-efficiency-chess-ai-challenge)
limits (64 KiB, 5 MiB RAM, one core) and tested against linrock's winning
engine in the `../minifish` arena replica.

**Start here: [MANUAL.md](MANUAL.md)** — setup, training, bot versions,
playing, matches against linrock and the Kaggle-limit checks.

Quick start (from this folder; needs podman or docker):

```bash
./xnor.sh --build                 # once
./xnor.sh prepare_ccrl.py         # once: CCRL PGN -> data/ccrl/*.bin
./xnor.sh train.py                # supervised training -> models/xnor_1x24/
./xnor.sh playchess.py            # play in the terminal
./xnor.sh check_requirements.py   # size / RAM / time vs the Kaggle limits
```

The same bot in C (trains, plays, fits the Kaggle limits): see
**[c/README.md](c/README.md)** — `c/xnorc train`, `c/xnorc play`, `c/check_requirements.py`.

Based on [jackdawkins11/pytorch-alpha-zero](https://github.com/jackdawkins11/pytorch-alpha-zero)
(network, MCTS, encoder) and
[lucamocerino/Binary-Neural-Networks-PyTorch-1.0](https://github.com/lucamocerino/Binary-Neural-Networks-PyTorch-1.0)
(XNOR layers). XNOR-Net paper: https://arxiv.org/abs/1603.05279.
