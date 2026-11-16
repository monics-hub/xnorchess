#!/bin/bash
# xnorchess as a UCI engine command, for the minifish GUI and harness/match.py.
#   ../xnorchess/uci.sh [--config configs/<name>.yml] [--model models/<run>/latest.pt]
# Defaults: one PyTorch thread (config uci_torch_threads) and no memory limit.
# Kaggle-like run (it will exceed the RAM limit -- see MANUAL.md):
#   XNOR_MEM=6m XNOR_CPUS=0.5 ../xnorchess/uci.sh
exec "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/xnor.sh" uci.py "$@"
