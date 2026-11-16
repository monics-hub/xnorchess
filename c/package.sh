#!/bin/bash
# Build the Kaggle submission of the C bot, the same way linrock's is built:
#   c/build/submission.tar.gz = e.7z (the engine, 7z-compressed) + main.py
# main.py is linrock's own Kaggle driver (copied from ../minifish/src/main.py),
# so both bots run under identical glue code.
#
#   c/package.sh [--config configs/<name>.yml] [--model weights]
#
# weights: a .ckpt from `xnorc train` or a .packed.bin (default: c_model of the
# config). The engine's settings (threads, uci_move_overhead_ms,
# uci_kaggle_delay_ms, mcts_memory_kb) are baked in from the same config.
set -eu -o pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHESS="$(dirname "$(dirname "$HERE")")"
B="$HERE/build"
mkdir -p "$B"
X="$HERE/xnorc"

"$X" export "$@" --out "$B/weights.packed.bin" | tail -3
CFG=()
for ((i = 1; i <= $#; i++)); do
  if [ "${!i}" = "--config" ]; then j=$((i + 1)); CFG=(--config "${!j}"); fi
done
val() { "$X" config "${CFG[@]}" --get "$1"; }
DEFS="-DDEF_BATCH=$(val threads) -DDEF_OVERHEAD_MS=$(val uci_move_overhead_ms)"
DEFS="$DEFS -DDEF_DELAY_MS=$(val uci_kaggle_delay_ms) -DDEF_TREE_KB=$(val mcts_memory_kb)"

MAIN_PY="$CHESS/minifish/src/main.py"
[ -f "$MAIN_PY" ] || { echo "linrock's main.py not found at $MAIN_PY" >&2; exit 1; }
cp "$MAIN_PY" "$B/main.py"
rm -f "$B/e" "$B/e.7z" "$B/submission.tar" "$B/submission.tar.gz"

RT="${CONTAINER_RT:-}"
if [ -z "$RT" ]; then
  if command -v podman >/dev/null; then RT=podman; else RT=docker; fi
fi
$RT run --rm -v "$HERE:/c" -w /c minifish-dev bash -c "
  set -e
  make -s engine WEIGHTS=build/weights.packed.bin ENGINE_DEFS='$DEFS' >/dev/null
  cd build
  7z a -t7z -mf=bcj2 -m0=lzma:fb=273 e.7z ./e >/dev/null
  tar -cf submission.tar e.7z main.py
  zopfli --i1000 submission.tar
  rm -f submission.tar
"
size=$(stat -c%s "$B/submission.tar.gz")
printf "engine binary %d bytes, e.7z %d bytes, weights %d bytes raw\n" \
  "$(stat -c%s "$B/e")" "$(stat -c%s "$B/e.7z")" "$(stat -c%s "$B/weights.packed.bin")"
printf "submission: %s = %d bytes = %.1f%% of the 64 KiB limit (%s)\n" "$B/submission.tar.gz" "$size" \
  "$(echo "$size" | awk '{print $1 * 100 / 65536}')" "$([ "$size" -le 65536 ] && echo PASS || echo FAIL)"
