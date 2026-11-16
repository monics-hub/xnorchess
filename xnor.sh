#!/bin/bash
# Run any xnorchess Python script inside the xnorchess container.
#
#   ./xnor.sh --build                         build the image (once)
#   ./xnor.sh prepare_ccrl.py [--config ...]  any script + its arguments
#   ./xnor.sh train.py --config configs/xnor_2x32.yml
#
# The folder ABOVE xnorchess/ is mounted, so relative paths in the configs
# (e.g. ../cclr) work exactly as on the host. Files written by the scripts
# (data/, models/) belong to your user (rootless podman).
#
# Environment variables:
#   CONTAINER_RT=docker   use docker instead of podman
#   XNOR_MEM=6m           memory limit (e.g. Kaggle-like 6m; podman's minimum)
#   XNOR_CPUS=1           CPU quota (e.g. 0.5 ~ one 2.2 GHz core on a 4.4 GHz CPU)
#   XNORCHESS_CONFIG=...  config file (same as --config)
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "$HERE")"
NAME="$(basename "$HERE")"
RT="${CONTAINER_RT:-}"
if [ -z "$RT" ]; then
  if command -v podman >/dev/null; then RT=podman
  elif command -v docker >/dev/null; then RT=docker
  else echo "neither podman nor docker found" >&2; exit 1; fi
fi
IMAGE="${XNOR_IMAGE:-xnorchess}"

if [ "${1:-}" = "--build" ]; then
  exec $RT build -t "$IMAGE" -f "$HERE/docker/Dockerfile" "$HERE/docker"
fi
if [ $# -eq 0 ]; then
  echo "usage: $0 --build | $0 <script.py> [args...]" >&2; exit 2
fi

LIMITS=()
[ -n "${XNOR_MEM:-}" ] && LIMITS+=(--memory="$XNOR_MEM" --memory-swap="$XNOR_MEM")
[ -n "${XNOR_CPUS:-}" ] && LIMITS+=(--cpus="$XNOR_CPUS")
TTY=()
[ -t 0 ] && [ -t 1 ] && TTY=(-t)
CFG=()
if [ -n "${XNORCHESS_CONFIG:-}" ]; then
  # translate a host path into the container path
  CFG=(-e "XNORCHESS_CONFIG=/work/$(realpath --relative-to="$ROOT" "$XNORCHESS_CONFIG")")
fi

exec $RT run -i "${TTY[@]}" --rm "${LIMITS[@]}" "${CFG[@]}" \
  -v "$ROOT:/work" -w "/work/$NAME" "$IMAGE" python3 -u "$@"
