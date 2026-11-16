#!/bin/bash
# Build the C bot inside the minifish-dev container (gcc 12, nothing installed on
# this machine). Extra arguments are make targets/variables, e.g.:
#   c/build.sh                 -> c/bin/xnorc
#   c/build.sh clean
# XNORC_NATIVE=1 c/build.sh    uses this machine's gcc/make instead of a container.
# CONTAINER_RT=docker          uses docker instead of podman.
set -eu
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "${XNORC_NATIVE:-}" = 1 ]; then exec make -C "$HERE" "$@"; fi
RT="${CONTAINER_RT:-}"
if [ -z "$RT" ]; then
  if command -v podman >/dev/null; then RT=podman
  elif command -v docker >/dev/null; then RT=docker
  else echo "neither podman nor docker found (or set XNORC_NATIVE=1 to build with gcc)" >&2; exit 1; fi
fi
if ! $RT image exists minifish-dev 2>/dev/null && ! $RT image inspect minifish-dev >/dev/null 2>&1; then
  echo "container image minifish-dev not found: build it with ../minifish/docker/build_images.sh" >&2
  exit 1
fi
exec $RT run --rm -v "$HERE:/c" -w /c minifish-dev make "$@"
