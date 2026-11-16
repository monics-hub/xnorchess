# xnorchess runtime: Python 3.11 + CPU PyTorch + numpy + python-chess + PyYAML.
# Build:  ./xnor.sh --build
# The first three steps are identical to minifish's training image, so on a
# machine that already built it they are reused from cache (no new download).
FROM python:3.11-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir \
    torch --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir numpy

RUN apt-get update && apt-get install -y --no-install-recommends zstd \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir chess

RUN pip install --no-cache-dir pyyaml

WORKDIR /work
CMD ["bash"]
