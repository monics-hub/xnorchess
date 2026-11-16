# xnorchess C port.  Normally driven by ./xnorc (builds inside the minifish-dev
# container); `make` works directly too if gcc is installed.
#
#   make                         bin/xnorc  (all commands: prepare, train, uci, play, ...)
#   make engine WEIGHTS=<file>   build/e    (Kaggle submission engine with embedded weights)
#   make clean

CC      ?= gcc
SRC      = src/util.c src/config.c src/board.c src/encode.c src/net.c src/netio.c src/mcts.c \
           src/uci.c src/prepare.c src/train.c src/selftest.c src/main.c
ENGINE   = src/util.c src/board.c src/encode.c src/net.c src/netio.c src/mcts.c src/uci.c src/main.c
HEADERS  = $(wildcard src/*.h)
WARN     = -Wall -Wextra -Wno-unused-parameter -Wno-sign-compare -Wno-missing-field-initializers -Wno-format-truncation
# the trainer/tools run on this machine: use every instruction it has
CFLAGS  ?= -std=gnu11 -O3 -march=native -fno-math-errno $(WARN)
# the submission must run on Kaggle's CPUs: AVX2/FMA (Haswell+), like linrock's x86-64-bmi2 build
ENGINE_CFLAGS = -std=gnu11 -O2 -march=haswell -fno-math-errno $(WARN) -DMINIMAL -DXC_NO_THREADS \
           -ffunction-sections -fdata-sections -fno-asynchronous-unwind-tables -fno-stack-protector \
           -fno-ident $(ENGINE_DEFS)

bin/xnorc: $(SRC) $(HEADERS)
	@mkdir -p bin
	$(CC) $(CFLAGS) -o $@ $(SRC) -lm -lpthread

engine: build/e

build/e: $(ENGINE) $(HEADERS) $(WEIGHTS)
	@test -n "$(WEIGHTS)" || (echo "usage: make engine WEIGHTS=<file.packed.bin>"; exit 1)
	@mkdir -p build
	$(CC) $(ENGINE_CFLAGS) -DEMBED_WEIGHTS=$(abspath $(WEIGHTS)) -o $@ $(ENGINE) -lm \
	    -Wl,--gc-sections -Wl,--build-id=none -s
	strip --strip-all --remove-section=.comment --remove-section=.note.gnu.property \
	      --remove-section=.note.ABI-tag $@ 2>/dev/null || true

clean:
	rm -rf bin build

.PHONY: engine clean
