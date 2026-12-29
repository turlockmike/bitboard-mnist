CC ?= gcc
CFLAGS_COMMON = -O3 -Wall -Wextra -Imodel
CFLAGS_AVX2 = $(CFLAGS_COMMON) -march=native
CFLAGS_SCALAR = $(CFLAGS_COMMON) -DBITBOARD_SCALAR

.PHONY: all avx2 scalar bench clean

all: avx2

avx2:
	$(CC) $(CFLAGS_AVX2) -o bitboard_mnist src/main.c

scalar:
	$(CC) $(CFLAGS_SCALAR) -o bitboard_mnist_scalar src/main.c

bench:
	$(CC) $(CFLAGS_AVX2) -ffast-math -o bench_vs_mlp src/bench_vs_mlp.c

clean:
	rm -f bitboard_mnist bitboard_mnist.exe bitboard_mnist_scalar bitboard_mnist_scalar.exe bench_vs_mlp bench_vs_mlp.exe
