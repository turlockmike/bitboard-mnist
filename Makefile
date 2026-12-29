CC ?= gcc
CFLAGS_COMMON = -O3 -Wall -Wextra -Imodel
CFLAGS_AVX2 = $(CFLAGS_COMMON) -march=native
CFLAGS_SCALAR = $(CFLAGS_COMMON) -DBITBOARD_SCALAR

.PHONY: all avx2 scalar tiny nomul nomul-fast bench clean

all: avx2

avx2:
	$(CC) $(CFLAGS_AVX2) -o bitboard_mnist src/main.c

scalar:
	$(CC) $(CFLAGS_SCALAR) -o bitboard_mnist_scalar src/main.c

tiny:
	$(CC) -Os -Wall -Wextra -march=native -Imodel -DBUILD_TINY -o bitboard_tiny src/main_variants.c

nomul:
	$(CC) $(CFLAGS_AVX2) -o bitboard_nomul src/main_variants.c

nomul-fast:
	$(CC) $(CFLAGS_AVX2) -DBITBOARD_EARLY_EXIT -o bitboard_nomul_fast src/main_variants.c

bench:
	$(CC) $(CFLAGS_AVX2) -ffast-math -o bench_vs_mlp src/bench_vs_mlp.c

clean:
	rm -f bitboard_mnist* bitboard_tiny* bitboard_nomul* bench_vs_mlp*
