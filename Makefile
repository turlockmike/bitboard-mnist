CC ?= gcc
CFLAGS_COMMON = -O3 -Wall -Wextra -Imodel
CFLAGS_AVX2 = $(CFLAGS_COMMON) -march=native
CFLAGS_SCALAR = $(CFLAGS_COMMON) -DBITBOARD_SCALAR

.PHONY: all avx2 scalar tiny nomul nomul-fast v2-linear v2-distilled v2-cascade v3-cascade auto fashion-v2 bench clean

all: v2-linear v2-cascade auto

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

v2-linear:
	$(CC) $(CFLAGS_AVX2) -o bitboard_v2_linear src/main_v2.c

v2-distilled:
	$(CC) $(CFLAGS_AVX2) -DBUILD_V2_DISTILLED -o bitboard_v2_distilled src/main_v2.c

v2-cascade:
	$(CC) $(CFLAGS_AVX2) -o bitboard_v2_cascade src/main_v2_cascade.c

v3-cascade:
	$(CC) $(CFLAGS_AVX2) -o bitboard_v3_cascade src/main_v3.c

auto:
	$(CC) $(CFLAGS_AVX2) -o bitboard_auto src/main_auto.c

fashion-v2:
	$(CC) $(CFLAGS_AVX2) -o bitboard_fashion_v2 src/main_fashion_v2.c

bench:
	$(CC) $(CFLAGS_AVX2) -ffast-math -o bench_vs_mlp src/bench_vs_mlp.c

clean:
	rm -f bitboard_mnist* bitboard_tiny* bitboard_nomul* bitboard_v2* bitboard_v3* bitboard_auto* bitboard_fashion* bench_vs_mlp*
