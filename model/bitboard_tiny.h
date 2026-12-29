#pragma once
#include <stdint.h>
#include "bitboard_weights.h"

/*
 * Ultra-compact pure-C Bitboard MNIST classifier:
 *   - 699 bytes minified C source (451 bytes zlib)
 *   - 640 bytes compiled x86-64 machine code (.text with -Os -march=native)
 *   - Bit-exact 97.35% (9,735 / 10,000) on official MNIST test set
 */
static inline int classify_mnist_tiny(const uint8_t *I) {
    uint32_t r[26], D[24], u = 0, d = 0, M = 0xffffffu;
    uint8_t f[192] = {0};
    int i, j, k, b = 0, B = -(1 << 30), s;
    for (i = 26; i--;)
        for (r[i] = 0, j = 26; j--;)
            r[i] |= (uint32_t)(I[i * 28 + j + 29] >> 7) << j;
    for (i = 24; i--;) D[i] = d |= (r[i + 1] >> 1) & M;
    for (i = 0; i < 24; i++) {
        uint32_t x = r[i], y = r[i + 1], z = r[i + 2], C = (y >> 1) & M,
                 U = u |= C, V = D[i],
                 L = C ? (~0u << __builtin_ctz(C)) & M : 0u,
                 R = C ? ~0u >> __builtin_clz(C) : 0u,
                 E = ~C & M, A = E & U & V, Q = E & L & R, H = A & L & R,
                 g[12] = {C, C & ~(x >> 1), C & ~(z >> 1), C & ~y, C & ~(y >> 2),
                          C & (x >> 2) & z & ~(x & (z >> 2)),
                          C & x & (z >> 2) & ~((x >> 2) & z),
                          H, (A & R) ^ H, (A & L) ^ H, (Q & V) ^ H, (Q & U) ^ H};
        for (k = 12; k--;)
            for (j = 4; j--;)
                f[k * 16 + (i / 6) * 4 + j] += (uint8_t)__builtin_popcount((g[k] >> (j * 6)) & 63u);
    }
    for (i = 10; i--;) {
        for (s = BITBOARD_BIAS[i], j = 192; j--;) s += f[j] * BITBOARD_WEIGHTS[i][j];
        if (s > B) { B = s; b = i; }
    }
    return b;
}
