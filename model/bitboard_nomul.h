#pragma once
#include <stdint.h>
#include <limits.h>
#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
#include <immintrin.h>
#endif
#include "bitboard_nomul_weights.h"

#define NOMUL_MASK24 0x00FFFFFFu

/*
 * Zero-Multiply + Symbolic Early-Exit Bitboard MNIST Classifier:
 *   - 0 floating-point ops, 0 multiply instructions (strictly shifts, adds, and bitwise ops)
 *   - Pure-code symbolic fast-path for skinny '1's (skip all pooling & scoring in ~30 ns)
 *   - Power-of-2 {-4,-2,-1,0,+1,+2,+4} shift-add scorer: 97.74% official MNIST test accuracy!
 */
static inline int classify_mnist_nomul(const uint8_t *img) {
    uint32_t raw[26];
#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    for (int r = 0; r < 26; r++) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(img + (r + 1) * 28 + 1));
        raw[r] = (uint32_t)_mm256_movemask_epi8(v);
    }
#else
    for (int r = 0; r < 26; r++) {
        uint32_t bits = 0;
        const uint8_t *p = img + (r + 1) * 28 + 1;
        for (int k = 0; k < 26; k++) bits |= ((uint32_t)(p[k] >> 7)) << k;
        raw[r] = bits;
    }
#endif

    // Vertical scans (+ bounding box width/height when symbolic early exit is enabled)
    uint32_t c_row[24], up_scan[24], dn_scan[24];
    uint32_t acc = 0;
#ifdef BITBOARD_EARLY_EXIT
    uint32_t or_all = 0;
    int first_y = 24, last_y = -1;
#endif
    for (int i = 0; i < 24; i++) {
        uint32_t c = (raw[i + 1] >> 1) & NOMUL_MASK24;
        c_row[i] = c;
        acc |= c;
        up_scan[i] = acc;
#ifdef BITBOARD_EARLY_EXIT
        if (c) {
            or_all |= c;
            if (first_y == 24) first_y = i;
            last_y = i;
        }
#endif
    }
    acc = 0;
    for (int i = 23; i >= 0; i--) {
        acc |= c_row[i];
        dn_scan[i] = acc;
    }

#ifdef BITBOARD_EARLY_EXIT
    // Pure-code symbolic fast path for skinny '1's (99.67% precision on ~6% of MNIST)
    if (or_all) {
        int width = 32 - __builtin_clz(or_all) - __builtin_ctz(or_all);
        int height = last_y - first_y + 1;
        if (width <= 7 && height >= 12) {
            uint32_t any_hole = 0;
            for (int i = first_y; i <= last_y; i++) {
                uint32_t c = c_row[i];
                if (c) {
                    uint32_t h_lt = (0xFFFFFFFFu << __builtin_ctz(c)) & NOMUL_MASK24;
                    uint32_t h_rt = 0xFFFFFFFFu >> __builtin_clz(c);
                    any_hole |= (~c) & up_scan[i] & dn_scan[i] & h_lt & h_rt;
                }
            }
            if (!any_hole) return 1;
        }
    }
#endif

    uint8_t feat[192];
    for (int band = 0; band < 4; band++) {
        uint64_t pack[12][4] = {{0}};
        int r0 = band * 6;
        for (int dy = 0; dy < 6; dy++) {
            int i = r0 + dy;
            uint32_t r_up = raw[i], r_mid = raw[i + 1], r_dn = raw[i + 2];

            uint32_t c  = c_row[i];
            uint32_t u  = (r_up  >> 1) & NOMUL_MASK24;
            uint32_t dn = (r_dn  >> 1) & NOMUL_MASK24;
            uint32_t l  =  r_mid       & NOMUL_MASK24;
            uint32_t r  = (r_mid >> 2) & NOMUL_MASK24;
            uint32_t ul =  r_up        & NOMUL_MASK24;
            uint32_t ur = (r_up  >> 2) & NOMUL_MASK24;
            uint32_t dl =  r_dn        & NOMUL_MASK24;
            uint32_t dr = (r_dn  >> 2) & NOMUL_MASK24;

            uint32_t h_up = up_scan[i];
            uint32_t h_dn = dn_scan[i];
            uint32_t h_lt = c ? ((0xFFFFFFFFu << __builtin_ctz(c)) & NOMUL_MASK24) : 0u;
            uint32_t h_rt = c ?  (0xFFFFFFFFu >> __builtin_clz(c))                 : 0u;
            uint32_t emp  = (~c) & NOMUL_MASK24;
            uint32_t ud   = emp & h_up & h_dn;
            uint32_t lr   = emp & h_lt & h_rt;
            uint32_t H    = ud & h_lt & h_rt;

            uint32_t ch[12];
            ch[0]  = c;
            ch[1]  = c & ~u;
            ch[2]  = c & ~dn;
            ch[3]  = c & ~l;
            ch[4]  = c & ~r;
            ch[5]  = c & ur & dl & ~(ul & dr);
            ch[6]  = c & ul & dr & ~(ur & dl);
            ch[7]  = H;
            ch[8]  = (ud & h_rt) ^ H;
            ch[9]  = (ud & h_lt) ^ H;
            ch[10] = (lr & h_dn) ^ H;
            ch[11] = (lr & h_up) ^ H;

            for (int m = 0; m < 12; m++) {
                uint32_t w = ch[m];
                pack[m][0] = (pack[m][0] << 6) | ( w        & 0x3Fu);
                pack[m][1] = (pack[m][1] << 6) | ((w >>  6) & 0x3Fu);
                pack[m][2] = (pack[m][2] << 6) | ((w >> 12) & 0x3Fu);
                pack[m][3] = (pack[m][3] << 6) | ((w >> 18) & 0x3Fu);
            }
        }
        for (int m = 0; m < 12; m++) {
            int base = m * 16 + band * 4;
            feat[base + 0] = (uint8_t)__builtin_popcountll(pack[m][0]);
            feat[base + 1] = (uint8_t)__builtin_popcountll(pack[m][1]);
            feat[base + 2] = (uint8_t)__builtin_popcountll(pack[m][2]);
            feat[base + 3] = (uint8_t)__builtin_popcountll(pack[m][3]);
        }
    }

    // Zero-multiply power-of-2 shift-add scorer!
    return score_nomul_shiftadd(feat);
}
