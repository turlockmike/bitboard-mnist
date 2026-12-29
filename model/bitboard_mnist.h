#pragma once
#include <stdint.h>
#include <limits.h>
#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
#include <immintrin.h>
#endif
#include "bitboard_weights.h"

#define BITBOARD_MASK24 0x00FFFFFFu

/*
 * Pure bitwise, zero-float, zero-neural-network MNIST digit classifier.
 *
 * Input:  img — pointer to 784 bytes (28x28 row-major uint8 grayscale image, 0..255).
 * Output: predicted digit 0..9.
 *
 * Pipeline:
 *   1. Threshold the inner 26x26 region at >= 128 into 26 uint32 bitboard rows
 *      (1 AVX2 _mm256_movemask_epi8 instruction per row on x86_64).
 *   2. Compute 12 geometric & topological bitboards over the central 24x24 crop:
 *        - raw ink density
 *        - 4 directional stroke edges (top/bottom horizontal, left/right vertical)
 *        - 2 diagonal stroke detectors ('/' and '\')
 *        - 5 directional cavities via U/D/L/R ray-casting (enclosed holes + L/R/T/B bays)
 *   3. Pool each 24x24 bitboard into a 4x4 grid of 6x6 cells using hardware POPCNT
 *      -> 192 uint8 feature counts in 0..36.
 *   4. Score 10 digit classes with a 10x192 uint8*int8 integer dot product (1.9 KB weights).
 */
static inline int classify_mnist_bitboard(const uint8_t *img) {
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
        for (int k = 0; k < 26; k++) {
            bits |= ((uint32_t)(p[k] >> 7)) << k;
        }
        raw[r] = bits;
    }
#endif

    // Vertical ray-cast scans (has_up, has_dn) on the inner 24x24 crop
    uint32_t c_row[24], up_scan[24], dn_scan[24];
    uint32_t acc = 0;
    for (int i = 0; i < 24; i++) {
        uint32_t c = (raw[i + 1] >> 1) & BITBOARD_MASK24;
        c_row[i] = c;
        acc |= c;
        up_scan[i] = acc;
    }
    acc = 0;
    for (int i = 23; i >= 0; i--) {
        acc |= c_row[i];
        dn_scan[i] = acc;
    }

    // Extract 12 bitwise feature maps and pool into 4x4 grid (6x6 cells -> 192 uint8 counts)
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(32))) uint8_t feat[192];
#else
    uint8_t feat[192];
#endif

    for (int band = 0; band < 4; band++) {
        uint64_t pack[12][4] = {{0}};
        int r0 = band * 6;
        for (int dy = 0; dy < 6; dy++) {
            int i = r0 + dy;
            uint32_t r_up = raw[i], r_mid = raw[i + 1], r_dn = raw[i + 2];

            uint32_t c  = c_row[i];
            uint32_t u  = (r_up  >> 1) & BITBOARD_MASK24;
            uint32_t dn = (r_dn  >> 1) & BITBOARD_MASK24;
            uint32_t l  =  r_mid       & BITBOARD_MASK24;
            uint32_t r  = (r_mid >> 2) & BITBOARD_MASK24;
            uint32_t ul =  r_up        & BITBOARD_MASK24;
            uint32_t ur = (r_up  >> 2) & BITBOARD_MASK24;
            uint32_t dl =  r_dn        & BITBOARD_MASK24;
            uint32_t dr = (r_dn  >> 2) & BITBOARD_MASK24;

            // Horizontal ray-cast scans in 2 CPU instructions (CTZ / CLZ)
            uint32_t h_up = up_scan[i];
            uint32_t h_dn = dn_scan[i];
            uint32_t h_lt = c ? ((0xFFFFFFFFu << __builtin_ctz(c)) & BITBOARD_MASK24) : 0u;
            uint32_t h_rt = c ?  (0xFFFFFFFFu >> __builtin_clz(c))                    : 0u;
            uint32_t emp  = (~c) & BITBOARD_MASK24;
            uint32_t ud   = emp & h_up & h_dn;
            uint32_t lr   = emp & h_lt & h_rt;

            uint32_t ch[12];
            ch[0]  = c;                           // 0: raw ink density
            ch[1]  = c & ~u;                      // 1: top horizontal edge
            ch[2]  = c & ~dn;                     // 2: bottom horizontal edge
            ch[3]  = c & ~l;                      // 3: left vertical edge
            ch[4]  = c & ~r;                      // 4: right vertical edge
            ch[5]  = c & ur & dl & ~(ul & dr);    // 5: '/' diagonal stroke
            ch[6]  = c & ul & dr & ~(ur & dl);    // 6: '\' diagonal stroke
            ch[7]  = ud & h_lt & h_rt;            // 7: enclosed cavity (holes)
            ch[8]  = ud & ~h_lt & h_rt;           // 8: bay opening LEFT  (3, 2-top, 5-bot)
            ch[9]  = ud & h_lt & ~h_rt;           // 9: bay opening RIGHT (5-top, 2-bot, 6-top)
            ch[10] = lr & ~h_up & h_dn;           // 10: cup opening TOP  (4)
            ch[11] = lr & h_up & ~h_dn;           // 11: arch opening BOT (7, 9, 4)

            // Pack 6 rows x 6 bits = 36 bits into a uint64 per (channel, grid_x)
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

    int best_c = 0;
    int32_t best_s = INT32_MIN;

#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    __m256i f0 = _mm256_load_si256((const __m256i *)(feat +   0));
    __m256i f1 = _mm256_load_si256((const __m256i *)(feat +  32));
    __m256i f2 = _mm256_load_si256((const __m256i *)(feat +  64));
    __m256i f3 = _mm256_load_si256((const __m256i *)(feat +  96));
    __m256i f4 = _mm256_load_si256((const __m256i *)(feat + 128));
    __m256i f5 = _mm256_load_si256((const __m256i *)(feat + 160));
    __m256i ones16 = _mm256_set1_epi16(1);

    for (int c = 0; c < 10; c++) {
        const int8_t *w = BITBOARD_WEIGHTS[c];
        __m256i p0 = _mm256_maddubs_epi16(f0, _mm256_loadu_si256((const __m256i *)(w +   0)));
        __m256i p1 = _mm256_maddubs_epi16(f1, _mm256_loadu_si256((const __m256i *)(w +  32)));
        __m256i p2 = _mm256_maddubs_epi16(f2, _mm256_loadu_si256((const __m256i *)(w +  64)));
        __m256i p3 = _mm256_maddubs_epi16(f3, _mm256_loadu_si256((const __m256i *)(w +  96)));
        __m256i p4 = _mm256_maddubs_epi16(f4, _mm256_loadu_si256((const __m256i *)(w + 128)));
        __m256i p5 = _mm256_maddubs_epi16(f5, _mm256_loadu_si256((const __m256i *)(w + 160)));
        __m256i s01 = _mm256_add_epi32(_mm256_madd_epi16(p0, ones16), _mm256_madd_epi16(p1, ones16));
        __m256i s23 = _mm256_add_epi32(_mm256_madd_epi16(p2, ones16), _mm256_madd_epi16(p3, ones16));
        __m256i s45 = _mm256_add_epi32(_mm256_madd_epi16(p4, ones16), _mm256_madd_epi16(p5, ones16));
        __m256i tot = _mm256_add_epi32(_mm256_add_epi32(s01, s23), s45);
        __m128i lo  = _mm256_castsi256_si128(tot);
        __m128i hi  = _mm256_extracti128_si256(tot, 1);
        __m128i s4  = _mm_add_epi32(lo, hi);
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        int32_t score = BITBOARD_BIAS[c] + _mm_cvtsi128_si32(s4);
        if (score > best_s) {
            best_s = score;
            best_c = c;
        }
    }
#else
    for (int c = 0; c < 10; c++) {
        int32_t score = BITBOARD_BIAS[c];
        const int8_t *w = BITBOARD_WEIGHTS[c];
        for (int j = 0; j < 192; j++) {
            score += (int32_t)feat[j] * (int32_t)w[j];
        }
        if (score > best_s) {
            best_s = score;
            best_c = c;
        }
    }
#endif
    return best_c;
}
