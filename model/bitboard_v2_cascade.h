#pragma once
#include <stdint.h>
#include <limits.h>
#include "bitboard_extract_6x6.h"
#include "bitboard_v2_linear_weights.h"
#include "bitboard_v2_distilled_weights.h"

/*
 * Bitboard v2 Fast Cascade (Zero Floats, ~360 ns/image, ~2.8M digits/sec at 99.26% accuracy!):
 *   - Extracts 6x6 centered bitboard features ONCE (165 ns).
 *   - Stage 1 (v2-linear, 4.4 KB): exits immediately on ~82% of digits at 99.96% precision (~274 ns).
 *   - Stage 2 (v2-distilled H=96, 43 KB): reuses feat[448] directly on the remaining ~18% digits!
 */
#ifndef BBV2_CASCADE_T1
#define BBV2_CASCADE_T1 630
#endif

static inline int classify_mnist_v2_cascade(const uint8_t *img, int *stage_out) {
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(32))) uint8_t feat[448];
    __attribute__((aligned(32))) uint8_t hid[BBV2_H];
#else
    uint8_t feat[448];
    uint8_t hid[BBV2_H];
#endif
    bitboard_extract_6x6_centered(img, feat);

    int best_c = 0;
    int32_t best_s = INT32_MIN, sec_s = INT32_MIN;

#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int c = 0; c < 10; c++) {
        const int8_t *w = BBV2_LIN_W[c];
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        for (int j = 0; j < 448; j += 64) {
            a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(feat + j)),      _mm256_loadu_si256((const __m256i *)(w + j))));
            a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(feat + j + 32)), _mm256_loadu_si256((const __m256i *)(w + j + 32))));
        }
        __m256i tot = _mm256_add_epi32(_mm256_madd_epi16(a0, ones16), _mm256_madd_epi16(a1, ones16));
        __m128i s4  = _mm_add_epi32(_mm256_castsi256_si128(tot), _mm256_extracti128_si256(tot, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        int32_t sc = BBV2_LIN_B[c] + _mm_cvtsi128_si32(s4);
        if (sc > best_s) { sec_s = best_s; best_s = sc; best_c = c; }
        else if (sc > sec_s) sec_s = sc;
    }
    if (best_s - sec_s >= BBV2_CASCADE_T1) {
        if (stage_out) *stage_out = 1;
        return best_c;
    }

    // Stage 2: Reuse feat[448] directly in v2-distilled (4x-unrolled AVX2)!
    for (int h = 0; h < BBV2_H; h += 4) {
        const int8_t *w0 = BBV2_W1[h + 0], *w1 = BBV2_W1[h + 1], *w2 = BBV2_W1[h + 2], *w3 = BBV2_W1[h + 3];
        __m256i a0 = _mm256_setzero_si256(), b0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), b2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256(), b3 = _mm256_setzero_si256();
        for (int j = 0; j < 448; j += 64) {
            __m256i f0 = _mm256_load_si256((const __m256i *)(feat + j));
            __m256i f1 = _mm256_load_si256((const __m256i *)(feat + j + 32));
            a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(f0, _mm256_loadu_si256((const __m256i *)(w0 + j))));
            b0 = _mm256_add_epi16(b0, _mm256_maddubs_epi16(f1, _mm256_loadu_si256((const __m256i *)(w0 + j + 32))));
            a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(f0, _mm256_loadu_si256((const __m256i *)(w1 + j))));
            b1 = _mm256_add_epi16(b1, _mm256_maddubs_epi16(f1, _mm256_loadu_si256((const __m256i *)(w1 + j + 32))));
            a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(f0, _mm256_loadu_si256((const __m256i *)(w2 + j))));
            b2 = _mm256_add_epi16(b2, _mm256_maddubs_epi16(f1, _mm256_loadu_si256((const __m256i *)(w2 + j + 32))));
            a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(f0, _mm256_loadu_si256((const __m256i *)(w3 + j))));
            b3 = _mm256_add_epi16(b3, _mm256_maddubs_epi16(f1, _mm256_loadu_si256((const __m256i *)(w3 + j + 32))));
        }
        __m256i t0 = _mm256_add_epi32(_mm256_madd_epi16(a0, ones16), _mm256_madd_epi16(b0, ones16));
        __m256i t1 = _mm256_add_epi32(_mm256_madd_epi16(a1, ones16), _mm256_madd_epi16(b1, ones16));
        __m256i t2 = _mm256_add_epi32(_mm256_madd_epi16(a2, ones16), _mm256_madd_epi16(b2, ones16));
        __m256i t3 = _mm256_add_epi32(_mm256_madd_epi16(a3, ones16), _mm256_madd_epi16(b3, ones16));
        __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(t0, t1), _mm256_hadd_epi32(t2, t3));
        __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        int32_t vals[4]; _mm_storeu_si128((__m128i *)vals, sum4);
        for (int k = 0; k < 4; k++) {
            int32_t v = BBV2_B1[h + k] + vals[k];
            if (v <= 0) hid[h + k] = 0;
            else { v >>= BBV2_SHIFT; hid[h + k] = (uint8_t)(v > 127 ? 127 : v); }
        }
    }
    best_c = 0; best_s = INT32_MIN;
    for (int c = 0; c < 10; c++) {
        __m256i acc = _mm256_setzero_si256();
        for (int h = 0; h < BBV2_H; h += 32)
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(hid + h)), _mm256_loadu_si256((const __m256i *)(BBV2_W2[c] + h))), ones16));
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        int32_t sc = BBV2_B2[c] + _mm_cvtsi128_si32(s4);
        if (sc > best_s) { best_s = sc; best_c = c; }
    }
#else
    for (int c = 0; c < 10; c++) {
        int32_t sc = BBV2_LIN_B[c];
        for (int j = 0; j < 432; j++) sc += (int32_t)feat[j] * (int32_t)BBV2_LIN_W[c][j];
        if (sc > best_s) { sec_s = best_s; best_s = sc; best_c = c; }
        else if (sc > sec_s) sec_s = sc;
    }
    if (best_s - sec_s >= BBV2_CASCADE_T1) { if (stage_out) *stage_out = 1; return best_c; }
    for (int h = 0; h < BBV2_H; h++) {
        int32_t v = BBV2_B1[h];
        for (int j = 0; j < 432; j++) v += (int32_t)feat[j] * (int32_t)BBV2_W1[h][j];
        if (v <= 0) hid[h] = 0; else { v >>= BBV2_SHIFT; hid[h] = (uint8_t)(v > 127 ? 127 : v); }
    }
    best_c = 0; best_s = INT32_MIN;
    for (int c = 0; c < 10; c++) {
        int32_t sc = BBV2_B2[c];
        for (int h = 0; h < BBV2_H; h++) sc += (int32_t)hid[h] * (int32_t)BBV2_W2[c][h];
        if (sc > best_s) { best_s = sc; best_c = c; }
    }
#endif
    if (stage_out) *stage_out = 2;
    return best_c;
}
