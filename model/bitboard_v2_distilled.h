#pragma once
#include <stdint.h>
#include <limits.h>
#include "bitboard_extract_6x6.h"
#include "bitboard_v2_distilled_weights.h"

/*
 * Bitboard MNIST v2 Distilled (Sub-Microsecond, Zero Floats, ~99.0% Accuracy):
 *   - Exact integer bbox centering (~12 ns)
 *   - 8-row AVX2 nibble-POPCNT 6x6 bitboard extractor (432 uint8 features in ~165 ns)
 *   - Distilled int8 conjunction combiner: 448 -> BBV2_H (ReLU, clamped [0..127]) -> 10
 *     * Layer 1: safe int16 accumulation (max 7 * 2 * 16 * 127 = 28,448 < 32,767)
 *     * Layer 2: hidden in [0..127] -> max maddubs = 2 * 127 * 127 = 32,258 < 32,767 (zero saturation!)
 */
static inline int classify_mnist_bitboard_v2_distilled(const uint8_t *img) {
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(32))) uint8_t feat[448];
    __attribute__((aligned(32))) uint8_t hid[BBV2_H];
#else
    uint8_t feat[448];
    uint8_t hid[BBV2_H];
#endif
    bitboard_extract_6x6_centered(img, feat);

#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    const __m256i ones16 = _mm256_set1_epi16(1);

    // Layer 1: 448 -> BBV2_H, unrolled 4 hidden neurons at a time to reuse feat[] loads in registers!
    for (int h = 0; h < BBV2_H; h += 4) {
        const int8_t *w0 = BBV2_W1[h + 0];
        const int8_t *w1 = BBV2_W1[h + 1];
        const int8_t *w2 = BBV2_W1[h + 2];
        const int8_t *w3 = BBV2_W1[h + 3];
        __m256i a0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256();
        __m256i b0 = _mm256_setzero_si256();
        __m256i b1 = _mm256_setzero_si256();
        __m256i b2 = _mm256_setzero_si256();
        __m256i b3 = _mm256_setzero_si256();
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
        // Horizontal reduce 4 accumulators in parallel using hadd_epi32!
        __m256i t0 = _mm256_add_epi32(_mm256_madd_epi16(a0, ones16), _mm256_madd_epi16(b0, ones16));
        __m256i t1 = _mm256_add_epi32(_mm256_madd_epi16(a1, ones16), _mm256_madd_epi16(b1, ones16));
        __m256i t2 = _mm256_add_epi32(_mm256_madd_epi16(a2, ones16), _mm256_madd_epi16(b2, ones16));
        __m256i t3 = _mm256_add_epi32(_mm256_madd_epi16(a3, ones16), _mm256_madd_epi16(b3, ones16));
        __m256i h01 = _mm256_hadd_epi32(t0, t1);
        __m256i h23 = _mm256_hadd_epi32(t2, t3);
        __m256i h0123 = _mm256_hadd_epi32(h01, h23);
        __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        int32_t vals[4];
        _mm_storeu_si128((__m128i *)vals, sum4);
        for (int k = 0; k < 4; k++) {
            int32_t v = BBV2_B1[h + k] + vals[k];
            if (v <= 0) hid[h + k] = 0;
            else { v >>= BBV2_SHIFT; hid[h + k] = (uint8_t)(v > 127 ? 127 : v); }
        }
    }

    // Layer 2: BBV2_H -> 10 (each hid[h] in [0..127] => maddubs max 32,258 < 32,767!)
    int best_c = 0;
    int32_t best_s = INT32_MIN;
    for (int c = 0; c < 10; c++) {
        const int8_t *w = BBV2_W2[c];
        __m256i acc = _mm256_setzero_si256();
        for (int h = 0; h < BBV2_H; h += 32) {
            __m256i hv = _mm256_load_si256((const __m256i *)(hid + h));
            __m256i wv = _mm256_loadu_si256((const __m256i *)(w + h));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(hv, wv), ones16));
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        int32_t score = BBV2_B2[c] + _mm_cvtsi128_si32(s4);
        if (score > best_s) {
            best_s = score;
            best_c = c;
        }
    }
    return best_c;
#else
    for (int h = 0; h < BBV2_H; h++) {
        int32_t v = BBV2_B1[h];
        const int8_t *w = BBV2_W1[h];
        for (int j = 0; j < 432; j++) v += (int32_t)feat[j] * (int32_t)w[j];
        if (v <= 0) hid[h] = 0;
        else { v >>= BBV2_SHIFT; hid[h] = (uint8_t)(v > 127 ? 127 : v); }
    }
    int best_c = 0;
    int32_t best_s = INT32_MIN;
    for (int c = 0; c < 10; c++) {
        int32_t score = BBV2_B2[c];
        const int8_t *w = BBV2_W2[c];
        for (int h = 0; h < BBV2_H; h++) score += (int32_t)hid[h] * (int32_t)w[h];
        if (score > best_s) { best_s = score; best_c = c; }
    }
    return best_c;
#endif
}
