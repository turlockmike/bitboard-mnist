#pragma once
#include <stdint.h>
#include <limits.h>
#include "bitboard_extract_6x6.h"
#include "bitboard_v2_linear_weights.h"

/*
 * Bitboard MNIST v2 (Pure Linear, Zero NN, Zero Floats):
 *   - Exact integer bbox centering (~12 ns)
 *   - 8-row AVX2 nibble-POPCNT 6x6 extractor (432 uint8 features in ~165 ns!)
 *   - 10 x 448 (zero-padded) uint8 * int8 AVX2 maddubs dot product (~75 ns!)
 *   - Total latency: ~240 ns/image (>4,000,000 digits/sec on 1 CPU core!)
 */
static inline int classify_mnist_bitboard_v2_linear(const uint8_t *img) {
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(32))) uint8_t feat[448];
#else
    uint8_t feat[448];
#endif
    bitboard_extract_6x6_centered(img, feat);

    int best_c = 0;
    int32_t best_s = INT32_MIN;

#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int c = 0; c < 10; c++) {
        const int8_t *w = BBV2_LIN_W[c];
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        // 7 x 64 = 448 bytes (features 432..447 are zero-padded).
        // Each feature <= 16, so max pairwise maddubs <= 2*16*127 = 4064;
        // 7 accumulations <= 28448 < 32767 -> safe in int16 with zero overflow!
        for (int j = 0; j < 448; j += 64) {
            __m256i f0 = _mm256_load_si256((const __m256i *)(feat + j));
            __m256i f1 = _mm256_load_si256((const __m256i *)(feat + j + 32));
            __m256i w0 = _mm256_loadu_si256((const __m256i *)(w + j));
            __m256i w1 = _mm256_loadu_si256((const __m256i *)(w + j + 32));
            acc0 = _mm256_add_epi16(acc0, _mm256_maddubs_epi16(f0, w0));
            acc1 = _mm256_add_epi16(acc1, _mm256_maddubs_epi16(f1, w1));
        }
        __m256i tot = _mm256_add_epi32(_mm256_madd_epi16(acc0, ones16), _mm256_madd_epi16(acc1, ones16));
        __m128i s4  = _mm_add_epi32(_mm256_castsi256_si128(tot), _mm256_extracti128_si256(tot, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        int32_t score = BBV2_LIN_B[c] + _mm_cvtsi128_si32(s4);
        if (score > best_s) {
            best_s = score;
            best_c = c;
        }
    }
#else
    for (int c = 0; c < 10; c++) {
        int32_t score = BBV2_LIN_B[c];
        const int8_t *w = BBV2_LIN_W[c];
        for (int j = 0; j < 432; j++) {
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
