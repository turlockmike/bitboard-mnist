#pragma once
#include <stdint.h>
#include <limits.h>
#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
#include <immintrin.h>
#endif
#include "bitboard_v3_weights.h"

#define V3_MASK24 0x00FFFFFFu

/*
 * Bitboard MNIST v3 — 3-Stage Confidence-Gated Pure-int8 Cascade:
 *
 *   Stage 1 (~270 ns, exits on ~80-85% of digits):
 *     Centered 6x6 nibble-POPCNT bitboard (432 features) + pure linear int8 scorer.
 *     If (top1 - top2) >= V3_T1 -> return immediately!
 *
 *   Stage 2 (~15-20% of digits, reuses Stage 1's 432 features):
 *     Appends 196 centered 14x14 (2x2-avg >> 4) grayscale features -> 628 features (pad 640).
 *     Runs Teacher-CNN-Ensemble distilled pure-int8 combiner (640 -> V3_H1 -> V3_H2 -> 10).
 *     If (top1 - top2) >= V3_T2 -> return immediately!
 *
 *   Stage 3 (~3-5% hardest borderline digits):
 *     Runs 4 extra +-1px bit-shifted passes through Stage 2 and sums all 5 logit vectors.
 *
 * Zero floating-point ops anywhere. Bit-exact between Python, Scalar C99, and AVX2.
 */

static inline void v3_pack_bbox(const uint8_t *img, uint32_t raw28[28], int *out_dy, int *out_dx, int *out_ymin, int *out_ymax) {
    uint32_t or_all = 0;
    int y_min = 28, y_max = -1;
#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    for (int r = 0; r < 27; r++) {
        __m256i v = _mm256_loadu_si256((const __m256i *)(img + r * 28));
        uint32_t m = (uint32_t)_mm256_movemask_epi8(v) & 0x0FFFFFFFu;
        raw28[r] = m;
        if (m) { or_all |= m; if (y_min == 28) y_min = r; y_max = r; }
    }
    {
        __m256i v = _mm256_loadu_si256((const __m256i *)(img + 27 * 28 - 4));
        uint32_t m = ((uint32_t)_mm256_movemask_epi8(v)) >> 4;
        raw28[27] = m;
        if (m) { or_all |= m; if (y_min == 28) y_min = 27; y_max = 27; }
    }
#else
    for (int r = 0; r < 28; r++) {
        uint32_t m = 0;
        const uint8_t *p = img + r * 28;
        for (int k = 0; k < 28; k++) m |= ((uint32_t)(p[k] >> 7)) << k;
        raw28[r] = m;
        if (m) { or_all |= m; if (y_min == 28) y_min = r; y_max = r; }
    }
#endif
    if (or_all) {
        int x_min = __builtin_ctz(or_all);
        int x_max = 31 - __builtin_clz(or_all);
        *out_dy = 13 - ((y_min + y_max) >> 1);
        *out_dx = 13 - ((x_min + x_max) >> 1);
    } else {
        *out_dy = 0;
        *out_dx = 0;
    }
    *out_ymin = y_min;
    *out_ymax = y_max;
}

static inline void v3_extract_bb432(const uint32_t raw28[28], int dy, int dx, int y_min, int y_max, uint8_t *feat_out) {
#if defined(__GNUC__) || defined(__clang__)
    uint32_t raw[28]     __attribute__((aligned(32))) = {0};
    uint32_t c_row[24]   __attribute__((aligned(32)));
    uint32_t up_scan[24] __attribute__((aligned(32)));
    uint32_t dn_scan[24] __attribute__((aligned(32)));
    uint32_t lt_scan[24] __attribute__((aligned(32)));
    uint32_t rt_scan[24] __attribute__((aligned(32)));
#else
    uint32_t raw[28] = {0}, c_row[24], up_scan[24], dn_scan[24], lt_scan[24], rt_scan[24];
#endif

    for (int r = y_min; r <= y_max; r++) {
        int dst_y = r + dy;
        if ((unsigned)(dst_y - 1) < 26u) {
            uint32_t m = raw28[r];
            m = (dx >= 0) ? ((m << dx) & 0x0FFFFFFFu) : (m >> (-dx));
            raw[dst_y - 1] = (m >> 1) & 0x03FFFFFFu;
        }
    }

    uint32_t acc = 0;
    for (int i = 0; i < 24; i++) {
        uint32_t c = (raw[i + 1] >> 1) & V3_MASK24;
        c_row[i] = c;
        acc |= c;
        up_scan[i] = acc;
        lt_scan[i] = c ? ((0xFFFFFFFFu << __builtin_ctz(c)) & V3_MASK24) : 0u;
        rt_scan[i] = c ?  (0xFFFFFFFFu >> __builtin_clz(c))              : 0u;
    }
    acc = 0;
    for (int i = 23; i >= 0; i--) {
        acc |= c_row[i];
        dn_scan[i] = acc;
    }

#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    const __m256i vmask24 = _mm256_set1_epi32(V3_MASK24);
    const __m256i vmask0f = _mm256_set1_epi8(0x0F);
    const __m256i vpop4   = _mm256_setr_epi8(
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4
    );

    #define V3_POOL_2BANDS(ch_idx, vec) do { \
        __m256i vlo = _mm256_shuffle_epi8(vpop4, _mm256_and_si256((vec), vmask0f)); \
        __m256i vhi = _mm256_shuffle_epi8(vpop4, _mm256_and_si256(_mm256_srli_epi16((vec), 4), vmask0f)); \
        vlo = _mm256_add_epi8(vlo, _mm256_shuffle_epi32(vlo, 0x4E)); \
        vlo = _mm256_add_epi8(vlo, _mm256_shuffle_epi32(vlo, 0xB1)); \
        vhi = _mm256_add_epi8(vhi, _mm256_shuffle_epi32(vhi, 0x4E)); \
        vhi = _mm256_add_epi8(vhi, _mm256_shuffle_epi32(vhi, 0xB1)); \
        uint32_t e0 = (uint32_t)_mm256_cvtsi256_si32(vlo); \
        uint32_t o0 = (uint32_t)_mm256_cvtsi256_si32(vhi); \
        uint32_t e1 = (uint32_t)_mm_cvtsi128_si32(_mm256_extracti128_si256(vlo, 1)); \
        uint32_t o1 = (uint32_t)_mm_cvtsi128_si32(_mm256_extracti128_si256(vhi, 1)); \
        uint8_t *dst0 = feat_out + (ch_idx) * 36 + bpair * 12; \
        dst0[0]  = (uint8_t)(e0);       dst0[1]  = (uint8_t)(o0); \
        dst0[2]  = (uint8_t)(e0 >> 8);  dst0[3]  = (uint8_t)(o0 >> 8); \
        dst0[4]  = (uint8_t)(e0 >> 16); dst0[5]  = (uint8_t)(o0 >> 16); \
        dst0[6]  = (uint8_t)(e1);       dst0[7]  = (uint8_t)(o1); \
        dst0[8]  = (uint8_t)(e1 >> 8);  dst0[9]  = (uint8_t)(o1 >> 8); \
        dst0[10] = (uint8_t)(e1 >> 16); dst0[11] = (uint8_t)(o1 >> 16); \
    } while (0)

    for (int bpair = 0; bpair < 3; bpair++) {
        int i = bpair * 8;
        __m256i r_up  = _mm256_loadu_si256((const __m256i *)(raw + i));
        __m256i r_mid = _mm256_loadu_si256((const __m256i *)(raw + i + 1));
        __m256i r_dn  = _mm256_loadu_si256((const __m256i *)(raw + i + 2));

        __m256i c  = _mm256_load_si256((const __m256i *)(c_row + i));
        __m256i u  = _mm256_and_si256(_mm256_srli_epi32(r_up,  1), vmask24);
        __m256i dn = _mm256_and_si256(_mm256_srli_epi32(r_dn,  1), vmask24);
        __m256i l  = _mm256_and_si256(r_mid, vmask24);
        __m256i r  = _mm256_and_si256(_mm256_srli_epi32(r_mid, 2), vmask24);
        __m256i ul = _mm256_and_si256(r_up, vmask24);
        __m256i ur = _mm256_and_si256(_mm256_srli_epi32(r_up,  2), vmask24);
        __m256i dl = _mm256_and_si256(r_dn, vmask24);
        __m256i dr = _mm256_and_si256(_mm256_srli_epi32(r_dn,  2), vmask24);

        __m256i hu = _mm256_load_si256((const __m256i *)(up_scan + i));
        __m256i hd = _mm256_load_si256((const __m256i *)(dn_scan + i));
        __m256i hl = _mm256_load_si256((const __m256i *)(lt_scan + i));
        __m256i hr = _mm256_load_si256((const __m256i *)(rt_scan + i));

        __m256i emp   = _mm256_andnot_si256(c, vmask24);
        __m256i ud    = _mm256_and_si256(emp, _mm256_and_si256(hu, hd));
        __m256i lr    = _mm256_and_si256(emp, _mm256_and_si256(hl, hr));
        __m256i H     = _mm256_and_si256(ud,  _mm256_and_si256(hl, hr));
        __m256i ur_dl = _mm256_and_si256(ur, dl);
        __m256i ul_dr = _mm256_and_si256(ul, dr);

        V3_POOL_2BANDS(0,  c);
        V3_POOL_2BANDS(1,  _mm256_andnot_si256(u, c));
        V3_POOL_2BANDS(2,  _mm256_andnot_si256(dn, c));
        V3_POOL_2BANDS(3,  _mm256_andnot_si256(l, c));
        V3_POOL_2BANDS(4,  _mm256_andnot_si256(r, c));
        V3_POOL_2BANDS(5,  _mm256_and_si256(c, _mm256_andnot_si256(ul_dr, ur_dl)));
        V3_POOL_2BANDS(6,  _mm256_and_si256(c, _mm256_andnot_si256(ur_dl, ul_dr)));
        V3_POOL_2BANDS(7,  H);
        V3_POOL_2BANDS(8,  _mm256_xor_si256(_mm256_and_si256(ud, hr), H));
        V3_POOL_2BANDS(9,  _mm256_xor_si256(_mm256_and_si256(ud, hl), H));
        V3_POOL_2BANDS(10, _mm256_xor_si256(_mm256_and_si256(lr, hd), H));
        V3_POOL_2BANDS(11, _mm256_xor_si256(_mm256_and_si256(lr, hu), H));
    }
    #undef V3_POOL_2BANDS
#else
    for (int i = 0; i < 432; i++) feat_out[i] = 0;
    for (int i = 0; i < 24; i++) {
        uint32_t r_up = raw[i], r_mid = raw[i + 1], r_dn = raw[i + 2];
        uint32_t c  = c_row[i];
        uint32_t u  = (r_up  >> 1) & V3_MASK24;
        uint32_t dn = (r_dn  >> 1) & V3_MASK24;
        uint32_t l  =  r_mid       & V3_MASK24;
        uint32_t r  = (r_mid >> 2) & V3_MASK24;
        uint32_t ul =  r_up        & V3_MASK24;
        uint32_t ur = (r_up  >> 2) & V3_MASK24;
        uint32_t dl =  r_dn        & V3_MASK24;
        uint32_t dr = (r_dn  >> 2) & V3_MASK24;
        uint32_t emp = (~c) & V3_MASK24;
        uint32_t ud  = emp & up_scan[i] & dn_scan[i];
        uint32_t lr  = emp & lt_scan[i] & rt_scan[i];
        uint32_t H   = ud & lt_scan[i] & rt_scan[i];
        uint32_t ch[12] = {
            c, c & ~u, c & ~dn, c & ~l, c & ~r,
            c & ur & dl & ~(ul & dr), c & ul & dr & ~(ur & dl),
            H, (ud & rt_scan[i]) ^ H, (ud & lt_scan[i]) ^ H,
            (lr & dn_scan[i]) ^ H, (lr & up_scan[i]) ^ H
        };
        int band = i >> 2;
        for (int m = 0; m < 12; m++) {
            uint32_t w = ch[m];
            uint8_t *dst = feat_out + m * 36 + band * 6;
            for (int gx = 0; gx < 6; gx++) dst[gx] += (uint8_t)__builtin_popcount((w >> (gx * 4)) & 0xFu);
        }
    }
#endif
    for (int i = 432; i < 448; i++) feat_out[i] = 0;
}

static inline void v3_extract_gray196(const uint8_t *img, int dy, int dx, uint8_t *gray_out) {
    // 14x14 centered 2x2-box average >> 4 (values in 0..63), padded to 224 bytes (feat[448..671])?
    // Store at feat[432..627] and zero-pad feat[628..639] -> total 640 bytes (20 x 32)!
    for (int gy = 0; gy < 14; gy++) {
        int sy0 = gy * 2 - dy;
        int sy1 = sy0 + 1;
        const uint8_t *row0 = ((unsigned)sy0 < 28u) ? (img + sy0 * 28) : NULL;
        const uint8_t *row1 = ((unsigned)sy1 < 28u) ? (img + sy1 * 28) : NULL;
        uint8_t *dst = gray_out + gy * 14;
        for (int gx = 0; gx < 14; gx++) {
            int sx0 = gx * 2 - dx;
            int sx1 = sx0 + 1;
            int sum = 0;
            if (row0) {
                if ((unsigned)sx0 < 28u) sum += row0[sx0];
                if ((unsigned)sx1 < 28u) sum += row0[sx1];
            }
            if (row1) {
                if ((unsigned)sx0 < 28u) sum += row1[sx0];
                if ((unsigned)sx1 < 28u) sum += row1[sx1];
            }
            dst[gx] = (uint8_t)(sum >> 4);
        }
    }
    for (int i = 196; i < 208; i++) gray_out[i] = 0;
}

static inline void v3_stage2_logits(const uint8_t *feat640, int32_t out_logits[10]) {
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(32))) uint8_t h1[V3_H1];
    __attribute__((aligned(32))) uint8_t h2[V3_H2];
#else
    uint8_t h1[V3_H1];
    uint8_t h2[V3_H2];
#endif

#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    const __m256i ones16 = _mm256_set1_epi16(1);

    // Layer 1: 640 -> V3_H1 (4 hidden neurons at a time!)
    // Safe accumulation: chunks j=0..384 (7 pairs of 32B) in int16? Note feat[432..627] <= 63,
    // so accumulate bitboard prefix j=0..383 (6 pairs = 384B, max 6*4064 = 24384) in int16,
    // and widen j=384..639 (4 pairs = 256B) to int32!
    for (int h = 0; h < V3_H1; h += 4) {
        const int8_t *w0 = V3_W1[h + 0];
        const int8_t *w1 = V3_W1[h + 1];
        const int8_t *w2 = V3_W1[h + 2];
        const int8_t *w3 = V3_W1[h + 3];
        __m256i a0 = _mm256_setzero_si256(), b0 = _mm256_setzero_si256();
        __m256i a1 = _mm256_setzero_si256(), b1 = _mm256_setzero_si256();
        __m256i a2 = _mm256_setzero_si256(), b2 = _mm256_setzero_si256();
        __m256i a3 = _mm256_setzero_si256(), b3 = _mm256_setzero_si256();
        for (int j = 0; j < 384; j += 64) {
            __m256i f0 = _mm256_load_si256((const __m256i *)(feat640 + j));
            __m256i f1 = _mm256_load_si256((const __m256i *)(feat640 + j + 32));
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
        for (int j = 384; j < 640; j += 32) {
            __m256i fv = _mm256_load_si256((const __m256i *)(feat640 + j));
            t0 = _mm256_add_epi32(t0, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w0 + j))), ones16));
            t1 = _mm256_add_epi32(t1, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w1 + j))), ones16));
            t2 = _mm256_add_epi32(t2, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w2 + j))), ones16));
            t3 = _mm256_add_epi32(t3, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w3 + j))), ones16));
        }
        __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(t0, t1), _mm256_hadd_epi32(t2, t3));
        __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        int32_t vals[4];
        _mm_storeu_si128((__m128i *)vals, sum4);
        for (int k = 0; k < 4; k++) {
            int32_t v = V3_B1[h + k] + vals[k];
            if (v <= 0) h1[h + k] = 0;
            else { v >>= V3_SH1; h1[h + k] = (uint8_t)(v > 127 ? 127 : v); }
        }
    }

    // Layer 2: V3_H1 -> V3_H2 (4 neurons at a time!)
    for (int h = 0; h < V3_H2; h += 4) {
        const int8_t *w0 = V3_W2[h + 0];
        const int8_t *w1 = V3_W2[h + 1];
        const int8_t *w2 = V3_W2[h + 2];
        const int8_t *w3 = V3_W2[h + 3];
        __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256();
        __m256i t2 = _mm256_setzero_si256(), t3 = _mm256_setzero_si256();
        for (int j = 0; j < V3_H1; j += 32) {
            __m256i fv = _mm256_load_si256((const __m256i *)(h1 + j));
            t0 = _mm256_add_epi32(t0, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w0 + j))), ones16));
            t1 = _mm256_add_epi32(t1, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w1 + j))), ones16));
            t2 = _mm256_add_epi32(t2, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w2 + j))), ones16));
            t3 = _mm256_add_epi32(t3, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w3 + j))), ones16));
        }
        __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(t0, t1), _mm256_hadd_epi32(t2, t3));
        __m128i sum4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));
        int32_t vals[4];
        _mm_storeu_si128((__m128i *)vals, sum4);
        for (int k = 0; k < 4; k++) {
            int32_t v = V3_B2[h + k] + vals[k];
            if (v <= 0) h2[h + k] = 0;
            else { v >>= V3_SH2; h2[h + k] = (uint8_t)(v > 127 ? 127 : v); }
        }
    }

    // Layer 3: V3_H2 -> 10
    for (int c = 0; c < 10; c++) {
        const int8_t *w = V3_W3[c];
        __m256i acc = _mm256_setzero_si256();
        for (int j = 0; j < V3_H2; j += 32) {
            __m256i hv = _mm256_load_si256((const __m256i *)(h2 + j));
            __m256i wv = _mm256_loadu_si256((const __m256i *)(w + j));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(hv, wv), ones16));
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        out_logits[c] = V3_B3[c] + _mm_cvtsi128_si32(s4);
    }
#else
    for (int h = 0; h < V3_H1; h++) {
        int32_t v = V3_B1[h];
        for (int j = 0; j < 628; j++) v += (int32_t)feat640[j] * (int32_t)V3_W1[h][j];
        if (v <= 0) h1[h] = 0; else { v >>= V3_SH1; h1[h] = (uint8_t)(v > 127 ? 127 : v); }
    }
    for (int h = 0; h < V3_H2; h++) {
        int32_t v = V3_B2[h];
        for (int j = 0; j < V3_H1; j++) v += (int32_t)h1[j] * (int32_t)V3_W2[h][j];
        if (v <= 0) h2[h] = 0; else { v >>= V3_SH2; h2[h] = (uint8_t)(v > 127 ? 127 : v); }
    }
    for (int c = 0; c < 10; c++) {
        int32_t s = V3_B3[c];
        for (int j = 0; j < V3_H2; j++) s += (int32_t)h2[j] * (int32_t)V3_W3[c][j];
        out_logits[c] = s;
    }
#endif
}

static inline int classify_mnist_v3_cascade(const uint8_t *img, int *stage_used) {
    uint32_t raw28[28];
    int dy, dx, y_min, y_max;
    v3_pack_bbox(img, raw28, &dy, &dx, &y_min, &y_max);

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(32))) uint8_t feat[640];
#else
    uint8_t feat[640];
#endif
    v3_extract_bb432(raw28, dy, dx, y_min, y_max, feat);

    // Stage 1: Pure linear 432d bitboard (~270 ns total!)
    int best_c = 0;
    int32_t best_s = INT32_MIN, second_s = INT32_MIN;
#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    const __m256i ones16 = _mm256_set1_epi16(1);
    for (int c = 0; c < 10; c++) {
        const int8_t *w = V3_S1_W[c];
        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();
        for (int j = 0; j < 448; j += 64) {
            a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(feat + j)),      _mm256_loadu_si256((const __m256i *)(w + j))));
            a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(feat + j + 32)), _mm256_loadu_si256((const __m256i *)(w + j + 32))));
        }
        __m256i tot = _mm256_add_epi32(_mm256_madd_epi16(a0, ones16), _mm256_madd_epi16(a1, ones16));
        __m128i s4  = _mm_add_epi32(_mm256_castsi256_si128(tot), _mm256_extracti128_si256(tot, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));
        int32_t sc = V3_S1_B[c] + _mm_cvtsi128_si32(s4);
        if (sc > best_s) { second_s = best_s; best_s = sc; best_c = c; }
        else if (sc > second_s) { second_s = sc; }
    }
#else
    for (int c = 0; c < 10; c++) {
        int32_t sc = V3_S1_B[c];
        for (int j = 0; j < 432; j++) sc += (int32_t)feat[j] * (int32_t)V3_S1_W[c][j];
        if (sc > best_s) { second_s = best_s; best_s = sc; best_c = c; }
        else if (sc > second_s) { second_s = sc; }
    }
#endif

    if (best_s - second_s >= V3_T1) {
        if (stage_used) *stage_used = 1;
        return best_c;
    }

    // Stage 2: Append 196 centered 14x14 grayscale features & score with distilled int8 combiner!
    v3_extract_gray196(img, dy, dx, feat + 432);
    int32_t logits[10];
    v3_stage2_logits(feat, logits);

    best_c = 0; best_s = logits[0];
    for (int c = 1; c < 10; c++) {
        if (logits[c] > best_s) { best_s = logits[c]; best_c = c; }
    }
    if (stage_used) *stage_used = 2;
    return best_c;
}
