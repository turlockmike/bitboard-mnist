#pragma once
#include <stdint.h>
#include <limits.h>
#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
#include <immintrin.h>
#endif

#define BB6_MASK24 0x00FFFFFFu

/*
 * Centered 6x6 (4x4-pixel nibble) Bitboard Extractor:
 *   - Packs 28x28 uint8 -> 28 uint32 bitboards (>= 128)
 *   - Exact integer bbox centering via bit-shifts (~12 ns)
 *   - Computes 12 geometric & cavity bitboards (8 rows/iter in AVX2)
 *   - Pools 6x6 grid (4x4 cells = 1 nibble wide!) via AVX2 vpshufb POPCNT -> 432 uint8 counts
 *   - Zero-pads feat_out[432..447] for clean 14-YMM (448-byte) AVX2 scoring!
 */
static inline void bitboard_extract_6x6_centered(const uint8_t *img, uint8_t *feat_out) {
    uint32_t raw28[28];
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

#if defined(__GNUC__) || defined(__clang__)
    uint32_t raw[28] __attribute__((aligned(32))) = {0};
    uint32_t c_row[24] __attribute__((aligned(32)));
    uint32_t up_scan[24] __attribute__((aligned(32)));
    uint32_t dn_scan[24] __attribute__((aligned(32)));
    uint32_t lt_scan[24] __attribute__((aligned(32)));
    uint32_t rt_scan[24] __attribute__((aligned(32)));
#else
    uint32_t raw[28] = {0}, c_row[24], up_scan[24], dn_scan[24], lt_scan[24], rt_scan[24];
#endif

    if (or_all) {
        int x_min = __builtin_ctz(or_all);
        int x_max = 31 - __builtin_clz(or_all);
        int dy = 13 - ((y_min + y_max) >> 1);
        int dx = 13 - ((x_min + x_max) >> 1);
        for (int r = y_min; r <= y_max; r++) {
            int dst_y = r + dy;
            if ((unsigned)(dst_y - 1) < 26u) {
                uint32_t m = raw28[r];
                m = (dx >= 0) ? ((m << dx) & 0x0FFFFFFFu) : (m >> (-dx));
                raw[dst_y - 1] = (m >> 1) & 0x03FFFFFFu;
            }
        }
    }

    uint32_t acc = 0;
    for (int i = 0; i < 24; i++) {
        uint32_t c = (raw[i + 1] >> 1) & BB6_MASK24;
        c_row[i] = c;
        acc |= c;
        up_scan[i] = acc;
        lt_scan[i] = c ? ((0xFFFFFFFFu << __builtin_ctz(c)) & BB6_MASK24) : 0u;
        rt_scan[i] = c ?  (0xFFFFFFFFu >> __builtin_clz(c))               : 0u;
    }
    acc = 0;
    for (int i = 23; i >= 0; i--) {
        acc |= c_row[i];
        dn_scan[i] = acc;
    }

#if defined(__AVX2__) && !defined(BITBOARD_SCALAR)
    const __m256i vmask24 = _mm256_set1_epi32(BB6_MASK24);
    const __m256i vmask0f = _mm256_set1_epi8(0x0F);
    const __m256i vpop4   = _mm256_setr_epi8(
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4,
        0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4
    );

    #define BB6_POOL_2BANDS(ch_idx, vec) do { \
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

        BB6_POOL_2BANDS(0,  c);
        BB6_POOL_2BANDS(1,  _mm256_andnot_si256(u, c));
        BB6_POOL_2BANDS(2,  _mm256_andnot_si256(dn, c));
        BB6_POOL_2BANDS(3,  _mm256_andnot_si256(l, c));
        BB6_POOL_2BANDS(4,  _mm256_andnot_si256(r, c));
        BB6_POOL_2BANDS(5,  _mm256_and_si256(c, _mm256_andnot_si256(ul_dr, ur_dl)));
        BB6_POOL_2BANDS(6,  _mm256_and_si256(c, _mm256_andnot_si256(ur_dl, ul_dr)));
        BB6_POOL_2BANDS(7,  H);
        BB6_POOL_2BANDS(8,  _mm256_xor_si256(_mm256_and_si256(ud, hr), H));
        BB6_POOL_2BANDS(9,  _mm256_xor_si256(_mm256_and_si256(ud, hl), H));
        BB6_POOL_2BANDS(10, _mm256_xor_si256(_mm256_and_si256(lr, hd), H));
        BB6_POOL_2BANDS(11, _mm256_xor_si256(_mm256_and_si256(lr, hu), H));
    }
    #undef BB6_POOL_2BANDS
#else
    for (int i = 0; i < 432; i++) feat_out[i] = 0;
    for (int i = 0; i < 24; i++) {
        uint32_t r_up = raw[i], r_mid = raw[i + 1], r_dn = raw[i + 2];
        uint32_t c  = c_row[i];
        uint32_t u  = (r_up  >> 1) & BB6_MASK24;
        uint32_t dn = (r_dn  >> 1) & BB6_MASK24;
        uint32_t l  =  r_mid       & BB6_MASK24;
        uint32_t r  = (r_mid >> 2) & BB6_MASK24;
        uint32_t ul =  r_up        & BB6_MASK24;
        uint32_t ur = (r_up  >> 2) & BB6_MASK24;
        uint32_t dl =  r_dn        & BB6_MASK24;
        uint32_t dr = (r_dn  >> 2) & BB6_MASK24;
        uint32_t emp = (~c) & BB6_MASK24;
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
            for (int gx = 0; gx < 6; gx++) {
                dst[gx] += (uint8_t)__builtin_popcount((w >> (gx * 4)) & 0xFu);
            }
        }
    }
#endif
    for (int i = 432; i < 448; i++) feat_out[i] = 0;
}
