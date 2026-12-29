"""Iterative, Resumable, Time-Boxed NN-to-C AVX2 Bitboard Compiler.

Automates the full compilation pipeline:
  1. DSL of 26 1-cycle CPU bitboard primitives (each with NumPy eval + Scalar C + 8-row AVX2 codegen).
  2. Greedy anytime residual search: extracts 1 primitive at a time maximizing (Δdev_acc / cost_ns),
     checkpointing to results/compiler_state.json after every single step (--time-budget, --resume).
  3. Automatic standalone AVX2 C codegen (--emit-c):
       - Linear mode: zero-NN, zero-float AVX2 C (~230-270 ns, ~98.5%)
       - Cascade mode (--cascade): auto-emits a 2-stage confidence-gated AVX2 C cascade
         (Stage 1 fast bitboard linear exit + Stage 2 auto-appended 14x14 grayscale + pure-int8
          combiner, optionally distilled from a Teacher CNN via --teacher-logits) -> >99% at ~450 ns!
"""
import argparse
import gzip
import json
import subprocess
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_export import load_mnist
from hillclimb_pass3 import affine_warp_batch

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_fashion_mnist():
    """Load Fashion-MNIST directly from ~/.keras/datasets/fashion-mnist/*.gz (pure Python gzip)."""
    d = Path.home() / ".keras" / "datasets" / "fashion-mnist"
    def read_imgs(p):
        with gzip.open(p, "rb") as f:
            return np.frombuffer(f.read(), dtype=np.uint8, offset=16).reshape(-1, 28, 28).copy()
    def read_lbls(p):
        with gzip.open(p, "rb") as f:
            return np.frombuffer(f.read(), dtype=np.uint8, offset=8).copy()
    return (
        read_imgs(d / "train-images-idx3-ubyte.gz"),
        read_lbls(d / "train-labels-idx1-ubyte.gz"),
        read_imgs(d / "t10k-images-idx3-ubyte.gz"),
        read_lbls(d / "t10k-labels-idx1-ubyte.gz"),
    )

# (name, cost_ns, py_expr, avx2_expr, group)
# Available AVX2 vars (8 uint32 rows in __m256i):
#   c, u, dn, l, r, ul, ur, dl, dr, hu, hd, hl, hr, emp, ud, lr, H, ur_dl, ul_dr
DSL_PRIMITIVES = [
    ("ink_128",    4.0, "c",                        "c",                                                                           "bb128"),
    ("edge_top",   5.0, "c & ~u",                   "_mm256_andnot_si256(u, c)",                                                   "bb128"),
    ("edge_bot",   5.0, "c & ~dn",                  "_mm256_andnot_si256(dn, c)",                                                  "bb128"),
    ("edge_lft",   5.0, "c & ~l",                   "_mm256_andnot_si256(l, c)",                                                   "bb128"),
    ("edge_rgt",   5.0, "c & ~r",                   "_mm256_andnot_si256(r, c)",                                                   "bb128"),
    ("diag_slash", 6.0, "c & ur & dl & ~(ul & dr)", "_mm256_and_si256(c, _mm256_andnot_si256(ul_dr, ur_dl))",                      "bb128"),
    ("diag_bslsh", 6.0, "c & ul & dr & ~(ur & dl)", "_mm256_and_si256(c, _mm256_andnot_si256(ur_dl, ul_dr))",                      "bb128"),
    ("corn_tl",    5.5, "c & ~u & ~l",              "_mm256_andnot_si256(_mm256_or_si256(u, l), c)",                               "bb128"),
    ("corn_tr",    5.5, "c & ~u & ~r",              "_mm256_andnot_si256(_mm256_or_si256(u, r), c)",                               "bb128"),
    ("corn_bl",    5.5, "c & ~dn & ~l",             "_mm256_andnot_si256(_mm256_or_si256(dn, l), c)",                              "bb128"),
    ("corn_br",    5.5, "c & ~dn & ~r",             "_mm256_andnot_si256(_mm256_or_si256(dn, r), c)",                              "bb128"),
    ("in_tl",      5.5, "emp & u & l",              "_mm256_and_si256(emp, _mm256_and_si256(u, l))",                               "bb128"),
    ("in_tr",      5.5, "emp & u & r",              "_mm256_and_si256(emp, _mm256_and_si256(u, r))",                               "bb128"),
    ("in_bl",      5.5, "emp & dn & l",             "_mm256_and_si256(emp, _mm256_and_si256(dn, l))",                              "bb128"),
    ("in_br",      5.5, "emp & dn & r",             "_mm256_and_si256(emp, _mm256_and_si256(dn, r))",                              "bb128"),
    ("tip_top",    6.0, "c & ~u & ~l & ~r",         "_mm256_andnot_si256(_mm256_or_si256(u, _mm256_or_si256(l, r)), c)",           "bb128"),
    ("tip_bot",    6.0, "c & ~dn & ~l & ~r",        "_mm256_andnot_si256(_mm256_or_si256(dn, _mm256_or_si256(l, r)), c)",          "bb128"),
    ("tip_lft",    6.0, "c & ~l & ~u & ~dn",        "_mm256_andnot_si256(_mm256_or_si256(l, _mm256_or_si256(u, dn)), c)",          "bb128"),
    ("tip_rgt",    6.0, "c & ~r & ~u & ~dn",        "_mm256_andnot_si256(_mm256_or_si256(r, _mm256_or_si256(u, dn)), c)",          "bb128"),
    ("cav_hole",   8.0, "H",                        "H",                                                                           "bb128"),
    ("cav_left",   8.0, "(ud & hr) ^ H",            "_mm256_xor_si256(_mm256_and_si256(ud, hr), H)",                               "bb128"),
    ("cav_right",  8.0, "(ud & hl) ^ H",            "_mm256_xor_si256(_mm256_and_si256(ud, hl), H)",                               "bb128"),
    ("cav_top",    8.0, "(lr & hd) ^ H",            "_mm256_xor_si256(_mm256_and_si256(lr, hd), H)",                               "bb128"),
    ("cav_bot",    8.0, "(lr & hu) ^ H",            "_mm256_xor_si256(_mm256_and_si256(lr, hu), H)",                               "bb128"),
]


def center_u8_batch(imgs_u8: np.ndarray) -> np.ndarray:
    out = np.zeros_like(imgs_u8)
    b = imgs_u8 > 127
    for i in range(len(imgs_u8)):
        ys, xs = np.nonzero(b[i])
        if len(xs) == 0:
            continue
        dy = 13 - (int(ys.min()) + int(ys.max())) // 2
        dx = 13 - (int(xs.min()) + int(xs.max())) // 2
        y0 = max(0, -dy); y1 = min(28, 28 - dy)
        x0 = max(0, -dx); x1 = min(28, 28 - dx)
        out[i, y0 + dy : y1 + dy, x0 + dx : x1 + dx] = imgs_u8[i, y0:y1, x0:x1]
    return out


def extract_selected(imgs_u8: np.ndarray, selected: list[str], add_gray: bool = False) -> np.ndarray:
    dsl_map = {n: py_expr for n, _, py_expr, _, _ in DSL_PRIMITIVES}
    cen = center_u8_batch(imgs_u8)
    b = cen > 127
    c  = b[:, 2:26, 2:26]
    u  = b[:, 1:25, 2:26]; dn = b[:, 3:27, 2:26]
    l  = b[:, 2:26, 1:25]; r  = b[:, 2:26, 3:27]
    ul = b[:, 1:25, 1:25]; ur = b[:, 1:25, 3:27]
    dl = b[:, 3:27, 1:25]; dr = b[:, 3:27, 3:27]
    hu = np.maximum.accumulate(c, axis=1)
    hd = np.maximum.accumulate(c[:, ::-1, :], axis=1)[:, ::-1, :]
    hl = np.maximum.accumulate(c, axis=2)
    hr = np.maximum.accumulate(c[:, :, ::-1], axis=2)[:, :, ::-1]
    emp = ~c
    ud = emp & hu & hd; lr = emp & hl & hr; H = ud & hl & hr
    env = dict(c=c, u=u, dn=dn, l=l, r=r, ul=ul, ur=ur, dl=dl, dr=dr,
               hu=hu, hd=hd, hl=hl, hr=hr, emp=emp, ud=ud, lr=lr, H=H)
    N = len(imgs_u8)
    feats = [
        eval(dsl_map[name], {"__builtins__": {}}, env).reshape(N, 6, 4, 6, 4).sum(axis=(2, 4)).reshape(N, 36).astype(np.uint8)
        for name in selected
    ]
    if add_gray:
        g = (cen.astype(np.uint16).reshape(N, 14, 2, 14, 2).sum(axis=(2, 4)) >> 4).reshape(N, 196).astype(np.uint8)
        feats.append(g)
    return np.concatenate(feats, axis=1)


def precompute_dsl_bank(imgs_u8: np.ndarray) -> dict[str, np.ndarray]:
    all_names = [n for n, _, _, _, _ in DSL_PRIMITIVES]
    F_all = extract_selected(imgs_u8, all_names, add_gray=False)
    return {name: F_all[:, i * 36 : (i + 1) * 36].astype(np.float32) for i, name in enumerate(all_names)}


def fast_ridge_score(F_tr: np.ndarray, Y_oh: np.ndarray, F_dv: np.ndarray, y_dv: np.ndarray) -> float:
    D = F_tr.shape[1]
    A = F_tr.T @ F_tr + 25.0 * np.eye(D, dtype=np.float32)
    W = np.linalg.solve(A, F_tr.T @ Y_oh)
    return float((np.argmax(F_dv @ W, axis=1) == y_dv).mean())


def emit_avx2_cascade_c(
    selected: list[str],
    S1_W: np.ndarray, S1_B: np.ndarray, T1: int,
    W1: np.ndarray, B1: np.ndarray, sh1: int,
    W2: np.ndarray, B2: np.ndarray, sh2: int,
    W3: np.ndarray, B3: np.ndarray,
    out_path: Path,
):
    """Automatically generate a standalone, zero-float, AVX2 2-Stage Cascade C header."""
    dsl_map = {n: (py_e, avx_e) for n, _, py_e, avx_e, _ in DSL_PRIMITIVES}
    n_ch = len(selected)
    n_bb = n_ch * 36
    n_bb_pad = ((n_bb + 63) // 64) * 64
    n_tot = n_bb + 196
    n_tot_pad = ((n_tot + 31) // 32) * 32
    H1, H2 = W1.shape[0], W2.shape[0]

    S1_pad = np.zeros((10, n_bb_pad), dtype=np.int8); S1_pad[:, :n_bb] = S1_W
    W1_pad = np.zeros((H1, n_tot_pad), dtype=np.int8); W1_pad[:, :n_tot] = W1

    lines = [
        "#pragma once",
        "#include <stdint.h>",
        "#include <limits.h>",
        "#include <immintrin.h>",
        "",
        f"/* AUTO-GENERATED by scripts/nn_compiler.py (AVX2 2-Stage Cascade) */",
        f"/* Auto-selected primitives ({n_ch}): {', '.join(selected)} + 14x14 grayscale */",
        f"#define AC_N_BB      {n_bb}",
        f"#define AC_N_BB_PAD  {n_bb_pad}",
        f"#define AC_N_TOT_PAD {n_tot_pad}",
        f"#define AC_H1        {H1}",
        f"#define AC_H2        {H2}",
        f"#define AC_SH1       {sh1}",
        f"#define AC_SH2       {sh2}",
        f"#define AC_T1        {T1}",
        "",
        "static const int32_t AC_S1_B[10] = {" + ", ".join(str(int(v)) for v in S1_B) + "};",
        f"static const int8_t AC_S1_W[10][{n_bb_pad}] = {{",
    ]
    for c in range(10):
        lines.append("    {" + ", ".join(f"{int(v):4d}" for v in S1_pad[c]) + "},")
    lines += ["};", f"static const int32_t AC_B1[{H1}] = {{" + ", ".join(str(int(v)) for v in B1) + "};",
              f"static const int8_t AC_W1[{H1}][{n_tot_pad}] = {{"]
    for h in range(H1):
        lines.append("    {" + ", ".join(f"{int(v):4d}" for v in W1_pad[h]) + "},")
    lines += ["};", f"static const int32_t AC_B2[{H2}] = {{" + ", ".join(str(int(v)) for v in B2) + "};",
              f"static const int8_t AC_W2[{H2}][{H1}] = {{"]
    for h in range(H2):
        lines.append("    {" + ", ".join(f"{int(v):4d}" for v in W2[h]) + "},")
    lines += ["};", "static const int32_t AC_B3[10] = {" + ", ".join(str(int(v)) for v in B3) + "};",
              f"static const int8_t AC_W3[10][{H2}] = {{"]
    for c in range(10):
        lines.append("    {" + ", ".join(f"{int(v):4d}" for v in W3[c]) + "},")
    lines += ["};", ""]

    # Emit AVX2 feature extractor + 2-stage cascade function
    lines += [
        "static inline int classify_auto_cascade_avx2(const uint8_t *img, int *stage_out) {",
        "    const uint32_t M24 = 0x00FFFFFFu;",
        "    uint32_t raw28[28], or_all = 0;",
        "    int y_min = 28, y_max = -1;",
        "    for (int r = 0; r < 27; r++) {",
        "        uint32_t m = (uint32_t)_mm256_movemask_epi8(_mm256_loadu_si256((const __m256i *)(img + r * 28))) & 0x0FFFFFFFu;",
        "        raw28[r] = m; if (m) { or_all |= m; if (y_min == 28) y_min = r; y_max = r; }",
        "    }",
        "    { uint32_t m = ((uint32_t)_mm256_movemask_epi8(_mm256_loadu_si256((const __m256i *)(img + 27 * 28 - 4)))) >> 4;",
        "      raw28[27] = m; if (m) { or_all |= m; if (y_min == 28) y_min = 27; y_max = 27; } }",
        "    uint32_t raw[28] __attribute__((aligned(32))) = {0};",
        "    uint32_t c_row[24] __attribute__((aligned(32))), up_s[24] __attribute__((aligned(32))), dn_s[24] __attribute__((aligned(32)));",
        "    uint32_t lt_s[24] __attribute__((aligned(32))), rt_s[24] __attribute__((aligned(32)));",
        "    int dy = 0, dx = 0;",
        "    if (or_all) {",
        "        dy = 13 - ((y_min + y_max) >> 1);",
        "        dx = 13 - ((__builtin_ctz(or_all) + 31 - __builtin_clz(or_all)) >> 1);",
        "        for (int r = y_min; r <= y_max; r++) {",
        "            int dst_y = r + dy;",
        "            if ((unsigned)(dst_y - 1) < 26u) {",
        "                uint32_t m = (dx >= 0) ? ((raw28[r] << dx) & 0x0FFFFFFFu) : (raw28[r] >> (-dx));",
        "                raw[dst_y - 1] = (m >> 1) & 0x03FFFFFFu;",
        "            }",
        "        }",
        "    }",
        "    uint32_t acc = 0;",
        "    for (int i = 0; i < 24; i++) {",
        "        uint32_t c = (raw[i + 1] >> 1) & M24; c_row[i] = c; acc |= c; up_s[i] = acc;",
        "        lt_s[i] = c ? ((0xFFFFFFFFu << __builtin_ctz(c)) & M24) : 0u;",
        "        rt_s[i] = c ? (0xFFFFFFFFu >> __builtin_clz(c)) : 0u;",
        "    }",
        "    acc = 0; for (int i = 23; i >= 0; i--) { acc |= c_row[i]; dn_s[i] = acc; }",
        f"    __attribute__((aligned(32))) uint8_t feat[{n_tot_pad}];",
        "    const __m256i vm24 = _mm256_set1_epi32(M24), vm0f = _mm256_set1_epi8(0x0F);",
        "    const __m256i vpop4 = _mm256_setr_epi8(0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4, 0,1,1,2,1,2,2,3,1,2,2,3,2,3,3,4);",
        "    #define AC_POOL2(idx, vec) do { \\",
        "        __m256i vlo = _mm256_shuffle_epi8(vpop4, _mm256_and_si256((vec), vm0f)); \\",
        "        __m256i vhi = _mm256_shuffle_epi8(vpop4, _mm256_and_si256(_mm256_srli_epi16((vec), 4), vm0f)); \\",
        "        vlo = _mm256_add_epi8(vlo, _mm256_shuffle_epi32(vlo, 0x4E)); vlo = _mm256_add_epi8(vlo, _mm256_shuffle_epi32(vlo, 0xB1)); \\",
        "        vhi = _mm256_add_epi8(vhi, _mm256_shuffle_epi32(vhi, 0x4E)); vhi = _mm256_add_epi8(vhi, _mm256_shuffle_epi32(vhi, 0xB1)); \\",
        "        uint32_t e0 = (uint32_t)_mm256_cvtsi256_si32(vlo), o0 = (uint32_t)_mm256_cvtsi256_si32(vhi); \\",
        "        uint32_t e1 = (uint32_t)_mm_cvtsi128_si32(_mm256_extracti128_si256(vlo, 1)), o1 = (uint32_t)_mm_cvtsi128_si32(_mm256_extracti128_si256(vhi, 1)); \\",
        "        uint8_t *d = feat + (idx)*36 + bp*12; \\",
        "        d[0]=e0; d[1]=o0; d[2]=e0>>8; d[3]=o0>>8; d[4]=e0>>16; d[5]=o0>>16; \\",
        "        d[6]=e1; d[7]=o1; d[8]=e1>>8; d[9]=o1>>8; d[10]=e1>>16; d[11]=o1>>16; \\",
        "    } while (0)",
        "    for (int bp = 0; bp < 3; bp++) {",
        "        int i = bp * 8;",
        "        __m256i ru = _mm256_loadu_si256((const __m256i *)(raw + i)), rm = _mm256_loadu_si256((const __m256i *)(raw + i + 1)), rd = _mm256_loadu_si256((const __m256i *)(raw + i + 2));",
        "        __m256i c = _mm256_load_si256((const __m256i *)(c_row + i));",
        "        __m256i u = _mm256_and_si256(_mm256_srli_epi32(ru, 1), vm24), dn = _mm256_and_si256(_mm256_srli_epi32(rd, 1), vm24);",
        "        __m256i l = _mm256_and_si256(rm, vm24), r = _mm256_and_si256(_mm256_srli_epi32(rm, 2), vm24);",
        "        __m256i ul = _mm256_and_si256(ru, vm24), ur = _mm256_and_si256(_mm256_srli_epi32(ru, 2), vm24);",
        "        __m256i dl = _mm256_and_si256(rd, vm24), dr = _mm256_and_si256(_mm256_srli_epi32(rd, 2), vm24);",
        "        __m256i hu = _mm256_load_si256((const __m256i *)(up_s + i)), hd = _mm256_load_si256((const __m256i *)(dn_s + i));",
        "        __m256i hl = _mm256_load_si256((const __m256i *)(lt_s + i)), hr = _mm256_load_si256((const __m256i *)(rt_s + i));",
        "        __m256i emp = _mm256_andnot_si256(c, vm24), ud = _mm256_and_si256(emp, _mm256_and_si256(hu, hd)), lr = _mm256_and_si256(emp, _mm256_and_si256(hl, hr));",
        "        __m256i H = _mm256_and_si256(ud, _mm256_and_si256(hl, hr));",
        "        __m256i ur_dl = _mm256_and_si256(ur, dl), ul_dr = _mm256_and_si256(ul, dr);",
        "        (void)u;(void)dn;(void)l;(void)r;(void)ul;(void)ur;(void)dl;(void)dr;(void)ud;(void)lr;(void)H;(void)ur_dl;(void)ul_dr;",
    ]
    for idx, name in enumerate(selected):
        avx_expr = dsl_map[name][1]
        lines.append(f"        AC_POOL2({idx}, {avx_expr}); /* {name} */")
    lines += [
        "    }",
        "    #undef AC_POOL2",
        f"    for (int i = {n_bb}; i < {n_bb_pad}; i++) feat[i] = 0;",
        "    const __m256i ones16 = _mm256_set1_epi16(1);",
        "    int best_c = 0; int32_t best_s = INT32_MIN, sec_s = INT32_MIN;",
        "    for (int c = 0; c < 10; c++) {",
        "        const int8_t *w = AC_S1_W[c];",
        "        __m256i a0 = _mm256_setzero_si256(), a1 = _mm256_setzero_si256();",
        f"        for (int j = 0; j < {n_bb_pad}; j += 64) {{",
        "            a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(feat + j)), _mm256_loadu_si256((const __m256i *)(w + j))));",
        "            a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(feat + j + 32)), _mm256_loadu_si256((const __m256i *)(w + j + 32))));",
        "        }",
        "        __m256i tot = _mm256_add_epi32(_mm256_madd_epi16(a0, ones16), _mm256_madd_epi16(a1, ones16));",
        "        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(tot), _mm256_extracti128_si256(tot, 1));",
        "        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E)); s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));",
        "        int32_t sc = AC_S1_B[c] + _mm_cvtsi128_si32(s4);",
        "        if (sc > best_s) { sec_s = best_s; best_s = sc; best_c = c; } else if (sc > sec_s) sec_s = sc;",
        "    }",
        "    if (best_s - sec_s >= AC_T1) { if (stage_out) *stage_out = 1; return best_c; }",
        "    /* Stage 2: append 196 centered 14x14 grayscale features & run pure-int8 combiner */",
        f"    uint8_t *gout = feat + {n_bb};",
        "    for (int gy = 0; gy < 14; gy++) {",
        "        int sy0 = gy * 2 - dy, sy1 = sy0 + 1;",
        "        const uint8_t *r0 = ((unsigned)sy0 < 28u) ? (img + sy0 * 28) : NULL;",
        "        const uint8_t *r1 = ((unsigned)sy1 < 28u) ? (img + sy1 * 28) : NULL;",
        "        for (int gx = 0; gx < 14; gx++) {",
        "            int sx0 = gx * 2 - dx, sx1 = sx0 + 1, sum = 0;",
        "            if (r0) { if ((unsigned)sx0 < 28u) sum += r0[sx0]; if ((unsigned)sx1 < 28u) sum += r0[sx1]; }",
        "            if (r1) { if ((unsigned)sx0 < 28u) sum += r1[sx0]; if ((unsigned)sx1 < 28u) sum += r1[sx1]; }",
        "            gout[gy * 14 + gx] = (uint8_t)(sum >> 4);",
        "        }",
        "    }",
        f"    for (int i = {n_tot}; i < {n_tot_pad}; i++) feat[i] = 0;",
        f"    __attribute__((aligned(32))) uint8_t h1[{H1}], h2[{H2}];",
        f"    for (int h = 0; h < {H1}; h += 4) {{",
        "        const int8_t *w0 = AC_W1[h], *w1 = AC_W1[h+1], *w2 = AC_W1[h+2], *w3 = AC_W1[h+3];",
        "        __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256(), t2 = _mm256_setzero_si256(), t3 = _mm256_setzero_si256();",
        f"        for (int j = 0; j < {n_tot_pad}; j += 32) {{",
        "            __m256i fv = _mm256_load_si256((const __m256i *)(feat + j));",
        "            t0 = _mm256_add_epi32(t0, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w0 + j))), ones16));",
        "            t1 = _mm256_add_epi32(t1, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w1 + j))), ones16));",
        "            t2 = _mm256_add_epi32(t2, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w2 + j))), ones16));",
        "            t3 = _mm256_add_epi32(t3, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w3 + j))), ones16));",
        "        }",
        "        __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(t0, t1), _mm256_hadd_epi32(t2, t3));",
        "        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));",
        "        int32_t vals[4]; _mm_storeu_si128((__m128i *)vals, s4);",
        "        for (int k = 0; k < 4; k++) { int32_t v = AC_B1[h+k] + vals[k]; h1[h+k] = (v <= 0) ? 0 : (uint8_t)((v >> AC_SH1) > 127 ? 127 : (v >> AC_SH1)); }",
        "    }",
        f"    for (int h = 0; h < {H2}; h += 4) {{",
        "        const int8_t *w0 = AC_W2[h], *w1 = AC_W2[h+1], *w2 = AC_W2[h+2], *w3 = AC_W2[h+3];",
        "        __m256i t0 = _mm256_setzero_si256(), t1 = _mm256_setzero_si256(), t2 = _mm256_setzero_si256(), t3 = _mm256_setzero_si256();",
        f"        for (int j = 0; j < {H1}; j += 32) {{",
        "            __m256i fv = _mm256_load_si256((const __m256i *)(h1 + j));",
        "            t0 = _mm256_add_epi32(t0, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w0 + j))), ones16));",
        "            t1 = _mm256_add_epi32(t1, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w1 + j))), ones16));",
        "            t2 = _mm256_add_epi32(t2, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w2 + j))), ones16));",
        "            t3 = _mm256_add_epi32(t3, _mm256_madd_epi16(_mm256_maddubs_epi16(fv, _mm256_loadu_si256((const __m256i *)(w3 + j))), ones16));",
        "        }",
        "        __m256i h0123 = _mm256_hadd_epi32(_mm256_hadd_epi32(t0, t1), _mm256_hadd_epi32(t2, t3));",
        "        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(h0123), _mm256_extracti128_si256(h0123, 1));",
        "        int32_t vals[4]; _mm_storeu_si128((__m128i *)vals, s4);",
        "        for (int k = 0; k < 4; k++) { int32_t v = AC_B2[h+k] + vals[k]; h2[h+k] = (v <= 0) ? 0 : (uint8_t)((v >> AC_SH2) > 127 ? 127 : (v >> AC_SH2)); }",
        "    }",
        "    best_c = 0; best_s = INT32_MIN;",
        "    for (int c = 0; c < 10; c++) {",
        "        __m256i a = _mm256_setzero_si256();",
        f"        for (int j = 0; j < {H2}; j += 32)",
        "            a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_load_si256((const __m256i *)(h2 + j)), _mm256_loadu_si256((const __m256i *)(AC_W3[c] + j))), ones16));",
        "        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));",
        "        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4E)); s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xB1));",
        "        int32_t sc = AC_B3[c] + _mm_cvtsi128_si32(s4);",
        "        if (sc > best_s) { best_s = sc; best_c = c; }",
        "    }",
        "    if (stage_out) *stage_out = 2;",
        "    return best_c;",
        "}",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["mnist", "fashion"], default="mnist")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-steps", type=int, default=12)
    parser.add_argument("--time-budget", type=float, default=120.0)
    parser.add_argument("--cost-penalty", type=float, default=0.00015)
    parser.add_argument("--cascade", action="store_true", help="Compile 2-stage AVX2 cascade (Stage 1 linear + Stage 2 int8)")
    parser.add_argument("--aug-copies", type=int, default=5)
    parser.add_argument("--emit-c", action="store_true")
    args = parser.parse_args()

    suffix = "" if args.dataset == "mnist" else f"_{args.dataset}"
    state_path = REPO_ROOT / "results" / f"compiler_state{suffix}.json"
    t_start = time.perf_counter()

    x_train, y_train, x_test, y_test = load_mnist() if args.dataset == "mnist" else load_fashion_mnist()
    x_tr, y_tr = x_train[:50000], y_train[:50000]
    x_dv, y_dv = x_train[50000:], y_train[50000:]

    if args.resume and state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        selected = list(state["selected"])
        history = list(state["history"])
        print(f"Resumed compilation from step {len(selected)}: {selected}", flush=True)
    else:
        selected, history = [], []

    if len(selected) < args.max_steps:
        print("Precomputing 24-primitive AVX2 DSL bank on 50k train / 10k dev...", flush=True)
        bank_tr = precompute_dsl_bank(x_tr)
        bank_dv = precompute_dsl_bank(x_dv)
        Y_oh = np.eye(10, dtype=np.float32)[y_tr]
        cur_F_tr = np.concatenate([bank_tr[n] for n in selected], axis=1) if selected else None
        cur_F_dv = np.concatenate([bank_dv[n] for n in selected], axis=1) if selected else None
        cur_acc = fast_ridge_score(cur_F_tr, Y_oh, cur_F_dv, y_dv) if selected else 0.0

        while len(selected) < args.max_steps and (time.perf_counter() - t_start) < args.time_budget:
            best_choice, best_obj, best_acc = None, -1e9, cur_acc
            for name, cost_ns, _, _, _ in DSL_PRIMITIVES:
                if name in selected:
                    continue
                cand_tr = bank_tr[name] if cur_F_tr is None else np.concatenate([cur_F_tr, bank_tr[name]], axis=1)
                cand_dv = bank_dv[name] if cur_F_dv is None else np.concatenate([cur_F_dv, bank_dv[name]], axis=1)
                acc = fast_ridge_score(cand_tr, Y_oh, cand_dv, y_dv)
                obj = (acc - cur_acc) - args.cost_penalty * cost_ns
                if obj > best_obj:
                    best_obj, best_acc, best_choice = obj, acc, (name, cost_ns)
            name, cost_ns = best_choice
            selected.append(name)
            cur_F_tr = bank_tr[name] if cur_F_tr is None else np.concatenate([cur_F_tr, bank_tr[name]], axis=1)
            cur_F_dv = bank_dv[name] if cur_F_dv is None else np.concatenate([cur_F_dv, bank_dv[name]], axis=1)
            delta = (best_acc - cur_acc) * 100.0
            cur_acc = best_acc
            history.append({"step": len(selected), "primitive": name, "cost_ns": cost_ns,
                            "ridge_dev_acc_pct": round(cur_acc * 100.0, 2), "delta_pct": round(delta, 2)})
            print(f"  Step {len(selected):2d}: +{name:11s} (cost={cost_ns:4.1f}) -> ridge dev acc = {cur_acc*100:5.2f}% ({delta:+5.2f}%)", flush=True)
            state_path.write_text(json.dumps({"selected": selected, "history": history}, indent=2) + "\n", encoding="utf-8")

    if not args.cascade:
        return

    # Build (1 + aug_copies)x augmented training set (NO teacher — pure hard labels!)
    rng = np.random.default_rng(2026)
    if args.dataset == "fashion":
        # Fashion-MNIST benefits from mild shift/scale + horizontal flip (shoes/bags/shirts flip cleanly!)
        imgs_list = [x_tr, x_tr[:, :, ::-1].copy()]
        for k in range(max(0, args.aug_copies - 1)):
            base = x_tr if (k % 2 == 0) else x_tr[:, :, ::-1].copy()
            imgs_list.append(affine_warp_batch(base, rng, rot_deg=6.0, shift_px=1.5, scale_j=0.06, shear_j=0.05))
    else:
        imgs_list = [x_tr] + [affine_warp_batch(x_tr, rng, rot_deg=14.0, shift_px=1.5, scale_j=0.08, shear_j=0.10) for _ in range(args.aug_copies)]
    x_aug = np.concatenate(imgs_list, axis=0)
    y_aug = np.tile(y_tr, len(imgs_list))

    print(f"\nExtracting auto-selected {len(selected)} primitives + 14x14 grayscale on {len(x_aug):,} images...", flush=True)
    F_aug = extract_selected(x_aug, selected, add_gray=True)
    F_dv  = extract_selected(x_dv, selected, add_gray=True)
    F_te  = extract_selected(x_test, selected, add_gray=True)
    n_bb = len(selected) * 36

    # Stage 1 linear (auto-selected primitives only!)
    torch.manual_seed(0)
    X1 = torch.tensor(F_aug[:, :n_bb].astype(np.float32) / 16.0)
    Y1 = torch.tensor(y_aug, dtype=torch.long)
    lin1 = nn.Linear(n_bb, 10)
    opt = torch.optim.AdamW(lin1.parameters(), lr=0.04, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    for _ in range(20):
        perm = torch.randperm(len(X1))
        for i in range(0, len(X1), 2048):
            idx = perm[i : i + 2048]
            loss = F.cross_entropy(lin1(X1[idx]), Y1[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    with torch.no_grad():
        W = lin1.weight.numpy() / 16.0; b = lin1.bias.numpy()
        sc = 127.0 / np.max(np.abs(W))
        S1_W = np.round(W * sc).astype(np.int8); S1_B = np.round(b * sc).astype(np.int32)
        L1_tr = F_aug[:50000, :n_bb].astype(np.int32) @ S1_W.astype(np.int32).T + S1_B
        m1_tr = np.sort(L1_tr, axis=1)[:, -1] - np.sort(L1_tr, axis=1)[:, -2]
        # Calibrate Stage-1 exit margin on train so exit precision is high (mnist: ~82%, fashion: ~55% since harder!)
        q_s1 = 0.18 if args.dataset == "mnist" else 0.45
        T1 = int(np.quantile(m1_tr, q_s1))
        L1_dv = F_dv[:, :n_bb].astype(np.int32) @ S1_W.astype(np.int32).T + S1_B
        p1_dv = np.argmax(L1_dv, axis=1)
        m1_dv = np.sort(L1_dv, axis=1)[:, -1] - np.sort(L1_dv, axis=1)[:, -2]
        L1_te = F_te[:, :n_bb].astype(np.int32) @ S1_W.astype(np.int32).T + S1_B
        p1_te = np.argmax(L1_te, axis=1)
        m1_te = np.sort(L1_te, axis=1)[:, -1] - np.sort(L1_te, axis=1)[:, -2]
    print(f"Auto Stage 1 ({len(selected)} prims) dev: {(p1_dv==y_dv).mean()*100:.2f}% | T1={T1} (S1 exit={(m1_dv>=T1).mean()*100:.1f}%, exit acc={(p1_dv[m1_dv>=T1]==y_dv[m1_dv>=T1]).mean()*100:.2f}%)", flush=True)

    # Stage 2 pure-int8 combiner (NO teacher — hard labels + label smoothing 0.05!)
    H1, H2 = 160, 64
    torch.manual_seed(0)
    X2 = torch.tensor(F_aug.astype(np.float32) / 64.0)
    net = nn.Sequential(nn.Linear(F_aug.shape[1], H1), nn.ReLU(), nn.Linear(H1, H2), nn.ReLU(), nn.Linear(H2, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=45)
    for _ in range(45):
        perm = torch.randperm(len(X2))
        for i in range(0, len(X2), 2048):
            idx = perm[i : i + 2048]
            loss = F.cross_entropy(net(X2[idx]), Y1[idx], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    with torch.no_grad():
        W1 = net[0].weight.numpy() / 64.0; b1 = net[0].bias.numpy()
        W2 = net[2].weight.numpy();        b2 = net[2].bias.numpy()
        W3 = net[4].weight.numpy();        b3 = net[4].bias.numpy()
        s1 = 127.0 / np.max(np.abs(W1)); W1_i8 = np.round(W1 * s1).astype(np.int8); b1_i32 = np.round(b1 * s1).astype(np.int32)
        h1_tr = np.maximum(0, F_aug[:15000].astype(np.int32) @ W1_i8.astype(np.int32).T + b1_i32)
        sh1 = max(0, int(np.ceil(np.log2(max(int(h1_tr.max()), 1) / 127.0))))
        h1u = np.clip(h1_tr >> sh1, 0, 127).astype(np.int32)
        s2 = 127.0 / np.max(np.abs(W2)); W2_i8 = np.round(W2 * s2).astype(np.int8); b2_i32 = np.round(b2 * s1 * s2 / (2 ** sh1)).astype(np.int32)
        h2_tr = np.maximum(0, h1u @ W2_i8.astype(np.int32).T + b2_i32)
        sh2 = max(0, int(np.ceil(np.log2(max(int(h2_tr.max()), 1) / 127.0))))
        s3 = 127.0 / np.max(np.abs(W3)); W3_i8 = np.round(W3 * s3).astype(np.int8); b3_i32 = np.round(b3 * s1 * s2 * s3 / (2 ** (sh1 + sh2))).astype(np.int32)

        def s2_infer(Fi):
            h1 = np.clip(np.maximum(0, Fi.astype(np.int32) @ W1_i8.astype(np.int32).T + b1_i32) >> sh1, 0, 127).astype(np.int32)
            h2 = np.clip(np.maximum(0, h1 @ W2_i8.astype(np.int32).T + b2_i32) >> sh2, 0, 127).astype(np.int32)
            return np.argmax(h2 @ W3_i8.astype(np.int32).T + b3_i32, axis=1)

        p2_dv = s2_infer(F_dv)
        p2_te = s2_infer(F_te)
        casc_dv = np.where(m1_dv >= T1, p1_dv, p2_dv)
        casc_te = np.where(m1_te >= T1, p1_te, p2_te)
        print(f"Auto Stage 2 (NO teacher!) dev: {(p2_dv==y_dv).mean()*100:.2f}% | official test: {(p2_te==y_test).mean()*100:.2f}%", flush=True)
        print(f"Auto 2-Stage Cascade       dev: {(casc_dv==y_dv).mean()*100:.2f}% | official test: {(casc_te==y_test).mean()*100:.2f}% (S1 exit={(m1_te>=T1).mean()*100:.1f}%)", flush=True)

    if args.emit_c:
        hdr = REPO_ROOT / "model" / f"auto_compiled{suffix}.h"
        emit_avx2_cascade_c(selected, S1_W, S1_B, T1, W1_i8, b1_i32, sh1, W2_i8, b2_i32, sh2, W3_i8, b3_i32, hdr)
        print(f"Emitted AVX2 2-Stage Cascade C header -> {hdr}", flush=True)
        x_test.astype(np.uint8).tofile(REPO_ROOT / "data" / f"test{suffix}_imgs.bin")
        y_test.astype(np.uint8).tofile(REPO_ROOT / "data" / f"test{suffix}_lbls.bin")
        driver = REPO_ROOT / "data" / f"verify_auto{suffix}.c"
        driver.write_text(f"""#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "auto_compiled{suffix}.h"
int main(void){{
    const int N=10000; uint8_t *im=malloc(N*784), *lb=malloc(N);
    FILE *f1=fopen("data/test{suffix}_imgs.bin","rb"), *f2=fopen("data/test{suffix}_lbls.bin","rb");
    if(!f1||!f2||fread(im,784,N,f1)!=N||fread(lb,1,N,f2)!=N) return 1;
    fclose(f1); fclose(f2);
    int ok=0, s1=0, s1ok=0, s2=0, s2ok=0;
    for(int i=0;i<N;i++){{ int st=0; int p=classify_auto_cascade_avx2(im+i*784,&st);
        if(st==1){{s1++; if(p==lb[i]){{ok++;s1ok++;}}}} else {{s2++; if(p==lb[i]){{ok++;s2ok++;}}}} }}
    volatile int sink=0; struct timespec t0,t1; clock_gettime(CLOCK_MONOTONIC,&t0);
    for(int r=0;r<100;r++){{ int a=0; for(int i=0;i<N;i++){{ const uint8_t *p=im+i*784; __asm__ volatile("":"+r"(p)::"memory"); a+=classify_auto_cascade_avx2(p,NULL); }} sink+=a; }}
    clock_gettime(CLOCK_MONOTONIC,&t1);
    double ns=((t1.tv_sec-t0.tv_sec)*1e9+(t1.tv_nsec-t0.tv_nsec))/(100.0*N);
    printf("Auto-AVX2 Cascade ({args.dataset}) verified on 10k TEST: %.2f%% (%d/10000) | S1=%.1f%% (%.2f%%) S2=%.1f%% (%.2f%%) | %.1f ns/img (%.0f img/s) [sink=%d]\\n",
           100.0*ok/N, ok, 100.0*s1/N, s1?100.0*s1ok/s1:0.0, 100.0*s2/N, s2?100.0*s2ok/s2:0.0, ns, 1e9/ns, sink);
    return 0;
}}
""", encoding="utf-8")
        exe = REPO_ROOT / "data" / f"verify_auto{suffix}.exe"
        subprocess.check_call(["gcc", "-O3", "-march=native", f"-I{REPO_ROOT/'model'}", str(driver), "-o", str(exe)])
        subprocess.check_call([str(exe)], cwd=str(REPO_ROOT))
        for tmp in [driver, exe, REPO_ROOT / "data" / f"test{suffix}_imgs.bin", REPO_ROOT / "data" / f"test{suffix}_lbls.bin"]:
            tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
