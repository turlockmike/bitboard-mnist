# Bitboard MNIST

**Pure-C bitboard handwritten digit classifiers hitting 98.45% at 3.65M digits/sec (zero neural network) and 99.28% at 1.65M digits/sec (Teacher-CNN distilled `int8`) on a single CPU core — with zero floating-point math and zero FFT.**

Built by reverse-engineering Miles Cranmer's viral 154-byte MNIST classifier, translating its geometric core into hardware bitboard instructions (`movemask`, `CLZ`, `CTZ`, `vpshufb` nibble-`POPCNT`, `maddubs`), and hill-climbing accuracy and speed on a strictly separated dev split before confirming on the untouched 10,000-image official MNIST test set.

![Speed vs Accuracy Frontier and Per-Digit Comparison](figures/benchmark_comparison.png)

---

## Key Results (Official 10,000-Image MNIST Test Set, 1 CPU Core)

All C timings are single-threaded, barrier-verified (`__asm__ volatile` per image) across 2,000,000 classifications with bit-exact agreement between Python and C:

| Classifier | Engine / Notes | Official Test Acc | `±10°` Rot | `±15°` Rot | Weight Size | Latency / Img | Throughput (1 core) |
|---|---|---:|---:|---:|---:|---:|---:|
| PyTorch Tiny CNN (9k params) | Neural Net (PyTorch CPU) | ~98.5% | — | — | ~36 KB | 247.4 µs | 4,042 /s |
| Miles Cranmer 154-Byte | 4D FFT + `int64` hash (NumPy) | 95.11% | — | — | **57 B** | 246.6 µs | 4,055 /s |
| PyTorch MLP (`784→128→10`) | Neural Net (PyTorch CPU) | ~97.8% | — | — | 404 KB | 56.7 µs | 17,625 /s |
| Pure-C MLP (`784→64→10`) | Native C `float32` NN (`-O3 -march=native`) | ~97.4% | — | — | 203 KB | 1.29 µs | 776,270 /s |
| **Bitboard Tiny C** (`bitboard_tiny.h`) | **640 B `.text` machine code**, 699 B C source | 97.35% | — | — | 1.9 KB | 1.85 µs | 539,295 /s |
| **Bitboard Zero-Mul** (`bitboard_nomul.h`) | **0 `imul` instructions** (PoT shift-add `{-4..+4}`) | 97.74% | — | — | 1.9 KB | 0.53 µs | 1,869,699 /s |
| **Bitboard v1 AVX2** (`bitboard_mnist.h`) | `4×4` bitboard, zero NN, zero float | 97.35% | 96.95% | 96.20% | 1.9 KB | 0.36 µs | 2,808,420 /s |
| **Bitboard v2 Linear** (`bitboard_v2_linear.h`) | **`6×6` centered nibble-POPCNT, zero NN, zero float** | **98.45%** | **97.50%** | **97.00%** | **4.4 KB** | **0.27 µs (274 ns)** | **3,650,100 /s** |
| **Bitboard v2 Distilled** (`bitboard_v2_distilled.h`) | **`6×6` centered + distilled `int8` `H=96`, zero float** | **99.28%** *(72 errs)* | **98.50%** | **98.55%** | **43 KB** | **0.61 µs (607 ns)** | **1,646,659 /s** |

- **`v2-linear` (zero NN):** **98.45%** at **274 ns/image (3.65M digits/sec)** — **~900× faster** than the 154-byte FFT classifier and **4.7× faster** than a native C float32 MLP.
- **`v2-distilled` (`int8`):** **99.28% (`9,928 / 10,000`)** at **607 ns/image (1.65M digits/sec)** — eliminating **72.8%** of v1's errors, maintaining **98.55%** under random `±15°` rotations, and still running **2.1× faster** than a C-native float32 MLP-64 and **~407× faster** than a PyTorch tiny CNN.

---

## How It Works

![Bitboard MNIST Pipeline](figures/bitboard_pipeline.png)

Instead of running convolutional kernels or a 4D `float64` FFT (`irfftn`), Bitboard MNIST packs the digit into **`uint32_t` bitboards** (1 bit per pixel via `_mm256_movemask_epi8` at `>= 128`):

1. **Exact Integer BBox Centering (~12 ns):** ORs all rows together, finds `(x_min, x_max)` in 2 instructions (`__builtin_ctz` / `__builtin_clz`), and shifts every bitboard row by `(dx, dy)` to eliminate translation jitter.
2. **12 Oriented-Stroke & Cavity Bitboards (8 rows/iter in AVX2):**
   - **7 stroke channels** (learned from `X * d(d(X))`): raw ink, top/bottom horizontal edges, left/right vertical edges, and `/` vs. `\` diagonals.
   - **5 directional cavity channels** via exact U/D/L/R ray-casting (`|=` vertically, `CTZ`/`CLZ` horizontally): enclosed holes (`0, 6, 8, 9`), left bays (`3, 2-top, 5-bot`), right bays (`5-top, 2-bot, 6-top`), top cups (`4`), and bottom arches (`7, 9`).
3. **6×6 Nibble-`POPCNT` Pooling (165 ns for all 432 features!):** Because a `6×6` grid on a `24×24` crop makes each cell **`4×4` pixels = 1 exact nibble wide**, a single `_mm256_shuffle_epi8` lookup counts all 6 columns across 8 rows (2 full bands = 12 cells) in 6 AVX2 instructions.
4. **Pure `int8` Scoring (Zero Floats, Zero Overflow):**
   - **`v2-linear`:** Accumulates 7×64-byte `maddubs` products directly in `int16` (`max 7 × 2 × 16 × 127 = 28,448 < 32,767`, zero overflow!) → **274 ns total**.
   - **`v2-distilled`:** Unrolls 4 hidden neurons at a time to reuse feature loads in YMM registers, shifts ReLU activations into `[0..127]` (`max 2 × 127 × 127 = 32,258 < 32,767`, zero saturation!) → **607 ns total at 99.28%**.

---

## Hill-Climb Log (Strict `50k train → 10k dev`, `x_test` Held Out)

Every change was motivated by clustering failures on `dev = x_train[50000:]` and logged in [`results/hillclimb.tsv`](results/hillclimb.tsv):

| Pass | Root Cause Attacked | Change | Dev Errors (`10k`) | Dev Acc | `±15°` Rot | Verdict |
|---|---|---|---:|---:|---:|---|
| 0 | Baseline (`4×4`, sklearn L2 `int8`) | — | 252 | 97.48% | — | baseline |
| 0b | Suboptimal L2 fit on quantized features | AdamW + Cosine `int8` | 216 | 97.84% | 96.20% | keep |
| 1 | Off-center digits shift across cells | Integer bit-shift bbox centering | 201 | 97.99% | 95.90% | keep |
| 2 | `4×4` grid blurs `4` crossbar vs. `9` loop | **`6×6` nibble grid (432d, 165ns AVX2)** | 177 | 98.23% | 96.45% | keep |
| 6 | Static training brittle to shift/rotation | 3× `±12°` rot + `±1px` shift aug (zero inf. cost) | 158 | 98.42% | 96.85% | keep (`v2-linear`) |
| 7 | Linear head cannot model AND conjunctions | `int8` ReLU combiner (`432→64→10`) + 3× aug | 128 | 98.72% | 97.60% | keep |
| 8 | Hard labels miss inter-class geometry | **Teacher CNN (`99.32%`) distillation + 6× affine aug** | 103 | 98.97% | 98.45% | keep |
| 9 | Capacity ceiling at `H=64` on 300k aug | Widen `int8` combiner to `H=96` | **99** | **99.01%** | **98.55%** | keep (`v2-distilled`) |
| **Confirm** | Refit on full 60k → untouched `x_test` | **`v2-linear` / `v2-distilled`** | **155 / 72** | **98.45% / 99.28%** | **97.00% / 98.55%** | **confirmed** |

---

## Program Size, Zero-Multiply, and Weight Compression

- **Tiny Program Code (no weights):** [`model/bitboard_tiny.h`](model/bitboard_tiny.h) is **699 bytes** minified C (`451 B` `zlib`) and compiles with `gcc -Os -march=native` to just **640 bytes (`0x280`) of raw x86-64 machine code** (`.text`) — smaller than a single 784-byte MNIST image — at bit-exact **97.35%**.
- **Zero-Multiply Variant:** [`model/bitboard_nomul.h`](model/bitboard_nomul.h) trains power-of-2 weights `{-4, -2, -1, 0, +1, +2, +4}` so every score is `bias + s1 + (s2 << 1) + (s4 << 2)` — verified **0 `imul` instructions** in the compiled binary at **97.74%** and **1.87M digits/sec** (or **1.93M/s** with `-DBITBOARD_EARLY_EXIT` skipping skinny `1`s via raw `if` logic at 99.67% precision).
- **Sub-1KB Weight Quantization (`python scripts/measure_compression.py` on v1 192d):**
  - **`int6`:** **97.41%** in **1,212 B** (`zlib`)
  - **`int4`:** **97.10%** in **801 B** (`zlib`) / 980 B raw packed
  - **`int3`:** **96.71%** in **646 B** (`zlib`) / 740 B raw packed
  - **Pruned `int4` (64% sparse):** **96.48%** in **661 B** (`zlib`)

---

## Quick Start

```bash
# 1. Install Python dependencies and export MNIST test binaries (auto-downloads MNIST)
pip install -r requirements.txt
python scripts/train_export.py --export-data-only

# 2. Build and benchmark Bitboard v2 Linear (98.45%, 274 ns, 3.65M/s, zero NN)
gcc -O3 -march=native -Imodel -o bitboard_v2_linear src/main_v2.c
./bitboard_v2_linear

# 3. Build and benchmark Bitboard v2 Distilled (99.28%, 607 ns, 1.65M/s, zero float)
gcc -O3 -march=native -Imodel -DBUILD_V2_DISTILLED -o bitboard_v2_distilled src/main_v2.c
./bitboard_v2_distilled

# 4. Other variants: Tiny 640B .text, Zero-Multiply (0 imul), and C-vs-MLP benchmark
make tiny && ./bitboard_tiny
make nomul && ./bitboard_nomul
make bench && ./bench_vs_mlp
```

---

## Research Notes: Dissecting the 154-Byte MNIST Classifier

This project began by probing Miles Cranmer's 154-byte classifier (`python scripts/probe_154byte.py`):

```python
from numpy import*
d=gradient
p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

Key empirical findings that directly shaped Bitboard MNIST:
1. **Homogeneous quadratic form** $p(X) = \arg\min_c X^T M_c X$ → 100% scale-invariant.
2. **`X * d(d(X))` acts as 4 oriented stroke-energy detectors** (`X·d²X/dy²`, `X·d²X/dx²`, `X·d²X/dxdy`, `X·(dX/dx - dX/dy)`), jumping linear accuracy from 86–88% (`X`, `X²`, `d²X`) to **97.33%**; removing horizontal strokes collapses accuracy to **33.0%**.
3. **Feature 0** is analytically $-\sum (\partial_x X + \partial_y X)^2$ (`r = 0.99981`); zeroing it alone costs **−38.92%**.
4. **`int64` overflow acts as both a PRNG codebook and a power-of-2 zero mask** (`'@' = 64 = 2^6` at index 54 zeroes all 10 digits; on Windows `int32` default it collapses from 95.11% → 8.40%). Collinear features (`0, 1, 2` have `|corr| > 0.9995`) let the optimizer sum multiple hash draws (implicit residual vector quantization).
5. **Failure mode:** **12 of its 20 most confident mistakes are serifed `1`s** (horizontal serifs fool its horizontal-stroke detector).

| 154-Byte `int64` Overflow Weights & `2^k` Zero Masks |
|---|
| ![154-Byte Weight Matrix](figures/weight_matrix_int64.png) |

| Exact Spatial Sensitivity Fields of the 154-Byte Classifier |
|---|
| ![Spatial Fields](figures/spatial_fields.png) |

| Synthesized "Platonic Ideal" Digits vs. Real MNIST Means |
|---|
| ![Ideal Digits](figures/ideal_digits.png) |

| Top 20 Most Confident Mistakes of the 154-Byte Classifier (12/20 are Serifed 1s) |
|---|
| ![Worst Mistakes](figures/worst_mistakes.png) |

---

## Repository Structure

```text
bitboard-mnist/
├── README.md                           # Main write-up, benchmarks, hill-climb log, figures
├── EVALUATION.md                       # Reproducible verification & timing protocol
├── LICENSE                             # MIT License
├── Makefile                            # Targets: v2-linear, v2-distilled, avx2, scalar, tiny, nomul, bench
├── release.json                        # Machine-readable release metadata & metrics
├── requirements.txt                    # Python dependencies
├── model/
│   ├── bitboard_extract_6x6.h          # 165 ns centered 6x6 AVX2 nibble-POPCNT bitboard extractor
│   ├── bitboard_v2_linear.h            # v2 Linear zero-NN classifier (98.45%, 274 ns, 3.65M/s)
│   ├── bitboard_v2_linear_weights.h    # 4.4 KB int8 weights
│   ├── bitboard_v2_distilled.h         # v2 Distilled int8 classifier (99.28%, 607 ns, 1.65M/s)
│   ├── bitboard_v2_distilled_weights.h # 43 KB int8 weights (448 -> 96 -> 10)
│   ├── bitboard_mnist.h                # v1 4x4 bitboard classifier (97.35%, 356 ns, 1.9 KB)
│   ├── bitboard_weights.h              # v1 1.9 KB int8 weights
│   ├── bitboard_tiny.h                 # 699 B C / 640 B x86-64 .text machine-code variant
│   ├── bitboard_nomul.h                # Zero-multiply shift-add + symbolic early-exit (97.74%, 0 imul)
│   └── bitboard_nomul_weights.h        # Power-of-2 {-4,-2,-1,0,+1,+2,+4} weights & shift-add scorer
├── src/
│   ├── main_v2.c                       # Barrier-verified benchmark & accuracy verifier for v2 models
│   ├── main.c                          # v1 verifier & benchmark
│   ├── main_variants.c                 # Tiny & zero-multiply verifier & benchmark
│   └── bench_vs_mlp.c                  # Apples-to-apples C-vs-C benchmark vs float32 MLP-64
├── scripts/
│   ├── train_v2.py                     # Trains TeacherCNN (60k) & exports v2 linear + distilled headers
│   ├── train_export.py                 # Trains v1 int8 weights & exports MNIST test binaries
│   ├── train_nomul.py                  # Trains zero-multiply power-of-2 weights via QAT STE
│   ├── hillclimb_eval.py               # Dev-split error clustering & ASCII failure inspector
│   ├── hillclimb_pass.py               # Passes 0-5 (centering, 6x6 grid, 2x2 corners, dual thresh)
│   ├── hillclimb_pass2.py              # Passes 6-7 (rot/shift aug + tiny int8 conjunction combiner)
│   ├── hillclimb_pass3.py              # Passes 8-9 (TeacherCNN distillation + 6x affine aug)
│   ├── probe_154byte.py                # Dissection & ablations of Miles Cranmer's 154-byte classifier
│   ├── measure_compression.py          # Quantization & zlib/lzma compression sweep
│   └── generate_figures.py             # Regenerates figures/ and results/
├── figures/                            # Pre-rendered plots embedded above
└── results/
    ├── hillclimb.tsv                   # Full pass-by-pass hill-climb log
    ├── summary.json                    # Exact measured accuracies & latencies
    └── per_digit_comparison.csv
```

## License

MIT License — see [`LICENSE`](LICENSE).
