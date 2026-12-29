# Bitboard MNIST

**97.35% MNIST test accuracy at 2.8 million digits/sec on a single CPU core — with zero neural network, zero floating-point math, zero FFT, and 1.9 KB of `int8` weights.**

A ~100-line single-header C classifier ([`model/bitboard_mnist.h`](model/bitboard_mnist.h)) designed by reverse-engineering Miles Cranmer's viral 154-byte MNIST classifier and translating its geometric core into hardware bitboard instructions (`movemask`, `CLZ`, `CTZ`, `POPCNT`, and `maddubs`).

![Speed vs Accuracy and Per-Digit Comparison](figures/benchmark_comparison.png)

---

## Key Results

Evaluated on the full official **10,000-image MNIST test set** (single CPU core, zero test-time augmentation):

| Classifier | Architecture / Engine | Test Acc | Weight Size | Latency / Image | Throughput (1 core) |
|---|---|---:|---:|---:|---:|
| PyTorch Tiny CNN (9k params) | Neural Net (PyTorch CPU) | ~98.5% | ~36 KB | 247.4 µs | 4,042 /s |
| Miles Cranmer 154-Byte | 4D FFT + `int64` overflow hash (NumPy) | **95.11%** | **57 B** | 246.6 µs | 4,055 /s |
| PyTorch MLP (`784→128→10`) | Neural Net (PyTorch CPU) | ~97.8% | 404 KB | 56.7 µs | 17,625 /s |
| Pure-C MLP (`784→64→10`) | Native C Neural Net (`-O3 -march=native`) | ~97.4% | 203 KB | 1.30 µs (1,296 ns) | 771,317 /s |
| **Bitboard MNIST (Scalar C99)** | **24× `uint32` bitboards + `POPCNT` + `int8`** | **97.35%** | **1.9 KB** | **0.97 µs (969 ns)** | **1,032,110 /s** |
| **Bitboard MNIST (AVX2)** | **24× `uint32` bitboards + `POPCNT` + `maddubs`** | **97.35%** | **1.9 KB** | **0.36 µs (357 ns)** | **2,804,559 /s** |

- **+2.24% higher accuracy** than the 154-byte classifier (**97.35% vs. 95.11%**), fixing **337 of its 489 errors**.
- **~690× faster** than the 154-byte FFT classifier and **3.6× faster** than an equivalent native C neural network (`784→64→10`) compiled with the exact same compiler flags.
- **Bit-exact agreement** across Python (`scripts/train_export.py`), portable C99 scalar, and AVX2 C (`9,735 / 10,000`).

---

## How It Works

![Bitboard MNIST Pipeline](figures/bitboard_pipeline.png)

Instead of running matrix-heavy neural network layers or a 4D float64 FFT (`irfftn`), Bitboard MNIST represents the central `24×24` digit crop as **24 `uint32_t` bitboards** (1 bit per pixel, thresholded at `>= 128` via a single `_mm256_movemask_epi8` instruction per row):

1. **Oriented Stroke Maps (7 channels):** Computed across all 24 pixels of a row in single-cycle bitwise shifts and masks:
   - Raw ink (`c`), top/bottom horizontal edges (`c & ~up`, `c & ~dn`), left/right vertical edges (`c & ~left`, `c & ~right`), and `/` vs. `\` diagonals (`c & ur & dl & ~(ul & dr)`).
2. **Directional Cavities & Holes (5 channels):** Computed via exact U/D/L/R ray-casting over the bitboard:
   - Vertical scans (`has_up`, `has_dn`) take **1 bitwise `|=` per row**.
   - Horizontal scans (`has_lt`, `has_rt`) take **2 instructions per row** using hardware bit-scan (`__builtin_ctz` and `__builtin_clz`).
   - Intersecting these four scans yields **enclosed holes** (`0, 6, 8, 9`), **left-facing bays** (`3, 2-top, 5-bot`), **right-facing bays** (`5-top, 2-bot, 6-top`), **top cups** (`4`), and **bottom arches** (`7, 9`).
3. **4×4 Spatial Pooling via Hardware `POPCNT`:** Packs 6 rows × 6 bits = 36 bits into a `uint64_t` and counts bits in one `__builtin_popcountll` instruction → **192 small `uint8` counts (`0..36`)**.
4. **Integer Linear Vote:** A single `10 × 192` `uint8 × int8` dot product (`1,920` weights + `40`-byte `int32` bias = `1,960` bytes, living completely inside L1 cache). On AVX2, all 192 features fit in 6 YMM registers and score all 10 digits in 60 `_mm256_maddubs_epi16` instructions.

Adding the 5 bitwise cavity channels directly fixes the hardest digits from the 154-byte classifier:
- **Digit 8:** `91.68% → 96.71%` (**+5.03%**) — enclosed two-hole detection
- **Digit 5:** `94.28% → 97.53%` (**+3.25%**) — right-top + left-bottom bays
- **Digit 3:** `94.85% → 97.43%` (**+2.58%**) — double left-facing bays
- **Digit 0:** `96.63% → 98.98%` (**+2.35%**) and **Digit 1:** `97.71% → 99.21%` (**+1.50%**)

---

## Quick Start

### 1. Export MNIST Test Binaries (auto-downloads MNIST if needed)

```bash
pip install -r requirements.txt
python scripts/train_export.py --export-data-only
```

*(Omit `--export-data-only` to re-train `model/bitboard_weights.h` from scratch on the 60,000 MNIST training images.)*

### 2. Compile & Run the C Classifier

```bash
# AVX2 fast path (~357 ns/image, ~2.8M digits/sec on 1 core)
gcc -O3 -march=native -Imodel -o bitboard_mnist src/main.c
./bitboard_mnist

# Portable C99 scalar fallback (no SIMD, ~969 ns/image, ~1.0M digits/sec)
gcc -O3 -DBITBOARD_SCALAR -Imodel -o bitboard_mnist_scalar src/main.c
./bitboard_mnist_scalar

# Apples-to-apples C-vs-C benchmark against a native float32 MLP (784->64->10)
gcc -O3 -march=native -ffast-math -Imodel -o bench_vs_mlp src/bench_vs_mlp.c
./bench_vs_mlp
```

Or simply drop [`model/bitboard_mnist.h`](model/bitboard_mnist.h) and [`model/bitboard_weights.h`](model/bitboard_weights.h) into any C/C++ project and call `classify_mnist_bitboard(img_784_bytes)`.

---

## How Small Can It Compress?

Because the entire model is just `10 × 192` integer weights (`1,920` weights + `10` biases), it quantizes and compresses aggressively (`python scripts/measure_compression.py`):

| Weight Format | Official Test Acc | Raw Packed Size | `zlib -9` | `lzma -9` |
|---|---:|---:|---:|---:|
| **`int6` (6-bit)** | **97.41%** | 1,460 B | 1,212 B | 1,276 B |
| `int8` (8-bit, default in C) | 97.35% | 1,940 B | 1,653 B | 1,684 B |
| `int5` (5-bit) | 97.32% | 1,220 B | 1,008 B | 1,096 B |
| **`int4` (4-bit)** | **97.10%** | **980 B** | **801 B** | 912 B |
| **`int3` (3-bit)** | **96.71%** | **740 B** | **646 B** | 740 B |
| Pruned `int4` (`\|w\| > 1`, 64% sparse) | 96.48% | — | **661 B** | 792 B |
| `int2` (ternary `{-1, 0, +1}`) | 90.27% | 500 B | 302 B | 396 B |

- **Under 1 KB weights (`int4`):** **97.10%** accuracy in **801 bytes** compressed (**980 B** raw packed).
- **Sub-650 B weights (`int3`):** **96.71%** accuracy in **646 bytes** compressed — still **+1.60% above** the 154-byte classifier.
- The entire commented header [`model/bitboard_mnist.h`](model/bitboard_mnist.h) compresses to **~2.3 KB** (`zlib`), and a minified/golfed Python+`int3` build fits comfortably under ~1 KB total.

---

## Research Notes: Dissecting the 154-Byte MNIST Classifier

This project started by probing Miles Cranmer's viral 154-byte classifier (`python scripts/probe_154byte.py`):

```python
from numpy import*
d=gradient
p=argmin([*b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"]**c_[11:21]@fft.irfftn(X*d(d(X))).T[:,:3].flat[:57])
```

Five surprising findings from probing its weights and features directly guided our Bitboard design:

1. **It is a pure homogeneous quadratic form** $p(X) = \arg\min_c X^T M_c X$, making it 100% brightness/scale-invariant.
2. **Why `X * d(d(X))` beats 784 raw pixels by +9%:** Linear maps (`X`, `irfftn(X)`, `d(d(X))`) and pixelwise `X**2` all stall at **86–88%** with a linear head, whereas `X * d(d(X))` jumps to **96.93%** (10k train) / **97.33%** (60k train) because it computes four oriented stroke-energy channels (`X·d²X/dy²`, `X·d²X/dx²`, `X·d²X/dxdy`, and `X·(dX/dx - dX/dy)`). Removing horizontal strokes alone collapses accuracy to **33.0%**.
3. **Feature 0 is an exact closed-form stroke-energy bias:** Analytically proportional to $-\sum (\partial_x X + \partial_y X)^2$ (`r = 0.99981`). Zeroing Feature 0 alone drops accuracy by **−38.92%**.
4. **`int64` overflow acts as both a PRNG codebook and a power-of-2 sparsity mask:**
   - On Windows NumPy 1.26 (where default int is `int32`), the snippet collapses from **95.11%** to **8.40%**.
   - Even ASCII characters with high powers of 2 overflow to **exact zero** (`'@' = 64 = 2^6` at index 54 zeroes all 10 digits — a discovered feature kill-switch; `' ' = 32` zeroes digits `2–9`; `'0'`, `'p'`, `'P'` zero digits `5–9`).
   - 10+ of the 57 features have singular value `0` (e.g., features `0, 1, 2` have `|corr| > 0.9995`), letting the discrete optimizer sum **multiple ASCII hash draws** on the same underlying feature (implicit residual vector quantization). That explains why `W64` has only **0.269** weight-space cosine similarity with optimal float64 weights yet **0.851** test logit correlation!
5. **Where it fails:** **12 of its 20 most confident mistakes are serifed `1`s** (horizontal base/top bars trigger its horizontal-stroke detector).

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
├── README.md                 # Main write-up, benchmarks, and figures
├── EVALUATION.md             # Reproducible verification & timing protocol
├── LICENSE                   # MIT License
├── Makefile                  # Build targets (avx2, scalar, bench)
├── release.json              # Machine-readable release metadata & metrics
├── requirements.txt          # Python dependencies (numpy, scikit-learn, matplotlib)
├── model/
│   ├── bitboard_mnist.h      # Self-contained header-only C classifier (AVX2 + scalar)
│   └── bitboard_weights.h    # 1,920 int8 weights + 40-byte int32 bias
├── src/
│   ├── main.c                # Verifies 97.35% on 10k MNIST + measures single-core speed
│   └── bench_vs_mlp.c        # Apples-to-apples C-vs-C benchmark vs float32 MLP-64
├── scripts/
│   ├── train_export.py       # Trains weights on 60k MNIST & exports model/bitboard_weights.h
│   ├── probe_154byte.py      # Reproduces dissection & ablations of the 154-byte classifier
│   ├── measure_compression.py# Quantization & zlib/lzma compression sweep (int8 -> int2)
│   └── generate_figures.py   # Regenerates figures/ and results/
├── figures/                  # Pre-rendered plots embedded above
└── results/
    ├── summary.json          # Exact measured accuracies & latencies
    └── per_digit_comparison.csv
```

## License

MIT License — see [`LICENSE`](LICENSE).
