# Evaluation Protocol

This document defines the exact, reproducible evaluation and benchmarking protocol for **Bitboard MNIST**.

## 1. Dataset Split & Data Hygiene

- **Dataset:** Official MNIST handwritten digits (`60,000` training images, `10,000` test images, `28×28` `uint8` grayscale).
- **Training:** All linear `int8` weights (`model/bitboard_weights.h`) are fit **exclusively** on the 60,000-image training split via L2-regularized multinomial logistic regression (`scripts/train_export.py`), then quantized to symmetric `int8` weights (`1,920` bytes) and `int32` biases (`40` bytes).
- **Testing:** The official 10,000-image test set is evaluated once with zero test-time augmentation, zero post-processing, and zero test-set tuning.

## 2. Bit-Exact Python ↔ C Verification

Both the Python feature extractor (`scripts/train_export.py`) and the C implementation (`model/bitboard_mnist.h`) must produce identical integer predictions on all 10,000 test images:

```bash
# 1. Train weights and export data/mnist_test_*.bin
python scripts/train_export.py

# 2. Build and run AVX2 C verifier
gcc -O3 -march=native -Imodel -o bitboard_mnist src/main.c
./bitboard_mnist

# 3. Build and run portable C99 scalar verifier (no SIMD)
gcc -O3 -DBITBOARD_SCALAR -Imodel -o bitboard_mnist_scalar src/main.c
./bitboard_mnist_scalar
```

Expected output across **all three** (Python `int8`, C AVX2, C Scalar):
- **Test accuracy:** `97.35% (9735 / 10000)`

## 3. Single-Core Timing Protocol

- **Single-image sequential loop:** Images are classified one at a time (`classify_mnist_bitboard(img)`) inside a tight single-threaded loop over all 10,000 test images repeated `200` times (`2,000,000` total classifications) to amortize timer overhead and measure steady-state L1/L2 CPU throughput.
- **Anti-dead-code-elimination:** Predicted digit indices are summed into a `volatile int sink` and printed.
- **Apples-to-apples C-vs-C baseline (`src/bench_vs_mlp.c`):** Compares `classify_mnist_bitboard` directly against a C-native `784 → 64 (ReLU) → 10` `float32` MLP (`50,890` parameters, `~203 KB` weights, matching the ~97.4% accuracy tier) compiled in the same translation unit with identical flags (`-O3 -march=native -ffast-math`).

## 4. Dissection & Compression Verification

```bash
# Reproduce the 154-byte classifier dissection and ablations
python scripts/probe_154byte.py

# Reproduce quantization & compression sweep (int8 -> int2/ternary + zlib/lzma)
python scripts/measure_compression.py

# Regenerate all figures and results/summary.json
python scripts/generate_figures.py
```
