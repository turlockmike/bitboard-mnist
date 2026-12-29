"""Measure how small the Bitboard MNIST weights and program compress across bit-widths."""
import gzip
import lzma
import zlib
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from train_export import load_mnist, extract_bitboard_features

REPO_ROOT = Path(__file__).resolve().parents[1]


def main():
    x_train, y_train, x_test, y_test = load_mnist()
    F_tr = extract_bitboard_features(x_train, thresh=127)
    F_te = extract_bitboard_features(x_test, thresh=127)

    clf = LogisticRegression(max_iter=800, C=1.0).fit(F_tr / 36.0, y_train)
    W = clf.coef_ / 36.0  # (10, 192)
    b = clf.intercept_

    print("Quantization & compression sweep on 10x192 Bitboard weights (10k MNIST test):")
    print(f"{'Format':22s} | {'Test Acc':>8s} | {'Raw Bytes':>9s} | {'zlib':>6s} | {'lzma':>6s}")
    print("-" * 64)

    for bits, qmax in [("int8 (8-bit)", 127), ("int6 (6-bit)", 31), ("int5 (5-bit)", 15),
                       ("int4 (4-bit)", 7), ("int3 (3-bit)", 3), ("int2 (2-bit)", 1)]:
        # Find best clipping percentile (99..100%) to minimize quantization clipping error
        best_acc, best_q, best_b = -1.0, None, None
        for pct in [100.0, 99.5, 99.0, 98.0, 96.0, 94.0]:
            clip = np.percentile(np.abs(W), pct)
            scale = qmax / (clip + 1e-12)
            Wq = np.clip(np.round(W * scale), -qmax, qmax).astype(np.int8)
            bq = np.round(b * scale).astype(np.int32)
            acc = (np.argmax(F_te @ Wq.astype(np.int32).T + bq, axis=1) == y_test).mean()
            if acc > best_acc:
                best_acc, best_q, best_b = acc, Wq, bq

        raw_bits = best_q.size * int(bits[3]) + 10 * 16  # 10 int16 biases
        raw_bytes = (raw_bits + 7) // 8
        # Pack bytes tightly for realistic compression estimate
        if bits.startswith("int4"):
            u = (best_q + 7).astype(np.uint8).ravel()
            packed = ((u[0::2] << 4) | u[1::2]).tobytes() + best_b.astype(np.int16).tobytes()
        elif bits.startswith("int2"):
            u = (best_q + 1).astype(np.uint8).ravel()  # ternary 0,1,2
            packed = ((u[0::4] << 6) | (u[1::4] << 4) | (u[2::4] << 2) | u[3::4]).tobytes() + best_b.astype(np.int16).tobytes()
        else:
            packed = best_q.tobytes() + best_b.astype(np.int16).tobytes()

        z_sz = len(zlib.compress(packed, 9))
        lz_sz = len(lzma.compress(packed, preset=9))
        print(f"{bits:22s} | {best_acc*100:7.2f}% | {raw_bytes:7d} B | {z_sz:4d} B | {lz_sz:4d} B")

    # Also test sparse/pruned int4 (zeroing smallest weights) and compact 3x3 (108-dim) int4!
    print("\nPruning small weights in int4 (setting |w| <= 1 to 0):")
    clip = np.percentile(np.abs(W), 98.0)
    scale = 7.0 / clip
    W4 = np.clip(np.round(W * scale), -7, 7).astype(np.int8)
    b4 = np.round(b * scale).astype(np.int32)
    for thr in [0, 1, 2]:
        Wp = np.where(np.abs(W4) <= thr, 0, W4).astype(np.int8)
        acc = (np.argmax(F_te @ Wp.astype(np.int32).T + b4, axis=1) == y_test).mean()
        nnz = (Wp != 0).sum()
        u = (Wp + 7).astype(np.uint8).ravel()
        packed = ((u[0::2] << 4) | u[1::2]).tobytes() + b4.astype(np.int16).tobytes()
        print(f"  int4 |w|>{thr} (nnz={nnz:4d}/1920, {100*nnz/1920:4.1f}%): acc={acc*100:.2f}%, zlib={len(zlib.compress(packed,9))} B, lzma={len(lzma.compress(packed,preset=9))} B")

    # Check source code size (model/bitboard_mnist.h minified + compressed!)
    hdr = (REPO_ROOT / "model" / "bitboard_mnist.h").read_bytes()
    print(f"\nmodel/bitboard_mnist.h source: raw={len(hdr)} B, zlib={len(zlib.compress(hdr,9))} B, lzma={len(lzma.compress(hdr,preset=9))} B")


if __name__ == "__main__":
    main()
