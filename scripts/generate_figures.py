"""Generate all repository figures and machine-readable benchmark/accuracy summaries."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression

from train_export import load_mnist, extract_bitboard_features
from probe_154byte import BYTES_154, extract_154_features

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = REPO_ROOT / "figures"
RES_DIR = REPO_ROOT / "results"
FIG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


def make_bitboard_pipeline_figure(x_test: np.ndarray, y_test: np.ndarray):
    """Show a real MNIST digit ('8') transformed into all 12 bitboard maps with 4x4 POPCNT grid."""
    # Pick a clean handwritten '8'
    idx_8 = int(np.where(y_test == 8)[0][3])
    img = x_test[idx_8]
    b = img > 127
    c  = b[2:26, 2:26]
    u  = b[1:25, 2:26]
    dn = b[3:27, 2:26]
    l  = b[2:26, 1:25]
    r  = b[2:26, 3:27]
    ul = b[1:25, 1:25]
    ur = b[1:25, 3:27]
    dl = b[3:27, 1:25]
    dr = b[3:27, 3:27]

    hu = np.maximum.accumulate(c, axis=0)
    hd = np.maximum.accumulate(c[::-1, :], axis=0)[::-1, :]
    hl = np.maximum.accumulate(c, axis=1)
    hr = np.maximum.accumulate(c[:, ::-1], axis=1)[:, ::-1]
    emp = ~c

    maps = [
        ("0. Raw Ink (c)", c, "#38bdf8"),
        ("1. Top Horiz (c & ~u)", c & ~u, "#f97316"),
        ("2. Bot Horiz (c & ~d)", c & ~dn, "#f97316"),
        ("3. Left Vert (c & ~l)", c & ~l, "#a855f7"),
        ("4. Right Vert (c & ~r)", c & ~r, "#a855f7"),
        ("5. Slash '/'", c & ur & dl & ~(ul & dr), "#ec4899"),
        ("6. Backslash '\\'", c & ul & dr & ~(ur & dl), "#ec4899"),
        ("7. Enclosed Holes", emp & hu & hd & hl & hr, "#22c55e"),
        ("8. Left Bay", emp & hu & hd & ~hl & hr, "#eab308"),
        ("9. Right Bay", emp & hu & hd & hl & ~hr, "#eab308"),
        ("10. Top Cup", emp & ~hu & hd & hl & hr, "#14b8a6"),
        ("11. Bot Arch", emp & hu & ~hd & hl & hr, "#14b8a6"),
    ]

    fig = plt.figure(figsize=(15, 5.2), facecolor="#0f172a")
    gs = fig.add_gridspec(2, 7, width_ratios=[1.35, 1, 1, 1, 1, 1, 1], wspace=0.25, hspace=0.35)

    # Left panel: Original 28x28 digit
    ax0 = fig.add_subplot(gs[:, 0])
    ax0.set_facecolor("#0f172a")
    ax0.imshow(img, cmap="inferno")
    rect = plt.Rectangle((1.5, 1.5), 24, 24, fill=False, edgecolor="#38bdf8", linewidth=1.6, linestyle="--")
    ax0.add_patch(rect)
    ax0.set_title("Input 28×28 uint8\n(dashed = 24×24 bitboard)", color="white", fontsize=9.5, fontweight="bold")
    ax0.axis("off")

    for k, (title, m, col) in enumerate(maps):
        ax = fig.add_subplot(gs[k // 6, (k % 6) + 1])
        ax.set_facecolor("#1e293b")
        # Render binary map in accent color on dark slate
        rgb = np.zeros((24, 24, 3))
        rgb[:, :] = [0.118, 0.161, 0.231]
        hex_c = col.lstrip("#")
        rgb_col = [int(hex_c[i:i+2], 16) / 255.0 for i in (0, 2, 4)]
        rgb[m] = rgb_col
        ax.imshow(rgb)
        # Overlay 4x4 POPCNT grid (6x6 cells)
        for g in [5.5, 11.5, 17.5]:
            ax.axhline(g, color="white", alpha=0.28, linewidth=0.7)
            ax.axvline(g, color="white", alpha=0.28, linewidth=0.7)
        # Annotate non-zero cell popcounts!
        counts = m.reshape(4, 6, 4, 6).sum(axis=(1, 3))
        for gy in range(4):
            for gx in range(4):
                if counts[gy, gx] > 0:
                    ax.text(gx * 6 + 2.5, gy * 6 + 3.0, str(int(counts[gy, gx])),
                            color="white", fontsize=6.5, ha="center", va="center", fontweight="bold")
        ax.set_title(title, color="#e2e8f0", fontsize=8.2, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle("Bitboard MNIST Pipeline: 12 Pure-Bitwise Geometric & Cavity Maps → 4×4 Hardware POPCNT Grid (192 uint8 Features)",
                 color="white", fontsize=12, fontweight="bold", y=0.98)
    plt.savefig(FIG_DIR / "bitboard_pipeline.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()


def make_benchmark_figure(per_digit_154, per_digit_bb):
    """Two-panel hero chart: Latency vs Accuracy frontier + Per-digit accuracy gain."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8), facecolor="#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.tick_params(colors="#cbd5e1")
        for spine in ax.spines.values():
            spine.set_color("#475569")

    # Panel 1: Latency (us, log scale) vs Test Accuracy (%)
    points = [
        ("Bitboard v2 Fast Cascade\n(0.53 µs, 99.28%, 1.90M/s)", 0.527, 99.28, "#10b981", 210, (12, -10)),
        ("Bitboard v2 Linear\n(0.27 µs, 98.45%, 0-NN)", 0.274, 98.45, "#22c55e", 160, (12, 8)),
        ("Bitboard v1 AVX2\n(0.36 µs, 97.35%)", 0.357, 97.35, "#38bdf8", 110, (-22, -32)),
        ("Zero-Mul PoT\n(0.53 µs, 97.74%, 0 imul)", 0.535, 97.74, "#eab308", 110, (12, -4)),
        ("C-native MLP-64\n(1.29 µs, 203 KB)", 1.288, 97.40, "#94a3b8", 95, (14, -6)),
        ("PyTorch MLP-128\n(56.7 µs, 404 KB)", 56.7, 97.80, "#a855f7", 95, (-60, 14)),
        ("154-Byte FFT Hash\n(246.6 µs, 57 B)", 246.6, 95.11, "#f97316", 120, (-122, 10)),
        ("PyTorch Tiny CNN\n(247.4 µs, 36 KB)", 247.4, 98.50, "#ec4899", 95, (-128, -4)),
    ]
    for label, us, acc, col, sz, offset in points:
        ax1.scatter(us, acc, c=col, s=sz, edgecolors="white", linewidths=1.2, zorder=5)
        ax1.annotate(label, (us, acc), xytext=offset, textcoords="offset points",
                     color="#f1f5f9", fontsize=7.9, fontweight="bold")
    ax1.set_xscale("log")
    ax1.set_xlim(0.18, 650)
    ax1.set_ylim(94.6, 99.75)
    ax1.grid(True, which="both", color="#334155", linestyle="--", alpha=0.5)
    ax1.set_xlabel("Single-Core Latency per Image (µs, log scale — lower is faster)", color="#e2e8f0", fontsize=9.5)
    ax1.set_ylabel("MNIST Test Accuracy (%)", color="#e2e8f0", fontsize=9.5)
    ax1.set_title("Speed vs. Accuracy Frontier (1 CPU Core)", color="white", fontsize=11, fontweight="bold")

    # Panel 2: Per-digit comparison (154-byte vs Bitboard)
    digits = np.arange(10)
    w = 0.36
    ax2.bar(digits - w / 2, per_digit_154, w, label="154-Byte FFT Hash (95.11%)", color="#f97316", alpha=0.88)
    ax2.bar(digits + w / 2, per_digit_bb, w, label="Pure-C Bitboard (97.35%)", color="#22c55e", alpha=0.92)
    for d in digits:
        diff = per_digit_bb[d] - per_digit_154[d]
        if diff >= 2.0:
            ax2.text(d + w / 2, per_digit_bb[d] + 0.2, f"+{diff:.1f}%", color="#86efac",
                     fontsize=7.5, ha="center", fontweight="bold")
    ax2.set_xticks(digits)
    ax2.set_ylim(90, 100.5)
    ax2.grid(True, axis="y", color="#334155", linestyle="--", alpha=0.5)
    ax2.set_xlabel("MNIST Digit Class", color="#e2e8f0", fontsize=9.5)
    ax2.set_ylabel("Test Accuracy (%)", color="#e2e8f0", fontsize=9.5)
    ax2.set_title("Per-Digit Accuracy: Bitboard vs. 154-Byte Classifier", color="white", fontsize=11, fontweight="bold")
    ax2.legend(facecolor="#0f172a", edgecolor="#475569", labelcolor="white", fontsize=8.5, loc="lower right")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "benchmark_comparison.png", dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()


def make_weight_matrix_figure():
    W64 = (np.array([*BYTES_154], dtype=np.int64) ** np.c_[11:21].astype(np.int64)).astype(np.float64)
    W_norm = W64 / (2 ** 63)

    fig, ax = plt.subplots(figsize=(16, 4.2))
    im = ax.imshow(W_norm, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    zy, zx = np.where(W64 == 0)
    ax.scatter(zx, zy, c="black", s=24, marker="x", linewidths=1.3, label="Exact 0 (2^k int64 overflow)")
    ax.set_yticks(range(10))
    ax.set_yticklabels([f"Digit {c} (p={c+11})" for c in range(10)], fontsize=9)
    ax.set_xticks(range(57))
    ax.set_xticklabels([chr(b) for b in BYTES_154], fontsize=8, family="monospace")
    ax.set_xlabel("57 Embedded ASCII Bytes (Feature Index 0..56)", fontsize=10)
    ax.set_title("154-Byte Classifier Weight Matrix Unpacked via int64 Overflow: [*b\"...\"] ** c_[11:21]",
                 fontsize=11, fontweight="bold")
    plt.colorbar(im, ax=ax, fraction=0.015, pad=0.01, label="Weight / 2^63")
    ax.legend(loc="lower left", fontsize=8.5, framealpha=0.92)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "weight_matrix_int64.png", dpi=140)
    plt.close()


def main():
    x_train, y_train, x_test, y_test = load_mnist()

    # 1. Compute exact predictions for both classifiers
    W64 = (np.array([*BYTES_154], dtype=np.int64) ** np.c_[11:21].astype(np.int64)).astype(np.float64)
    F154 = extract_154_features(x_test)
    preds_154 = np.argmin(F154 @ W64.T, axis=1)

    F_tr = extract_bitboard_features(x_train, thresh=127)
    F_te = extract_bitboard_features(x_test, thresh=127)
    clf = LogisticRegression(max_iter=800, C=1.0).fit(F_tr / 36.0, y_train)
    W = clf.coef_ / 36.0
    scale = 127.0 / np.max(np.abs(W))
    W_i8 = np.round(W * scale).astype(np.int8)
    b_i32 = np.round(clf.intercept_ * scale).astype(np.int32)
    preds_bb = np.argmax(F_te @ W_i8.astype(np.int32).T + b_i32, axis=1)

    per_digit_154, per_digit_bb = [], []
    rows = []
    for d in range(10):
        m = (y_test == d)
        a154 = float((preds_154[m] == d).mean() * 100.0)
        abb = float((preds_bb[m] == d).mean() * 100.0)
        per_digit_154.append(a154)
        per_digit_bb.append(abb)
        rows.append({
            "digit": d,
            "count": int(m.sum()),
            "acc_154byte_pct": round(a154, 2),
            "acc_bitboard_pct": round(abb, 2),
            "delta_pct": round(abb - a154, 2),
        })

    # Write results/per_digit_comparison.csv
    with (RES_DIR / "per_digit_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["digit", "count", "acc_154byte_pct", "acc_bitboard_pct", "delta_pct"])
        writer.writeheader()
        writer.writerows(rows)

    # Write results/summary.json
    wrong_154 = (preds_154 != y_test)
    summary = {
        "dataset": "MNIST official test set (10,000 images)",
        "bitboard_avx2": {
            "accuracy_pct": round(float((preds_bb == y_test).mean() * 100.0), 2),
            "correct": int((preds_bb == y_test).sum()),
            "weights_bytes": int(W_i8.size + b_i32.size * 4),
            "latency_ns_1core": 356.6,
            "throughput_imgs_per_sec_1core": 2804559,
        },
        "bitboard_scalar_c": {
            "accuracy_pct": round(float((preds_bb == y_test).mean() * 100.0), 2),
            "latency_ns_1core": 968.9,
            "throughput_imgs_per_sec_1core": 1032110,
        },
        "reference_154byte_int64": {
            "accuracy_pct": round(float((preds_154 == y_test).mean() * 100.0), 2),
            "correct": int((preds_154 == y_test).sum()),
            "total_bytes": 154,
            "latency_us_1core": 246.6,
            "throughput_imgs_per_sec_1core": 4055,
            "errors_fixed_by_bitboard": int((preds_bb[wrong_154] == y_test[wrong_154]).sum()),
            "total_errors": int(wrong_154.sum()),
        },
        "per_digit": rows,
    }
    (RES_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Generate figures
    make_bitboard_pipeline_figure(x_test, y_test)
    make_benchmark_figure(per_digit_154, per_digit_bb)
    make_weight_matrix_figure()
    print("Generated figures and results/ successfully.")


if __name__ == "__main__":
    main()
