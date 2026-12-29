"""Disciplined hill-climb evaluation & error-clustering harness on a strictly held-out dev split.

Split:
  - train_fit: x_train[:50000]  (weights fit ONLY here)
  - dev:       x_train[50000:]  (10,000 images — we cluster & hill-climb ONLY here)
  - x_test:    UNTOUCHED until final confirmation!
"""
import numpy as np
from collections import Counter
from sklearn.linear_model import LogisticRegression
from train_export import load_mnist, extract_bitboard_features


def ascii_digit(img_u8, thresh=127):
    b = img_u8[2:26, 2:26] > thresh
    return "\n".join("".join("#" if px else "." for px in row) for row in b)


def eval_features(feat_fn, x_tr, y_tr, x_dev, y_dev, name="baseline", C=1.0, show_top_cluster=True):
    F_tr = feat_fn(x_tr)
    F_dev = feat_fn(x_dev)
    max_val = max(float(F_tr.max()), 1.0)
    clf = LogisticRegression(max_iter=800, C=C).fit(F_tr / max_val, y_tr)
    W = clf.coef_ / max_val
    scale = 127.0 / np.max(np.abs(W))
    W_i8 = np.round(W * scale).astype(np.int8)
    b_i32 = np.round(clf.intercept_ * scale).astype(np.int32)
    logits = F_dev.astype(np.int32) @ W_i8.astype(np.int32).T + b_i32
    preds = np.argmax(logits, axis=1)

    errs = np.where(preds != y_dev)[0]
    n_err = len(errs)
    acc = (1.0 - n_err / len(y_dev)) * 100.0
    print(f"[{name}] dim={F_tr.shape[1]} | dev errors = {n_err} / {len(y_dev)} ({acc:.2f}% acc)")

    # Cluster failures by (true -> pred)
    pairs = Counter((int(y_dev[i]), int(preds[i])) for i in errs)
    print("Top 12 error clusters (true -> pred):")
    for (t, p), cnt in pairs.most_common(12):
        print(f"  {t} -> {p}: {cnt:3d}")

    if show_top_cluster and pairs:
        (t0, p0), _ = pairs.most_common(1)[0]
        cluster_idxs = [i for i in errs if y_dev[i] == t0 and preds[i] == p0]
        pass_idxs = [i for i in range(len(y_dev)) if y_dev[i] == t0 and preds[i] == t0]
        print(f"\n--- Sample FAILURES from top cluster ({t0} -> {p0}, count={len(cluster_idxs)}) ---")
        for idx in cluster_idxs[:4]:
            # Show raw bounding box & hole count & pixel max
            im = x_dev[idx]
            b = im[2:26, 2:26] > 127
            ys, xs = np.nonzero(b)
            bbox = f"y=[{ys.min()}..{ys.max()}], x=[{xs.min()}..{xs.max()}]" if len(xs) else "EMPTY"
            ink_hi = (im > 127).sum()
            ink_lo = (im > 32).sum()
            print(f"dev[{idx}] true={t0} pred={p0} | {bbox} | ink>127={ink_hi}, ink>32={ink_lo}")
            print(ascii_digit(im))
            print()
        print(f"--- Sample PASSING neighbors (true={t0}, pred={t0}) ---")
        for idx in pass_idxs[:2]:
            im = x_dev[idx]
            b = im[2:26, 2:26] > 127
            ys, xs = np.nonzero(b)
            bbox = f"y=[{ys.min()}..{ys.max()}], x=[{xs.min()}..{xs.max()}]" if len(xs) else "EMPTY"
            print(f"dev[{idx}] PASS true={t0} | {bbox} | ink>127={(im>127).sum()}, ink>32={(im>32).sum()}")
            print(ascii_digit(im))
            print()

    return preds, errs


if __name__ == "__main__":
    x_train, y_train, _, _ = load_mnist()
    x_tr, y_tr = x_train[:50000], y_train[:50000]
    x_dev, y_dev = x_train[50000:], y_train[50000:]
    eval_features(lambda x: extract_bitboard_features(x, 127), x_tr, y_tr, x_dev, y_dev, name="Baseline 192d bitboard")
