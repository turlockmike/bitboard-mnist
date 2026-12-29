"""Dissection and ablation analysis of Miles Cranmer's 154-byte MNIST classifier.

Reproduces:
  1. Exact 95.11% accuracy on the 10k MNIST test set (with int64) vs 8.40% with int32.
  2. Feature extractor ablations proving X * d(d(X)) acts as oriented stroke energy.
  3. Analytical verification of Feature 0: Corr(feat_0, -mean((dX/dx + dX/dy)^2)) = 0.9998.
  4. Power-of-2 overflow zero masks ('@', ' ', '0', 'p', 'P') and collinearity analysis.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from train_export import load_mnist

BYTES_154 = b"+0GZe1hI-YUmra./_J&UyWxx=xq3f+2_e|#p&fw&0 &SsG-R.b%]Ho@9P"


def extract_154_features(imgs: np.ndarray) -> np.ndarray:
    d = np.gradient
    return np.array([
        np.fft.irfftn(im.astype(np.float64) * np.array(d(d(im.astype(np.float64))))).T[:, :3].flat[:57]
        for im in imgs
    ])


def main():
    x_train, y_train, x_test, y_test = load_mnist()
    bytes_arr = np.array([*BYTES_154], dtype=np.int64)
    W64 = bytes_arr ** np.c_[11:21].astype(np.int64)
    W32 = np.array([*BYTES_154], dtype=np.int32) ** np.c_[11:21].astype(np.int32)

    F_te = extract_154_features(x_test)
    preds64 = np.argmin(F_te @ W64.T.astype(np.float64), axis=1)
    preds32 = np.argmin(F_te[:500] @ W32.T.astype(np.float64), axis=1)
    print(f"154-byte classifier (int64, 10k test): {(preds64 == y_test).mean() * 100:.2f}%")
    print(f"154-byte classifier (int32, 500 test): {(preds32 == y_test[:500]).mean() * 100:.2f}%")

    # Power-of-2 exact zero masks
    zero_mask = (W64 == 0)
    print(f"\nExact zeros in W64: {zero_mask.sum()} / {W64.size}")
    for j in range(57):
        if zero_mask[:, j].any():
            zd = list(np.where(zero_mask[:, j])[0])
            print(f"  feat {j:2d}: {chr(bytes_arr[j])!r} (ASCII {bytes_arr[j]:3d}) -> zero for digits {zd}")

    # Analytical Feature 0 check
    approx_f0 = []
    for im in x_test[:500].astype(np.float64):
        gy, gx = np.gradient(im)
        approx_f0.append(-np.sum((gx + gy) ** 2) / (3 * 2 * 28 * 54))
    corr_f0 = np.corrcoef(F_te[:500, 0], approx_f0)[0, 1]
    print(f"\nCorr(feat_0, -mean((dX/dx + dX/dy)^2)): {corr_f0:.6f}")

    # Collinearity / effective rank of 57 features
    F_std = (F_te - F_te.mean(0)) / (F_te.std(0) + 1e-12)
    _, S, _ = np.linalg.svd(F_std / np.sqrt(len(F_std)), full_matrices=False)
    print(f"Zero singular values (<1e-6) among 57 features: {(S < 1e-6).sum()} / 57")
    print(f"Corr(feat 0, feat 1): {np.corrcoef(F_te[:, 0], F_te[:, 1])[0, 1]:+.6f}")
    print(f"Corr(feat 1, feat 2): {np.corrcoef(F_te[:, 1], F_te[:, 2])[0, 1]:+.6f}")

    # Ablation table (10k train -> 10k test)
    print("\nFeature extractor ablations (10k train -> 10k test, linear classifier):")
    d = np.gradient
    ablations = [
        ("Raw pixels X.flat (784d)", lambda X: X.flat[:]),
        ("irfftn(X) [linear, 57d]", lambda X: np.fft.irfftn(X).T[:, :3].flat[:57]),
        ("irfftn(X**2) [pixelwise, 57d]", lambda X: np.fft.irfftn(X ** 2).T[:, :3].flat[:57]),
        ("irfftn(d(d(X))) [linear, 57d]", lambda X: np.fft.irfftn(np.array(d(d(X)))).T[:, :3].flat[:57]),
        ("irfftn(X * d(X)) [57d]", lambda X: np.fft.irfftn(X * np.array(d(X))).T[:, :3].flat[:57]),
        ("irfftn(d(X)**2) [57d]", lambda X: np.fft.irfftn(np.array(d(X)) ** 2).T[:, :3].flat[:57]),
        ("irfftn(X * d(d(X))) [154B, 57d]", lambda X: np.fft.irfftn(X * np.array(d(d(X)))).T[:, :3].flat[:57]),
    ]
    x_tr = x_train[:10000].astype(np.float64)
    x_te = x_test.astype(np.float64)
    for name, fn in ablations:
        A_tr = np.array([fn(im) for im in x_tr])
        A_te = np.array([fn(im) for im in x_te])
        mu, sd = A_tr.mean(0), A_tr.std(0) + 1e-12
        clf = LogisticRegression(max_iter=500, C=10.0).fit((A_tr - mu) / sd, y_train[:10000])
        print(f"  {name:36s}: {clf.score((A_te - mu) / sd, y_test) * 100:5.2f}%")


if __name__ == "__main__":
    main()
