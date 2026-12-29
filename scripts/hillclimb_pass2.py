"""Hill-Climb Part 2:
  - Pass 6: Training-time shift (+-1px) + small rotation (+-12 deg) augmentation (ZERO inference cost!)
  - Pass 7: Tiny int8 ReLU conjunction layer (192->48->10 and 432->64->10) on bitboard features
  - Pass 8: Knowledge distillation from a smarter Teacher CNN!
All evaluated strictly on dev = x_train[50000:] + rotated dev (r10, r15). NEVER touches x_test!
"""
import time
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import rotate, shift
from train_export import load_mnist
from hillclimb_pass import extract_maps, pool, x_tr, y_tr, x_dev, y_dev, x_dev_r10, x_dev_r15, y_dev_2k


def make_augmented_train(imgs, labels, seed=123):
    """Build 3x augmented training set: original + 2x small rotation (+-12 deg) & shift (+-1px)."""
    rng = np.random.default_rng(seed)
    N = len(imgs)
    aug1 = np.empty_like(imgs)
    aug2 = np.empty_like(imgs)
    ang1 = rng.uniform(-12.0, 12.0, size=N)
    ang2 = rng.uniform(-12.0, 12.0, size=N)
    dy1, dx1 = rng.integers(-1, 2, size=N), rng.integers(-1, 2, size=N)
    dy2, dx2 = rng.integers(-1, 2, size=N), rng.integers(-1, 2, size=N)
    # Fast vectorized affine via PyTorch grid_sample (100x faster than scipy loop on 50k images!)
    X = torch.tensor(imgs[:, None, :, :].astype(np.float32), dtype=torch.float32)

    def warp(X_t, angles_deg, dy, dx):
        rad = np.deg2rad(angles_deg).astype(np.float32)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        theta = np.zeros((N, 2, 3), dtype=np.float32)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = -sin_a
        theta[:, 1, 0] = sin_a
        theta[:, 1, 1] = cos_a
        theta[:, 0, 2] = dx.astype(np.float32) / 14.0
        theta[:, 1, 2] = dy.astype(np.float32) / 14.0
        grid = F.affine_grid(torch.tensor(theta), X_t.size(), align_corners=False)
        out = F.grid_sample(X_t, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        return np.clip(out.squeeze(1).numpy(), 0, 255).astype(np.uint8)

    aug1 = warp(X, ang1, dy1, dx1)
    aug2 = warp(X, ang2, dy2, dx2)
    return np.concatenate([imgs, aug1, aug2], axis=0), np.concatenate([labels, labels, labels], axis=0)


def train_tiny_int8_mlp(F_tr, y_tr_in, F_dev, F_r10, F_r15, hidden=48, epochs=30, lr=4e-3, wd=1e-4, teacher_logits=None):
    """Train a tiny int8-quantizable 1-hidden-layer conjunction combiner (D -> H -> 10) on bitboard features."""
    torch.manual_seed(0)
    mx = max(float(F_tr.max()), 1.0)
    Xtr = torch.tensor(F_tr / mx, dtype=torch.float32)
    Ytr = torch.tensor(y_tr_in, dtype=torch.long)
    Xdv = torch.tensor(F_dev / mx, dtype=torch.float32)
    Xr10 = torch.tensor(F_r10 / mx, dtype=torch.float32)
    Xr15 = torch.tensor(F_r15 / mx, dtype=torch.float32)

    net = nn.Sequential(nn.Linear(F_tr.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    T = 3.0
    for ep in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 1024):
            idx = perm[i : i + 1024]
            out = net(Xtr[idx])
            loss = F.cross_entropy(out, Ytr[idx])
            if teacher_logits is not None:
                tl = teacher_logits[idx]
                kd = F.kl_div(F.log_softmax(out / T, dim=1), F.softmax(tl / T, dim=1), reduction="batchmean") * (T * T)
                loss = 0.5 * loss + 0.5 * kd
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    # Exact int8 quantization of BOTH layers (uint8 features * int8 W1 -> ReLU -> uint8 hidden -> int8 W2 -> int32 logits)
    with torch.no_grad():
        W1 = net[0].weight.numpy() / mx  # (H, D)
        b1 = net[0].bias.numpy()         # (H,)
        W2 = net[2].weight.numpy()       # (10, H)
        b2 = net[2].bias.numpy()         # (10,)

        # Quantize layer 1 to int8
        s1 = 127.0 / np.max(np.abs(W1))
        W1_i8 = np.round(W1 * s1).astype(np.int8)
        b1_i32 = np.round(b1 * s1).astype(np.int32)

        # Find max ReLU hidden activation on train to choose a clean power-of-2 right shift -> uint8 [0..255]!
        h_tr = np.maximum(0, F_tr[:5000].astype(np.int32) @ W1_i8.astype(np.int32).T + b1_i32)
        max_h = max(int(h_tr.max()), 1)
        shift_bits = max(0, int(np.ceil(np.log2(max_h / 255.0))))
        # Scale factor from int32 hidden -> float hidden was 1/s1; after >> shift_bits, each uint8 unit = (2^shift_bits / s1)
        s2 = 127.0 / np.max(np.abs(W2))
        W2_i8 = np.round(W2 * s2).astype(np.int8)
        # In float: logit = W2 @ (h_int32 / s1) + b2 = (W2_i8/s2) @ (h_u8 * 2^shift / s1) + b2
        # Multiply by (s1 * s2 / 2^shift): logit_int = W2_i8 @ h_u8 + round(b2 * s1 * s2 / 2^shift)
        b2_i32 = np.round(b2 * s1 * s2 / (2 ** shift_bits)).astype(np.int32)

        def infer_i8(F_in):
            h = np.maximum(0, F_in.astype(np.int32) @ W1_i8.astype(np.int32).T + b1_i32)
            h_u8 = np.clip(h >> shift_bits, 0, 255).astype(np.int32)
            return np.argmax(h_u8 @ W2_i8.astype(np.int32).T + b2_i32, axis=1)

        p_dev = infer_i8(F_dev)
        p_r10 = infer_i8(F_r10)
        p_r15 = infer_i8(F_r15)
        p_fp  = net(Xdv).argmax(1).numpy()
    return p_dev, p_r10, p_r15, (p_fp != y_dev).sum(), W1_i8.size + W2_i8.size


if __name__ == "__main__":
    print("Generating 3x shift+rotation augmented training set (150k images)...", flush=True)
    t0 = time.perf_counter()
    x_aug, y_aug = make_augmented_train(x_tr, y_tr)
    print(f"Augmented set ready in {time.perf_counter()-t0:.1f}s: {x_aug.shape}", flush=True)

    # Test 1: FAST 192d (centered 12ch 4x4) with tiny int8 conjunction layers (H=32, H=64) + aug!
    # Wait: 192d is SUPER fast (~250 ns extraction!) — let's see what accuracy + speed it hits!
    for label, g, add2, dual in [
        ("12ch 4x4 centered (192d)", 4, False, False),
        ("12ch 6x6 centered (432d)", 6, False, False),
    ]:
        t0 = time.perf_counter()
        F_tr_raw = pool(extract_maps(x_tr, do_center=True, add_2x2=add2, dual_thresh=dual), g)
        F_tr_aug = pool(extract_maps(x_aug, do_center=True, add_2x2=add2, dual_thresh=dual), g)
        F_dv = pool(extract_maps(x_dev, do_center=True, add_2x2=add2, dual_thresh=dual), g)
        F_10 = pool(extract_maps(x_dev_r10, do_center=True, add_2x2=add2, dual_thresh=dual), g)
        F_15 = pool(extract_maps(x_dev_r15, do_center=True, add_2x2=add2, dual_thresh=dual), g)
        print(f"\n=== {label} (extracted in {time.perf_counter()-t0:.1f}s) ===", flush=True)

        # Linear + aug
        from hillclimb_pass import fit_linear_int8
        pd, p10, p15 = fit_linear_int8(F_tr_aug, y_aug, F_dv, F_10, F_15, epochs=20)
        print(f"  Linear int8 (+3x rot/shift aug): dev_err={(pd!=y_dev).sum():3d} ({(pd==y_dev).mean()*100:.2f}%) | rot10={(p10==y_dev_2k).mean()*100:.2f}% rot15={(p15==y_dev_2k).mean()*100:.2f}%", flush=True)

        # Tiny int8 conjunction combiner (H=32 and H=64) without aug and with aug!
        for H in [32, 64]:
            pd, p10, p15, fp_err, nbytes = train_tiny_int8_mlp(F_tr_raw, y_tr, F_dv, F_10, F_15, hidden=H, epochs=25)
            print(f"  Bitboard + int8 H={H:2d} (no aug,  {nbytes/1024:4.1f}KB): dev_err={(pd!=y_dev).sum():3d} (fp={fp_err:3d}, {(pd==y_dev).mean()*100:.2f}%) | rot10={(p10==y_dev_2k).mean()*100:.2f}% rot15={(p15==y_dev_2k).mean()*100:.2f}%", flush=True)
            pd, p10, p15, fp_err, nbytes = train_tiny_int8_mlp(F_tr_aug, y_aug, F_dv, F_10, F_15, hidden=H, epochs=25)
            print(f"  Bitboard + int8 H={H:2d} (+3x aug, {nbytes/1024:4.1f}KB): dev_err={(pd!=y_dev).sum():3d} (fp={fp_err:3d}, {(pd==y_dev).mean()*100:.2f}%) | rot10={(p10==y_dev_2k).mean()*100:.2f}% rot15={(p15==y_dev_2k).mean()*100:.2f}%", flush=True)
