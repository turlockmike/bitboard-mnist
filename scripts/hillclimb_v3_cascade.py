"""Dev-split experiments for Bitboard v3 Cascade (strictly 50k train -> 10k dev, NEVER touches x_test!):
  1. Train a stronger 2-model Teacher CNN ensemble (~99.55% on dev) on x_train[:50000].
  2. Test Stage 2 feature upgrade: 432 centered bitboard + 196 centered 14x14 grayscale (628d -> pad 640d).
  3. Test Stage 2 deeper int8 combiner: 628 -> 160 -> 64 -> 10 (all int8, ReLU clamped [0..127]).
  4. Test Stage 3: 5-shift (0, +-1px) TTA voting on the hardest ~4% digits!
  5. Measure Stage 1 margin-exit precision/coverage curve on dev!
"""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from train_export import load_mnist
from hillclimb_pass import extract_maps, pool, x_tr, y_tr, x_dev, y_dev, x_dev_r10, x_dev_r15, y_dev_2k
from hillclimb_pass3 import affine_warp_batch, get_teacher_logits


class StrongerTeacherA(nn.Module):
    """Deeper 3x3 VGG-style CNN with BatchNorm + Dropout."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64 * 7 * 7, 128), nn.BatchNorm1d(128), nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


class StrongerTeacherB(nn.Module):
    """5x5 + 3x3 multi-scale CNN for ensemble diversity."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 5, padding=2), nn.BatchNorm2d(32), nn.ReLU(),
            nn.Conv2d(32, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(48, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.25),
            nn.Linear(64 * 7 * 7, 128), nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def center_and_extract_628(imgs_u8: np.ndarray, shift_dy: int = 0, shift_dx: int = 0) -> np.ndarray:
    """Bit-exact mirror of our C v3 extractor:
      - Computes bbox from (img > 127) and shifts BOTH the bitboard and uint8 grayscale by (dy+shift_dy, dx+shift_dx).
      - Extracts 432 6x6 bitboard features (0..16) + 196 14x14 2x2-avg grayscale features (0..63 via >>2).
      - Returns (N, 628) uint8.
    """
    N = len(imgs_u8)
    centered_u8 = np.zeros_like(imgs_u8)
    b_raw = imgs_u8 > 127
    for i in range(N):
        ys, xs = np.nonzero(b_raw[i])
        if len(xs) == 0:
            continue
        dy = 13 - (int(ys.min()) + int(ys.max())) // 2 + shift_dy
        dx = 13 - (int(xs.min()) + int(xs.max())) // 2 + shift_dx
        y0 = max(0, -dy); y1 = min(28, 28 - dy)
        x0 = max(0, -dx); x1 = min(28, 28 - dx)
        if y1 > y0 and x1 > x0:
            centered_u8[i, y0 + dy : y1 + dy, x0 + dx : x1 + dx] = imgs_u8[i, y0:y1, x0:x1]

    # 1. 432 bitboard features (no extra centering needed — already centered!)
    F_bb = pool(extract_maps(centered_u8, do_center=False), 6).astype(np.uint8)  # (N, 432) in 0..16

    # 2. 196 14x14 grayscale features: 2x2 average >> 2 (0..63 so max maddubs = 2*63*127 = 16,002 < 32,767!)
    # Exact integer box sum: (p00 + p01 + p10 + p11) >> 4  -> values in 0..63!
    g = centered_u8.astype(np.uint16).reshape(N, 14, 2, 14, 2).sum(axis=(2, 4)) >> 4  # (N, 14, 14) in 0..63
    F_gray = g.reshape(N, 196).astype(np.uint8)
    return np.concatenate([F_bb, F_gray], axis=1)


def train_teacher_model(model, x_in, y_in, epochs=10, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(100 + seed)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        x_ep = x_in if ep == 0 else affine_warp_batch(x_in, rng, rot_deg=13.0, shift_px=1.5, scale_j=0.08, shear_j=0.10)
        X = torch.tensor(x_ep[:, None, :, :].astype(np.float32) / 255.0)
        Y = torch.tensor(y_in, dtype=torch.long)
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 512):
            idx = perm[i : i + 512]
            loss = F.cross_entropy(model(X[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    model.eval()
    print(f"  Trained {model.__class__.__name__} in {time.perf_counter()-t0:.1f}s", flush=True)
    return model


def train_stage2_int8(F_tr, y_tr_in, t_logits, F_dev, F_r10, F_r15, h1=160, h2=64, epochs=45):
    """Train 2-hidden-layer pure-int8 Stage-2 combiner: 628 -> h1 -> h2 -> 10 (all activations in [0..127])."""
    torch.manual_seed(0)
    # Normalize: bitboard cols 0..431 by 16.0, gray cols 432..627 by 64.0 (power-of-2 ratio 4:1!)
    # Even cleaner for C: feed raw uint8 with uniform /64.0 scaling (so W1 absorbs the 4x scale naturally!)
    scale_in = 64.0
    Xtr = torch.tensor(F_tr.astype(np.float32) / scale_in)
    Ytr = torch.tensor(y_tr_in, dtype=torch.long)
    Tlg = torch.tensor(t_logits, dtype=torch.float32)

    if h2 == 0:
        net = nn.Sequential(nn.Linear(628, h1), nn.ReLU(), nn.Linear(h1, 10))
    else:
        net = nn.Sequential(nn.Linear(628, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 10))

    opt = torch.optim.AdamW(net.parameters(), lr=3.5e-3, weight_decay=1.5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    T = 3.0
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 2048):
            idx = perm[i : i + 2048]
            out = net(Xtr[idx])
            loss_ce = F.cross_entropy(out, Ytr[idx])
            loss_kd = F.kl_div(F.log_softmax(out / T, dim=1), F.softmax(Tlg[idx] / T, dim=1), reduction="batchmean") * (T * T)
            loss = 0.25 * loss_ce + 0.75 * loss_kd
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    with torch.no_grad():
        # Quantize all layers to int8 with exact power-of-2 right-shifts into [0..127] (zero AVX2 saturation!)
        if h2 == 0:
            W1 = net[0].weight.numpy() / scale_in; b1 = net[0].bias.numpy()
            W2 = net[2].weight.numpy();            b2 = net[2].bias.numpy()
            s1 = 127.0 / np.max(np.abs(W1))
            W1_i8 = np.round(W1 * s1).astype(np.int8); b1_i32 = np.round(b1 * s1).astype(np.int32)
            h1_tr = np.maximum(0, F_tr[:10000].astype(np.int32) @ W1_i8.astype(np.int32).T + b1_i32)
            sh1 = max(0, int(np.ceil(np.log2(max(int(h1_tr.max()), 1) / 127.0))))
            s2 = 127.0 / np.max(np.abs(W2))
            W2_i8 = np.round(W2 * s2).astype(np.int8)
            b2_i32 = np.round(b2 * s1 * s2 / (2 ** sh1)).astype(np.int32)

            def logits_fn(Fi):
                h = np.maximum(0, Fi.astype(np.int32) @ W1_i8.astype(np.int32).T + b1_i32)
                hu = np.clip(h >> sh1, 0, 127).astype(np.int32)
                return hu @ W2_i8.astype(np.int32).T + b2_i32
            nbytes = W1_i8.size + W2_i8.size
        else:
            W1 = net[0].weight.numpy() / scale_in; b1 = net[0].bias.numpy()
            W2 = net[2].weight.numpy();            b2 = net[2].bias.numpy()
            W3 = net[4].weight.numpy();            b3 = net[4].bias.numpy()
            s1 = 127.0 / np.max(np.abs(W1))
            W1_i8 = np.round(W1 * s1).astype(np.int8); b1_i32 = np.round(b1 * s1).astype(np.int32)
            h1_tr = np.maximum(0, F_tr[:10000].astype(np.int32) @ W1_i8.astype(np.int32).T + b1_i32)
            sh1 = max(0, int(np.ceil(np.log2(max(int(h1_tr.max()), 1) / 127.0))))
            h1_u8 = np.clip(h1_tr >> sh1, 0, 127).astype(np.int32)
            s2 = 127.0 / np.max(np.abs(W2))
            W2_i8 = np.round(W2 * s2).astype(np.int8)
            b2_i32 = np.round(b2 * s1 * s2 / (2 ** sh1)).astype(np.int32)
            h2_tr = np.maximum(0, h1_u8 @ W2_i8.astype(np.int32).T + b2_i32)
            sh2 = max(0, int(np.ceil(np.log2(max(int(h2_tr.max()), 1) / 127.0))))
            s3 = 127.0 / np.max(np.abs(W3))
            W3_i8 = np.round(W3 * s3).astype(np.int8)
            # float scale of h2_u8 is (2**sh1 / s1) * (2**sh2 / s2) -> multiply b3 by s1*s2*s3 / 2**(sh1+sh2)
            b3_i32 = np.round(b3 * s1 * s2 * s3 / (2 ** (sh1 + sh2))).astype(np.int32)

            def logits_fn(Fi):
                h1 = np.maximum(0, Fi.astype(np.int32) @ W1_i8.astype(np.int32).T + b1_i32)
                h1u = np.clip(h1 >> sh1, 0, 127).astype(np.int32)
                h2 = np.maximum(0, h1u @ W2_i8.astype(np.int32).T + b2_i32)
                h2u = np.clip(h2 >> sh2, 0, 127).astype(np.int32)
                return h2u @ W3_i8.astype(np.int32).T + b3_i32
            nbytes = W1_i8.size + W2_i8.size + W3_i8.size

    return logits_fn, nbytes


if __name__ == "__main__":
    print("=== 1. Training 2-Model Teacher CNN Ensemble on 50k train ===", flush=True)
    tA = train_teacher_model(StrongerTeacherA(), x_tr, y_tr, epochs=10, seed=1)
    tB = train_teacher_model(StrongerTeacherB(), x_tr, y_tr, epochs=10, seed=2)

    lgA = get_teacher_logits(tA, x_dev)
    lgB = get_teacher_logits(tB, x_dev)
    lgEns = 0.5 * (lgA + lgB)
    print(f"  TeacherA dev_err={(lgA.argmax(1)!=y_dev).sum()} ({(lgA.argmax(1)==y_dev).mean()*100:.2f}%)", flush=True)
    print(f"  TeacherB dev_err={(lgB.argmax(1)!=y_dev).sum()} ({(lgB.argmax(1)==y_dev).mean()*100:.2f}%)", flush=True)
    print(f"  Ensemble dev_err={(lgEns.argmax(1)!=y_dev).sum()} ({(lgEns.argmax(1)==y_dev).mean()*100:.2f}%)", flush=True)

    # 6x affine-augmented training set (300k)
    rng = np.random.default_rng(2026)
    imgs_list = [x_tr]
    for _ in range(5):
        imgs_list.append(affine_warp_batch(x_tr, rng, rot_deg=14.0, shift_px=1.5, scale_j=0.08, shear_j=0.10))
    x_aug = np.concatenate(imgs_list, axis=0)
    y_aug = np.tile(y_tr, 6)

    print("Computing Ensemble Teacher logits on 300k augmented images...", flush=True)
    t_logits = 0.5 * (get_teacher_logits(tA, x_aug) + get_teacher_logits(tB, x_aug))

    print("Extracting 628d (432 bitboard + 196 14x14 grayscale) features...", flush=True)
    F_aug = center_and_extract_628(x_aug)
    F_dv  = center_and_extract_628(x_dev)
    F_10  = center_and_extract_628(x_dev_r10)
    F_15  = center_and_extract_628(x_dev_r15)

    # 5-shift dev features for Stage 3 TTA!
    F_dv_shifts = [F_dv] + [center_and_extract_628(x_dev, dy, dx) for dy, dx in [(-1, 0), (1, 0), (0, -1), (0, 1)]]

    # Stage 1 linear (432d bitboard only!) for margin-exit curve
    torch.manual_seed(0)
    X1 = torch.tensor(F_aug[:, :432].astype(np.float32) / 16.0)
    Y1 = torch.tensor(y_aug, dtype=torch.long)
    lin1 = nn.Linear(432, 10)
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
        W1_lin = np.round(W * sc).astype(np.int8); b1_lin = np.round(b * sc).astype(np.int32)
        L1_dev = F_dv[:, :432].astype(np.int32) @ W1_lin.astype(np.int32).T + b1_lin
        s1_sorted = np.sort(L1_dev, axis=1)
        m1_dev = s1_sorted[:, -1] - s1_sorted[:, -2]
        p1_dev = np.argmax(L1_dev, axis=1)
    print(f"\nStage 1 Linear (432d) dev_err={(p1_dev!=y_dev).sum()} ({(p1_dev==y_dev).mean()*100:.2f}%)", flush=True)

    # Test Stage 2 architectures (1-hidden vs 2-hidden int8!)
    for tag, h1, h2 in [
        ("628->128->10", 128, 0),
        ("628->160->64->10", 160, 64),
    ]:
        lfn, nb = train_stage2_int8(F_aug, y_aug, t_logits, F_dv, F_10, F_15, h1=h1, h2=h2, epochs=45)
        L2_dv = lfn(F_dv)
        p2_dv = np.argmax(L2_dv, axis=1)
        p2_10 = np.argmax(lfn(F_10), axis=1)
        p2_15 = np.argmax(lfn(F_15), axis=1)
        err2 = int((p2_dv != y_dev).sum())

        # Stage 3: 5-shift TTA sum of logits
        L_tta = sum(lfn(Fs) for Fs in F_dv_shifts)
        p_tta = np.argmax(L_tta, axis=1)
        err_tta = int((p_tta != y_dev).sum())

        print(f"\n[{tag}] ({nb/1024:.1f}KB int8):", flush=True)
        print(f"  Stage 2 alone:   dev_err={err2:3d} ({100-err2/100:.2f}%) | rot10={(p2_10==y_dev_2k).mean()*100:.2f}% rot15={(p2_15==y_dev_2k).mean()*100:.2f}%", flush=True)
        print(f"  +5-shift TTA:    dev_err={err_tta:3d} ({100-err_tta/100:.2f}%)", flush=True)

        # Evaluate Cascade (Stage 1 -> Stage 2 -> Stage 3) margin thresholds on dev!
        s2_sorted = np.sort(L2_dv, axis=1)
        m2_dev = s2_sorted[:, -1] - s2_sorted[:, -2]
        for q1 in [0.75, 0.80, 0.85, 0.90]:
            T1 = int(np.quantile(m1_dev, 1.0 - q1))  # exit q1 fraction at Stage 1!
            T2 = int(np.quantile(m2_dev, 0.05))      # send bottom 5% of Stage 2 to Stage 3 TTA!
            use_s1 = (m1_dev >= T1)
            use_s3 = (~use_s1) & (m2_dev < T2)
            casc_p = np.where(use_s1, p1_dev, np.where(use_s3, p_tta, p2_dv))
            c_err = int((casc_p != y_dev).sum())
            print(f"    Cascade (S1_exit={use_s1.mean()*100:4.1f}% T1={T1:5d}, S3_tta={use_s3.mean()*100:4.1f}% T2={T2:5d}) -> dev_err={c_err:3d} ({100-c_err/100:.2f}%)", flush=True)
