"""Hill-Climb Passes 8-9:
  1. Train a fast compact Teacher CNN (~99.3% on dev) strictly on x_train[:50000].
  2. Build an 8x affine-augmented training set (400k images: rot +-14 deg, shift +-1.5px, scale +-8%, shear +-0.1).
  3. Distill Teacher CNN soft logits into:
       - Linear 192d (centered 12ch 4x4, 1.9 KB int8)
       - Bitboard 192d + int8 H=64 (12.6 KB int8, ~450ns AVX2!)
       - Bitboard 192d + int8 H=96 (18.9 KB int8, ~550ns AVX2!)
       - Bitboard 432d (centered 12ch 6x6) + int8 H=64 (27.6 KB int8, ~750ns AVX2!)
  4. Cluster remaining errors on dev = x_train[50000:] (NEVER touches x_test!).
"""
import time
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from hillclimb_pass import extract_maps, pool, x_tr, y_tr, x_dev, y_dev, x_dev_r10, x_dev_r15, y_dev_2k


class FastTeacherCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.Conv2d(24, 24, 3, padding=1), nn.BatchNorm2d(24), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(24, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
            nn.Conv2d(48, 48, 3, padding=1), nn.BatchNorm2d(48), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Dropout(0.2),
            nn.Linear(48 * 7 * 7, 96), nn.ReLU(),
            nn.Linear(96, 10),
        )

    def forward(self, x):
        return self.net(x)


def affine_warp_batch(imgs_u8, rng, rot_deg=14.0, shift_px=1.5, scale_j=0.08, shear_j=0.10):
    N = len(imgs_u8)
    X = torch.tensor(imgs_u8[:, None, :, :].astype(np.float32))
    rad = np.deg2rad(rng.uniform(-rot_deg, rot_deg, size=N)).astype(np.float32)
    sc = rng.uniform(1.0 - scale_j, 1.0 + scale_j, size=N).astype(np.float32)
    sh = rng.uniform(-shear_j, shear_j, size=N).astype(np.float32)
    dx = rng.uniform(-shift_px, shift_px, size=N).astype(np.float32) / 14.0
    dy = rng.uniform(-shift_px, shift_px, size=N).astype(np.float32) / 14.0
    ca, sa = np.cos(rad) / sc, np.sin(rad) / sc
    theta = np.zeros((N, 2, 3), dtype=np.float32)
    theta[:, 0, 0] = ca
    theta[:, 0, 1] = -sa + sh * ca
    theta[:, 1, 0] = sa
    theta[:, 1, 1] = ca + sh * sa
    theta[:, 0, 2] = dx
    theta[:, 1, 2] = dy
    grid = F.affine_grid(torch.tensor(theta), X.size(), align_corners=False)
    out = F.grid_sample(X, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return np.clip(out.squeeze(1).numpy(), 0, 255).astype(np.uint8)


def train_teacher(x_tr_u8, y_tr_in, x_dv_u8, y_dv_in, epochs=8):
    torch.manual_seed(0)
    rng = np.random.default_rng(7)
    model = FastTeacherCNN()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    t0 = time.perf_counter()
    for ep in range(epochs):
        model.train()
        x_ep = x_tr_u8 if ep == 0 else affine_warp_batch(x_tr_u8, rng, rot_deg=12.0, shift_px=1.2, scale_j=0.06, shear_j=0.08)
        X = torch.tensor(x_ep[:, None, :, :].astype(np.float32) / 255.0)
        Y = torch.tensor(y_tr_in, dtype=torch.long)
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 512):
            idx = perm[i : i + 512]
            loss = F.cross_entropy(model(X[idx]), Y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    model.eval()
    with torch.no_grad():
        Xdv = torch.tensor(x_dv_u8[:, None, :, :].astype(np.float32) / 255.0)
        preds = np.concatenate([model(Xdv[i : i + 1000]).argmax(1).numpy() for i in range(0, len(Xdv), 1000)])
    print(f"TeacherCNN trained in {time.perf_counter()-t0:.1f}s | dev_err={(preds!=y_dv_in).sum()} ({(preds==y_dv_in).mean()*100:.2f}%)", flush=True)
    return model


def get_teacher_logits(model, imgs_u8):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs_u8), 2000):
            xb = torch.tensor(imgs_u8[i : i + 2000, None, :, :].astype(np.float32) / 255.0)
            out.append(model(xb).numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def train_student_int8(F_tr, y_tr_in, teacher_logits, F_dev, F_r10, F_r15, hidden=64, epochs=30, lr=4e-3, wd=1e-4, alpha_kd=0.7, T=3.0):
    torch.manual_seed(0)
    mx = max(float(F_tr.max()), 1.0)
    Xtr = torch.tensor(F_tr / mx, dtype=torch.float32)
    Ytr = torch.tensor(y_tr_in, dtype=torch.long)
    Tlg = torch.tensor(teacher_logits, dtype=torch.float32) if teacher_logits is not None else None

    if hidden == 0:
        net = nn.Linear(F_tr.shape[1], 10)
    else:
        net = nn.Sequential(nn.Linear(F_tr.shape[1], hidden), nn.ReLU(), nn.Linear(hidden, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for _ in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 2048):
            idx = perm[i : i + 2048]
            out = net(Xtr[idx])
            loss_ce = F.cross_entropy(out, Ytr[idx])
            if Tlg is not None:
                loss_kd = F.kl_div(F.log_softmax(out / T, dim=1), F.softmax(Tlg[idx] / T, dim=1), reduction="batchmean") * (T * T)
                loss = (1.0 - alpha_kd) * loss_ce + alpha_kd * loss_kd
            else:
                loss = loss_ce
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()

    with torch.no_grad():
        if hidden == 0:
            W = net.weight.numpy() / mx
            b = net.bias.numpy()
            sc = 127.0 / np.max(np.abs(W))
            W_i8 = np.round(W * sc).astype(np.int8)
            b_i32 = np.round(b * sc).astype(np.int32)
            infer = lambda Fi: np.argmax(Fi.astype(np.int32) @ W_i8.astype(np.int32).T + b_i32, axis=1)
            nbytes = W_i8.size
        else:
            W1 = net[0].weight.numpy() / mx
            b1 = net[0].bias.numpy()
            W2 = net[2].weight.numpy()
            b2 = net[2].bias.numpy()
            s1 = 127.0 / np.max(np.abs(W1))
            W1_i8 = np.round(W1 * s1).astype(np.int8)
            b1_i32 = np.round(b1 * s1).astype(np.int32)
            h_tr = np.maximum(0, F_tr[:8000].astype(np.int32) @ W1_i8.astype(np.int32).T + b1_i32)
            shift_bits = max(0, int(np.ceil(np.log2(max(int(h_tr.max()), 1) / 255.0))))
            s2 = 127.0 / np.max(np.abs(W2))
            W2_i8 = np.round(W2 * s2).astype(np.int8)
            b2_i32 = np.round(b2 * s1 * s2 / (2 ** shift_bits)).astype(np.int32)
            def infer(Fi):
                h = np.maximum(0, Fi.astype(np.int32) @ W1_i8.astype(np.int32).T + b1_i32)
                return np.argmax(np.clip(h >> shift_bits, 0, 255).astype(np.int32) @ W2_i8.astype(np.int32).T + b2_i32, axis=1)
            nbytes = W1_i8.size + W2_i8.size
        return infer(F_dev), infer(F_r10), infer(F_r15), nbytes


if __name__ == "__main__":
    teacher = train_teacher(x_tr, y_tr, x_dev, y_dev, epochs=8)

    # Build 6x augmented set (300k images: 1x clean + 5x affine-warped)
    rng = np.random.default_rng(2026)
    imgs_list = [x_tr]
    for _ in range(5):
        imgs_list.append(affine_warp_batch(x_tr, rng, rot_deg=14.0, shift_px=1.5, scale_j=0.08, shear_j=0.10))
    x_aug = np.concatenate(imgs_list, axis=0)
    y_aug = np.tile(y_tr, 6)
    print(f"Scoring 300k augmented images with TeacherCNN...", flush=True)
    t0 = time.perf_counter()
    t_logits = get_teacher_logits(teacher, x_aug)
    print(f"Teacher logits ready in {time.perf_counter()-t0:.1f}s", flush=True)

    for label, g, add2 in [
        ("12ch 4x4 centered (192d)", 4, False),
        ("12ch 6x6 centered (432d)", 6, False),
        ("20ch 6x6 centered (720d)", 6, True),
    ]:
        t0 = time.perf_counter()
        F_aug = pool(extract_maps(x_aug, do_center=True, add_2x2=add2), g)
        F_dv  = pool(extract_maps(x_dev, do_center=True, add_2x2=add2), g)
        F_10  = pool(extract_maps(x_dev_r10, do_center=True, add_2x2=add2), g)
        F_15  = pool(extract_maps(x_dev_r15, do_center=True, add_2x2=add2), g)
        print(f"\n=== {label} (300k extracted in {time.perf_counter()-t0:.1f}s) ===", flush=True)
        for H in ([0, 64, 96] if g == 4 else [0, 64, 96]):
            pd, p10, p15, nb = train_student_int8(F_aug, y_aug, t_logits, F_dv, F_10, F_15, hidden=H, epochs=35)
            errs = int((pd != y_dev).sum())
            print(f"  H={H:2d} (distilled+6x aug, {nb/1024:5.1f}KB int8): dev_err={errs:3d} ({100-errs/100:5.2f}%) | rot10={(p10==y_dev_2k).mean()*100:5.2f}% rot15={(p15==y_dev_2k).mean()*100:5.2f}%", flush=True)
            if H == 96 and g == 6 and not add2:
                pairs = Counter((int(y_dev[i]), int(pd[i])) for i in np.where(pd != y_dev)[0])
                print("    Top 8 remaining clusters:", ", ".join(f"{t}->{p}:{c}" for (t, p), c in pairs.most_common(8)), flush=True)
