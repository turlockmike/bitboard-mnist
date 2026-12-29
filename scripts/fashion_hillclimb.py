"""Fast Fashion-MNIST hill-climb diagnostic on 50k train -> 10k dev (never touches test!)."""
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from nn_compiler import load_fashion_mnist
from hillclimb_pass3 import affine_warp_batch


def bb_6x6_plane(imgs_u8, thresh):
    """6 fast bitwise maps for a single threshold plane: ink, 4 edges, enclosed holes -> 6x36=216d."""
    b = imgs_u8 > thresh
    c  = b[:, 2:26, 2:26]
    u  = b[:, 1:25, 2:26]; dn = b[:, 3:27, 2:26]
    l  = b[:, 2:26, 1:25]; r  = b[:, 2:26, 3:27]
    hu = np.maximum.accumulate(c, axis=1)
    hd = np.maximum.accumulate(c[:, ::-1, :], axis=1)[:, ::-1, :]
    hl = np.maximum.accumulate(c, axis=2)
    hr = np.maximum.accumulate(c[:, :, ::-1], axis=2)[:, :, ::-1]
    emp = ~c
    H = emp & hu & hd & hl & hr
    N = len(imgs_u8)
    maps = [c, c & ~u, c & ~dn, c & ~l, c & ~r, H]
    return np.concatenate([m.reshape(N, 6, 4, 6, 4).sum(axis=(2, 4)).reshape(N, 36) for m in maps], axis=1).astype(np.uint8)


def gray_14_and_grads(imgs_u8):
    """14x14 grayscale (0..63) + 14x14 |dx| and |dy| texture gradients (0..63) -> 3*196 = 588d."""
    N = len(imgs_u8)
    g = (imgs_u8.astype(np.int16).reshape(N, 14, 2, 14, 2).sum(axis=(2, 4)) >> 4)  # (N, 14, 14) in 0..63
    dx = np.zeros_like(g); dx[:, :, 1:] = np.abs(g[:, :, 1:] - g[:, :, :-1])
    dy = np.zeros_like(g); dy[:, 1:, :] = np.abs(g[:, 1:, :] - g[:, :-1, :])
    return np.concatenate([g.reshape(N, 196), dx.reshape(N, 196), dy.reshape(N, 196)], axis=1).astype(np.uint8)


def eval_stage2(name, F_tr, F_dv, h1=192, h2=64, epochs=35, lr=3e-3):
    t0 = time.perf_counter()
    torch.manual_seed(0)
    Xtr = torch.tensor(F_tr.astype(np.float32) / 64.0)
    Ytr = torch.tensor(y_aug, dtype=torch.long)
    Xdv = torch.tensor(F_dv.astype(np.float32) / 64.0)
    net = nn.Sequential(nn.Linear(F_tr.shape[1], h1), nn.ReLU(), nn.Dropout(0.1), nn.Linear(h1, h2), nn.ReLU(), nn.Linear(h2, 10))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 2048):
            idx = perm[i : i + 2048]
            loss = F.cross_entropy(net(Xtr[idx]), Ytr[idx], label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        acc_fp = (net(Xdv).argmax(1).numpy() == y_dv).mean() * 100
    print(f"[{name:48s}] dim={F_tr.shape[1]:4d} | dev_acc={acc_fp:5.2f}% | {time.perf_counter()-t0:.1f}s", flush=True)


# Also check Stage 1 linear accuracy with multi-threshold (3 planes x 6 maps = 648d, ZERO centering!)
def eval_linear(name, F_tr, F_dv):
    torch.manual_seed(0)
    Xtr = torch.tensor(F_tr.astype(np.float32) / 16.0)
    Ytr = torch.tensor(y_aug, dtype=torch.long)
    Xdv = torch.tensor(F_dv.astype(np.float32) / 16.0)
    lin = nn.Linear(F_tr.shape[1], 10)
    opt = torch.optim.AdamW(lin.parameters(), lr=0.04, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)
    for _ in range(20):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 2048):
            idx = perm[i : i + 2048]
            loss = F.cross_entropy(lin(Xtr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    with torch.no_grad():
        acc = (lin(Xdv).argmax(1).numpy() == y_dv).mean() * 100
    print(f"  Linear [{name:42s}] dim={F_tr.shape[1]:4d} | dev_acc={acc:5.2f}%", flush=True)


if __name__ == "__main__":
    x_train, y_train, _, _ = load_fashion_mnist()
    x_tr, y_tr = x_train[:50000], y_train[:50000]
    x_dv, y_dv = x_train[50000:], y_train[50000:]

    rng = np.random.default_rng(2026)
    x_aug = np.concatenate([
        x_tr,
        x_tr[:, :, ::-1].copy(),
        affine_warp_batch(x_tr, rng, rot_deg=6.0, shift_px=1.5, scale_j=0.06, shear_j=0.04),
        affine_warp_batch(x_tr[:, :, ::-1].copy(), rng, rot_deg=6.0, shift_px=1.5, scale_j=0.06, shear_j=0.04),
    ], axis=0)
    y_aug = np.tile(y_tr, 4)

    bb31_tr, bb31_dv   = bb_6x6_plane(x_aug, 31),  bb_6x6_plane(x_dv, 31)
    bb127_tr, bb127_dv = bb_6x6_plane(x_aug, 127), bb_6x6_plane(x_dv, 127)
    bb191_tr, bb191_dv = bb_6x6_plane(x_aug, 191), bb_6x6_plane(x_dv, 191)
    mt_tr = np.concatenate([bb31_tr, bb127_tr, bb191_tr], axis=1)
    mt_dv = np.concatenate([bb31_dv, bb127_dv, bb191_dv], axis=1)

    eval_linear("Single thresh >127 (6 maps, uncentered)", bb127_tr, bb127_dv)
    eval_linear("Multi-thresh >31,>127,>191 (18 maps, uncentered)", mt_tr, mt_dv)

    gg_tr, gg_dv = gray_14_and_grads(x_aug), gray_14_and_grads(x_dv)
    raw_tr, raw_dv = (x_aug.reshape(len(x_aug), 784) >> 2), (x_dv.reshape(len(x_dv), 784) >> 2)

    eval_stage2("Pass 1: Multi-thresh BB (648d) only", mt_tr, mt_dv)
    eval_stage2("Pass 2: Multi-thresh BB + 14x14 gray+grads", np.concatenate([mt_tr, gg_tr], axis=1), np.concatenate([mt_dv, gg_dv], axis=1))
    eval_stage2("Pass 3: Multi-thresh BB + full 28x28 gray>>2", np.concatenate([mt_tr, raw_tr], axis=1), np.concatenate([mt_dv, raw_dv], axis=1), h1=256, h2=96)
