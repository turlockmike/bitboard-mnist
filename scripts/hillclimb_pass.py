"""Fast, disciplined hill-climb runner on x_train[:50000] -> dev=x_train[50000:].
Uses PyTorch Adam+Cosine (3-5s per pass on CPU!) and also tests +-10 deg / +-15 deg rotation robustness.
NEVER touches x_test!
"""
import time
from collections import Counter
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import rotate
from train_export import load_mnist

x_train, y_train, _, _ = load_mnist()
x_tr, y_tr = x_train[:50000], y_train[:50000]
x_dev, y_dev = x_train[50000:], y_train[50000:]

# Precompute a fixed rotated dev slice (2,000 images rotated randomly in [-15, +15] deg)
rng = np.random.default_rng(42)
angles_10 = rng.uniform(-10.0, 10.0, size=2000)
angles_15 = rng.uniform(-15.0, 15.0, size=2000)
x_dev_r10 = np.array([np.clip(rotate(x_dev[i], angles_10[i], reshape=False, order=1), 0, 255).astype(np.uint8) for i in range(2000)])
x_dev_r15 = np.array([np.clip(rotate(x_dev[i], angles_15[i], reshape=False, order=1), 0, 255).astype(np.uint8) for i in range(2000)])
y_dev_2k = y_dev[:2000]


def center_bitboard_28(b28: np.ndarray) -> np.ndarray:
    """Fast integer bbox centering via bit-shifts (~12 ns in C)."""
    out = np.zeros_like(b28)
    for i in range(len(b28)):
        im = b28[i]
        ys, xs = np.nonzero(im)
        if len(xs) == 0:
            continue
        dy = 13 - (int(ys.min()) + int(ys.max())) // 2
        dx = 13 - (int(xs.min()) + int(xs.max())) // 2
        y0 = max(0, -dy); y1 = min(28, 28 - dy)
        x0 = max(0, -dx); x1 = min(28, 28 - dx)
        out[i, y0 + dy : y1 + dy, x0 + dx : x1 + dx] = im[y0:y1, x0:x1]
    return out


def extract_maps(imgs_u8, thresh=127, do_center=False, add_2x2=False, dual_thresh=False):
    b = imgs_u8 > thresh
    if do_center:
        b = center_bitboard_28(b)
    c  = b[:, 2:26, 2:26]
    u  = b[:, 1:25, 2:26]
    dn = b[:, 3:27, 2:26]
    l  = b[:, 2:26, 1:25]
    r  = b[:, 2:26, 3:27]
    ul = b[:, 1:25, 1:25]
    ur = b[:, 1:25, 3:27]
    dl = b[:, 3:27, 1:25]
    dr = b[:, 3:27, 3:27]

    hu = np.maximum.accumulate(c, axis=1)
    hd = np.maximum.accumulate(c[:, ::-1, :], axis=1)[:, ::-1, :]
    hl = np.maximum.accumulate(c, axis=2)
    hr = np.maximum.accumulate(c[:, :, ::-1], axis=2)[:, :, ::-1]
    emp = ~c
    ud = emp & hu & hd
    lr = emp & hl & hr
    H  = ud & hl & hr

    ch_list = [
        c, c & ~u, c & ~dn, c & ~l, c & ~r,
        c & ur & dl & ~(ul & dr), c & ul & dr & ~(ur & dl),
        H, (ud & hr) ^ H, (ud & hl) ^ H, (lr & hd) ^ H, (lr & hu) ^ H,
    ]
    if add_2x2:
        ch_list.extend([
            c & ~u & ~l, c & ~u & ~r, c & ~dn & ~l, c & ~dn & ~r,
            ~c & u & l,  ~c & u & r,  ~c & dn & l,  ~c & dn & r,
        ])
    if dual_thresh:
        b2 = imgs_u8 > 31
        if do_center:
            b2 = center_bitboard_28(b2)
        c2 = b2[:, 2:26, 2:26]
        hu2 = np.maximum.accumulate(c2, axis=1)
        hd2 = np.maximum.accumulate(c2[:, ::-1, :], axis=1)[:, ::-1, :]
        hl2 = np.maximum.accumulate(c2, axis=2)
        hr2 = np.maximum.accumulate(c2[:, :, ::-1], axis=2)[:, :, ::-1]
        ch_list.extend([
            c2 & ~c,
            (~c2) & hu2 & hd2 & hl2 & hr2,
        ])
    return np.stack(ch_list, axis=1)


def pool(chans, g=4, overlap=False):
    N, C, H, W = chans.shape
    s = H // g
    p = chans.reshape(N, C, g, s, g, s).sum(axis=(3, 5)).reshape(N, -1)
    if overlap:
        h = s // 2
        sub = chans[:, :, h : H - h, h : W - h]
        p2 = sub.reshape(N, C, g - 1, s, g - 1, s).sum(axis=(3, 5)).reshape(N, -1)
        p = np.concatenate([p, p2], axis=1)
    return p.astype(np.float32)


def fit_linear_int8(F_tr, y_tr, F_dev, F_r10, F_r15, epochs=25, lr=0.05, wd=1e-4):
    torch.manual_seed(0)
    mx = max(float(F_tr.max()), 1.0)
    Xtr = torch.tensor(F_tr / mx, dtype=torch.float32)
    Ytr = torch.tensor(y_tr, dtype=torch.long)
    lin = nn.Linear(F_tr.shape[1], 10)
    opt = torch.optim.AdamW(lin.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), 1024):
            idx = perm[i : i + 1024]
            loss = F.cross_entropy(lin(Xtr[idx]), Ytr[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    with torch.no_grad():
        W = lin.weight.numpy() / mx
        b = lin.bias.numpy()
        sc = 127.0 / np.max(np.abs(W))
        W_i8 = np.round(W * sc).astype(np.int8)
        b_i32 = np.round(b * sc).astype(np.int32)
        p_dev = np.argmax(F_dev.astype(np.int32) @ W_i8.astype(np.int32).T + b_i32, axis=1)
        p_r10 = np.argmax(F_r10.astype(np.int32) @ W_i8.astype(np.int32).T + b_i32, axis=1)
        p_r15 = np.argmax(F_r15.astype(np.int32) @ W_i8.astype(np.int32).T + b_i32, axis=1)
    return p_dev, p_r10, p_r15


def run_pass(name, feat_fn, prev_preds=None):
    t0 = time.perf_counter()
    F_tr = feat_fn(x_tr)
    F_dev = feat_fn(x_dev)
    F_r10 = feat_fn(x_dev_r10)
    F_r15 = feat_fn(x_dev_r15)
    p_dev, p_r10, p_r15 = fit_linear_int8(F_tr, y_tr, F_dev, F_r10, F_r15)
    errs = (p_dev != y_dev)
    n_err = int(errs.sum())
    r10 = (p_r10 == y_dev_2k).mean() * 100
    r15 = (p_r15 == y_dev_2k).mean() * 100
    msg = (f"[{name}] dim={F_tr.shape[1]:4d} | dev_err={n_err:3d} ({100-n_err/100:5.2f}%) "
           f"| rot10={r10:5.2f}% rot15={r15:5.2f}% | {time.perf_counter()-t0:.1f}s")
    if prev_preds is not None:
        pe = (prev_preds != y_dev)
        msg += f" | fix={int((pe&~errs).sum()):3d} brk={int((~pe&errs).sum()):3d} net={n_err-int(pe.sum()):+d}"
    print(msg, flush=True)
    pairs = Counter((int(y_dev[i]), int(p_dev[i])) for i in np.where(errs)[0])
    print("  Top 6:", ", ".join(f"{t}->{p}:{c}" for (t, p), c in pairs.most_common(6)), flush=True)
    return p_dev


if __name__ == "__main__":
    p0 = run_pass("Pass 0: Baseline 12ch 4x4 (Adam int8)", lambda x: pool(extract_maps(x), 4))
    p1 = run_pass("Pass 1: +Bitboard centering", lambda x: pool(extract_maps(x, do_center=True), 4), p0)
    use_center = (p1 != y_dev).sum() < (p0 != y_dev).sum()
    best = p1 if use_center else p0

    p2 = run_pass("Pass 2: Finer 6x6 grid (4x4px cells)", lambda x: pool(extract_maps(x, do_center=use_center), 6), best)
    use_g = 6 if (p2 != y_dev).sum() < (best != y_dev).sum() else 4
    best = p2 if use_g == 6 else best

    p3 = run_pass(f"Pass 3: +2x2 corners/junctions ({use_g}x{use_g})", lambda x: pool(extract_maps(x, do_center=use_center, add_2x2=True), use_g), best)
    use_2x2 = (p3 != y_dev).sum() < (best != y_dev).sum()
    best = p3 if use_2x2 else best

    p4 = run_pass(f"Pass 4: +Dual thresh (>31 fringe+holes)", lambda x: pool(extract_maps(x, do_center=use_center, add_2x2=use_2x2, dual_thresh=True), use_g), best)
    use_dual = (p4 != y_dev).sum() < (best != y_dev).sum()
    best = p4 if use_dual else best

    p5 = run_pass(f"Pass 5: +Overlapping half-step grid", lambda x: pool(extract_maps(x, do_center=use_center, add_2x2=use_2x2, dual_thresh=use_dual), use_g, overlap=True), best)
