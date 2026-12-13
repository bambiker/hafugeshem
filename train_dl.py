"""Train the experimental learned nowcast (dl.py) on archived radar frames.

usage: python train_dl.py [--archive DIR] [--cache DIR] [--npy DIR] [--epochs N] [--out model/dl.npz]
  --archive  the 'archive' branch layout: YYYY/MM/DD/HHMM.png colour-level frames (Israel local time)
  --cache    raw IMS PNGs (IMSRadar4GIS_YYYYmmddHHMM_0.png)
  --npy      decoded fields saved as YYYYmmddHHMM.npy
Validation leaves one rainy period out: the network is trained without it and scored on it, against the
plain advection forecast on the same cells. Then the final network is trained on everything.
"""
import argparse, glob, json, os, sys, time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
from PIL import Image
import torch, torch.nn as nn

import nowcast as n
import nowcast2 as m
import declutter
import dl

LEVELS = sorted(n.CB_MM)
ADV_THR = (10 * np.log10(m.RAIN_MM) - dl.ZERO_DB) / 40.0       # channel-0 value of the rain threshold


def load(args):
    frames = {}
    if args.archive:
        for p in glob.glob(os.path.join(args.archive, "*", "*", "*", "*.png")):
            parts = p.split(os.sep)[-4:]
            t = datetime.strptime("".join(parts[:3]) + parts[3][:4], "%Y%m%d%H%M")
            lv = np.asarray(Image.open(p))
            frames[t] = np.where(lv > 0, np.array([0] + LEVELS, np.float32)[lv], 0.0)
    if args.cache:
        for p in glob.glob(os.path.join(args.cache, "IMSRadar4GIS_*_0.png")):
            t = datetime.strptime(os.path.basename(p)[13:25], "%Y%m%d%H%M")
            frames.setdefault(t, n.decode(open(p, "rb").read()))
    if args.npy:
        for p in glob.glob(os.path.join(args.npy, "*.npy")):
            t = datetime.strptime(os.path.basename(p)[:12], "%Y%m%d%H%M")
            frames.setdefault(t, np.load(p))
    # the same cleaning as the live build (streaks and specks); kept as colour-scale levels, 1 byte a pixel
    out = LevelFrames()
    for t in sorted(frames):
        f = frames.pop(t)
        out.put(t, np.where(declutter.speckle_mask(f), f, 0.0))
    return out


class LevelFrames(dict):
    """{time: frame} that stores each frame as uint8 colour-scale levels (a month of frames fits in memory)
    and hands out mm/h float32 arrays."""
    MM = np.array([0.0] + LEVELS, np.float32)

    def put(self, t, f):
        lv = np.zeros(f.shape, np.uint8)
        for i, v in enumerate(LEVELS, start=1):
            lv[f >= v] = i
        dict.__setitem__(self, t, lv)

    def __getitem__(self, t):
        return self.MM[dict.__getitem__(self, t)]


def sample_many(U, V, cy, cx, xs, ys):
    fy = np.clip((ys - cy[0]) / m.STRIDE, 0, len(cy) - 1.0001); fx = np.clip((xs - cx[0]) / m.STRIDE, 0, len(cx) - 1.0001)
    i, j = fy.astype(int), fx.astype(int); ay, ax = fy - i, fx - j
    bl = lambda A: A[i, j] * (1 - ay) * (1 - ax) + A[i + 1, j] * ay * (1 - ax) + A[i, j + 1] * (1 - ay) * ax + A[i + 1, j + 1] * ay * ax
    return bl(U), bl(V)


def build_samples(frames, max_origins=300):
    """One sample per (origin, lead): X (C,h,w), y (h,w), mask (h,w), period id (the rainy spell it belongs to)."""
    times = sorted(frames)
    # a new rainy period starts after a hole in the data (>30 min) or after an hour of dry radar, so the
    # periods held out for testing are separate weather events, not neighbouring minutes of the same storm
    period, pid, prev, dry_since = {}, 0, None, None
    for t in times:
        wet = (frames[t] >= m.RAIN_MM).mean() > 0.001
        if prev is not None and (t - prev > timedelta(minutes=30)
                                 or (wet and dry_since is not None and t - dry_since >= timedelta(hours=1))):
            pid += 1
        dry_since = None if wet else (dry_since or t)
        period[t] = pid; prev = t
    S = []
    five = timedelta(minutes=5)
    origins = [t0 for t0 in times if all(t0 - k * five in frames for k in range(7))
               and any(t0 + timedelta(minutes=L) in frames for L in dl.LEADS)
               and (frames[t0] >= m.RAIN_MM).mean() > 0.001]                 # skip dry frames: nothing to learn
    if len(origins) > max_origins:                                          # keep memory and time bounded
        origins = [origins[k] for k in np.linspace(0, len(origins) - 1, max_origins).astype(int)]
    for t0 in origins:
        hist = [t0 - k * five for k in range(6, -1, -1)]
        targets = [L for L in dl.LEADS if t0 + timedelta(minutes=L) in frames]
        U, V, _, (cy, cx) = m.motion_field([(h, frames[h]) for h in hist])
        feats = dl.features({lag: frames[t0 - timedelta(minutes=lag)] for lag in dl.LAGS}, U, V, cy, cx, sample_many, targets)
        for L in targets:
            X = feats[L]
            y = dl.truth(frames[t0 + timedelta(minutes=L)], m.RAIN_MM)
            near = (X[:3].max(0) > 0.05) | (y > 0)                        # cells with rain around; skip empty sea/desert
            from scipy import ndimage
            mask = ndimage.binary_dilation(near, iterations=6).astype(np.float32)
            S.append((X.astype(np.float16), y.astype(np.float16), mask.astype(np.float16), period[t0], L))
    return S


class Net(nn.Module):
    DIL = [1, 2, 4, 8, 1]

    def __init__(self, cin=4, w=16):
        super().__init__()
        self.c = nn.ModuleList([nn.Conv2d(cin, w, 3, padding=1, dilation=1), nn.Conv2d(w, w, 3, padding=2, dilation=2),
                                nn.Conv2d(w, w, 3, padding=4, dilation=4), nn.Conv2d(w, w, 3, padding=8, dilation=8),
                                nn.Conv2d(w, 1, 1)])
        # residual design: logit = scale * (carried rain - rain threshold) + learned correction.
        # It starts as exactly the advection forecast and only learns what that forecast gets wrong.
        self.scale = nn.Parameter(torch.tensor(30.0))
        with torch.no_grad():
            self.c[-1].weight.zero_(); self.c[-1].bias.zero_()

    def forward(self, x):
        base = self.scale * (x[:, 0] - ADV_THR)
        h = x
        for k, c in enumerate(self.c):
            h = c(h)
            if k < len(self.c) - 1:
                h = torch.relu(h)
        return base + h[:, 0]


def train(samples, epochs, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    net = Net(); opt = torch.optim.Adam(net.parameters(), lr=3e-3, weight_decay=1e-4)
    X = torch.tensor(np.stack([s[0] for s in samples])); Y = torch.tensor(np.stack([s[1] for s in samples]))
    M = torch.tensor(np.stack([s[2] for s in samples]))
    for ep in range(epochs):
        perm = torch.randperm(len(X))
        for k in range(0, len(X), 8):
            b = perm[k:k + 8]
            xb, yb, mb = X[b].float(), Y[b].float(), M[b].float()   # float16 in memory, float32 per batch
            if np.random.rand() < 0.5:                                     # flips: the rain can come from any side
                xb, yb, mb = xb.flip(-1), yb.flip(-1), mb.flip(-1)
            loss = (nn.functional.binary_cross_entropy_with_logits(net(xb), yb, reduction="none") * mb).sum() / mb.sum()
            opt.zero_grad(); loss.backward(); opt.step()
    return net


def probs(net, samples):
    with torch.no_grad():
        return [torch.sigmoid(net(torch.tensor(s[0][None]).float()))[0].numpy() for s in samples]


def counts(pred, y, mask):
    p, o = pred[mask > 0], y[mask > 0] > 0
    return np.array([(p & o).sum(), (~p & o).sum(), (p & ~o).sum()])


def csi(pred, y, mask):
    h, mi, fa = counts(pred, y, mask)
    return h / max(1, h + mi + fa)


def best_thr(P, samples, L):
    cand = np.arange(0.15, 0.71, 0.05)
    idx = [k for k, s in enumerate(samples) if s[4] == L]
    if not idx:
        return 0.5
    sc = [np.mean([csi(P[k] >= c, samples[k][1], samples[k][2]) for k in idx]) for c in cand]
    return float(cand[int(np.argmax(sc))])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive"); ap.add_argument("--cache"); ap.add_argument("--npy")
    ap.add_argument("--epochs", type=int, default=25); ap.add_argument("--max-origins", type=int, default=450)
    ap.add_argument("--cv-epochs", type=int, default=10); ap.add_argument("--out", default=dl.MODEL_PATH)
    args = ap.parse_args()
    frames = load(args)
    S = build_samples(frames, args.max_origins)
    periods = sorted({s[3] for s in S})
    print(f"{len(frames)} frames, {len(S)} samples, {len(periods)} rainy periods")
    if not S:
        sys.exit("no samples: need runs of at least 7 consecutive frames plus later frames")
    adv_thr = ADV_THR
    report = {}
    # validation: the rainy periods are split into up to 4 groups of neighbouring periods (about the same number of
    # samples each); the network is trained without one group and scored on it, for each group in turn. Scores are
    # pooled hits / misses / false alarms on the coarse grid cells, the same cells for the network and advection.
    folds = []
    if len(periods) >= 2:
        k_folds = min(4, len(periods))
        per_p = {p: sum(1 for s_ in S if s_[3] == p) for p in periods}
        cum, total = 0, sum(per_p.values())
        fold_of = {}
        for p in periods:
            fold_of[p] = min(k_folds - 1, int(k_folds * cum / total)); cum += per_p[p]
        folds = [[p for p in periods if fold_of[p] == f] for f in range(k_folds)]
        folds = [f for f in folds if f]
    if folds:
        rows = {L: [np.zeros(3), np.zeros(3)] for L in dl.LEADS}
        for f, held in enumerate(folds):
            tr = [s_ for s_ in S if s_[3] not in held]; te = [s_ for s_ in S if s_[3] in held]
            t1 = time.time()
            net = train(tr, args.cv_epochs)
            Ptr, Pte = probs(net, tr), probs(net, te)
            for L in dl.LEADS:
                idx = [k for k, s_ in enumerate(te) if s_[4] == L]
                if not idx: continue
                thr = best_thr(Ptr, tr, L)
                for k in idx:
                    rows[L][0] += counts(Pte[k] >= thr, te[k][1], te[k][2])
                    rows[L][1] += counts(te[k][0][0].astype(np.float32) >= adv_thr, te[k][1], te[k][2])
            print(f"fold {f + 1}/{len(folds)}: {len(held)} periods held out, {len(te)} test samples ({time.time() - t1:.0f}s)", flush=True)
        print("lead  learned  advection   (CSI on periods left out of training)")
        pct = lambda c: c[0] / max(1, c.sum())
        for L in dl.LEADS:
            if rows[L][0].sum():
                a, b = pct(rows[L][0]), pct(rows[L][1])
                report[L] = [round(100 * a, 1), round(100 * b, 1)]
                print(f"{L:4d}   {100 * a:5.1f}    {100 * b:5.1f}")
    net = train(S, args.epochs)
    P = probs(net, S)
    thr = [best_thr(P, S, L) for L in dl.LEADS]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    arrs = {}
    for k, c in enumerate(net.c):
        arrs[f"w{k}"] = c.weight.detach().numpy().astype(np.float32); arrs[f"b{k}"] = c.bias.detach().numpy().astype(np.float32)
    info = json.dumps({"frames": len(frames), "samples": len(S), "periods": len(periods),
                       "from": min(frames).strftime("%Y-%m-%d %H:%M"), "to": max(frames).strftime("%Y-%m-%d %H:%M"),
                       "trained": datetime.now(ZoneInfo("Asia/Jerusalem")).strftime("%Y-%m-%d %H:%M"), "validation": report,
                       "folds": len(folds)})
    np.savez(args.out, dil=np.array(Net.DIL), leads=np.array(dl.LEADS), thr=np.array(thr), info=info,
             scale=np.float32(net.scale.item()), adv_thr=np.float32(ADV_THR), **arrs)
    print("saved", args.out, "thresholds", thr)
    # check that the numpy forward pass gives the same numbers as PyTorch
    mdl = dl.Model(args.out)
    print("numpy vs torch max diff:", float(np.abs(mdl.prob(S[0][0].astype(np.float32)) - P[0]).max()))


if __name__ == "__main__":
    main()
