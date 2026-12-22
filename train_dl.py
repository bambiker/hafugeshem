"""Train the experimental learned nowcast (dl.py) on archived radar frames.

usage: python train_dl.py [--archive DIR] [--cache DIR] [--npy DIR] [--passes N] [--out model/dl.npz]
  --archive  the 'archive' branch layout: YYYY/MM/DD/HHMM.png colour-level frames (Israel local time); several
             folders separated by commas: the first one that has a frame wins (archive-hybrid before archive)
  --cache    raw IMS PNGs (IMSRadar4GIS_YYYYmmddHHMM_0.png)
  --npy      decoded fields saved as YYYYmmddHHMM.npy
Validation leaves one rainy period out: the network is trained without it and scored on it, against the
plain advection forecast on the same cells. Then the final network is trained on everything.
"""
import argparse, glob, json, os, sys, time, zlib
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np
from PIL import Image
import torch, torch.nn as nn

import nowcast as n
import nowcast2 as m
import declutter
import dl
from verify import box_mean, NB_R, NB_T

LEVELS = sorted(n.CB_MM)
USE_TERRAIN = False                # set from --terrain: add the ground channels (dl.features)
SHORT_LEAD = 10                    # the site's main forecast: moved radar up to here, area method beyond (app.js)
HEAVY_MM = 2.0                     # "strong rain" for the loss weight and the strong-rain hit rate
ADV_THR = (10 * np.log10(m.RAIN_MM) - dl.ZERO_DB) / 40.0       # channel-0 value of the rain threshold
# intensity: one output per threshold (mm/h on the raw radar scale, as archived): rain, moderate, strong.
# Each says "at least this much"; the map draws the strongest class that passes, with amounts kept inside
# the class (and under the strongest rain on the radar now), so the model cannot invent 300 mm/h.
CLASS_MM = [m.RAIN_MM, 2.0, 6.0]
ADV_THRS = [(10 * np.log10(t) - dl.ZERO_DB) / 40.0 for t in CLASS_MM]
K = len(CLASS_MM)


def load(args):
    """All frames, cleaned as in the live build (streaks and specks) and kept as 1-byte colour levels; each
    frame is decoded, cleaned and packed on its own, so memory stays ~1 MB a frame."""
    out = LevelFrames()
    clean = lambda f: np.where(declutter.speckle_mask(f), f, 0.0)
    if args.archive:
        mm = np.array([0] + LEVELS, np.float32)
        for d in args.archive.split(","):
            for p in sorted(glob.glob(os.path.join(d, "*", "*", "*", "*.png"))):
                parts = p.split(os.sep)[-4:]
                t = datetime.strptime("".join(parts[:3]) + parts[3][:4], "%Y%m%d%H%M")
                if t not in out:
                    out.put(t, clean(mm[np.asarray(Image.open(p))]))
    if args.cache:
        for p in glob.glob(os.path.join(args.cache, "IMSRadar4GIS_*_0.png")):
            t = datetime.strptime(os.path.basename(p)[13:25], "%Y%m%d%H%M")
            if t not in out:
                out.put(t, clean(n.decode(open(p, "rb").read())))
    if args.npy:
        for p in glob.glob(os.path.join(args.npy, "*.npy")):
            t = datetime.strptime(os.path.basename(p)[:12], "%Y%m%d%H%M")
            if t not in out:
                out.put(t, clean(np.load(p)))
    return LevelFrames(sorted(dict.items(out)))


class LevelFrames(dict):
    """{time: frame} that stores each frame as compressed colour-scale levels (months of frames fit in memory)
    and hands out mm/h float32 arrays."""
    MM = np.array([0.0] + LEVELS, np.float32)

    def put(self, t, f):
        lv = np.zeros(f.shape, np.uint8)
        for i, v in enumerate(LEVELS, start=1):
            lv[f >= v] = i
        dict.__setitem__(self, t, (f.shape, zlib.compress(lv.tobytes(), 1)))

    def __getitem__(self, t):
        shape, z = dict.__getitem__(self, t)
        return self.MM[np.frombuffer(zlib.decompress(z), np.uint8).reshape(shape)]


def sample_many(U, V, cy, cx, xs, ys):
    fy = np.clip((ys - cy[0]) / m.STRIDE, 0, len(cy) - 1.0001); fx = np.clip((xs - cx[0]) / m.STRIDE, 0, len(cx) - 1.0001)
    i, j = fy.astype(int), fx.astype(int); ay, ax = fy - i, fx - j
    bl = lambda A: A[i, j] * (1 - ay) * (1 - ax) + A[i + 1, j] * ay * (1 - ax) + A[i, j + 1] * (1 - ay) * ax + A[i + 1, j + 1] * ay * ax
    return bl(U), bl(V)


def build_samples(frames, max_origins=1800):
    """One sample per (origin, lead): X (C,h,w), y (h,w), mask (h,w), period id (the rainy spell it belongs to).
    Each origin gives four leads, a random one from each quarter of the hour: many different moments teach more
    than all twelve leads of a few moments, for the same memory."""
    from scipy import ndimage
    rng = np.random.default_rng(0)
    times = sorted(frames)
    # a new rainy period starts after a hole in the data (>30 min) or after an hour of dry radar, so the
    # periods held out for testing are separate weather events, not neighbouring minutes of the same storm
    period, pid, prev, dry_since = {}, 0, None, None
    for t in times:
        wet = (frames[t] >= m.SOLID_MM).mean() > 0.001
        if prev is not None and (t - prev > timedelta(minutes=30)
                                 or (wet and dry_since is not None and t - dry_since >= timedelta(hours=1))):
            pid += 1
        dry_since = None if wet else (dry_since or t)
        period[t] = pid; prev = t
    S = []
    five = timedelta(minutes=5)
    origins = [t0 for t0 in times if all(t0 - k * five in frames for k in range(7))
               and any(t0 + timedelta(minutes=L) in frames for L in dl.LEADS)
               and (frames[t0] >= m.SOLID_MM).mean() > 0.001]                 # skip dry frames: nothing to learn
    if len(origins) > max_origins:                                          # keep memory and time bounded
        origins = [origins[k] for k in np.linspace(0, len(origins) - 1, max_origins).astype(int)]
    for t0 in origins:
        hist = [t0 - k * five for k in range(6, -1, -1)]
        targets = [int(rng.choice(q)) for q in np.array_split(dl.LEADS, 4)]
        targets = [L for L in targets if t0 + timedelta(minutes=L) in frames]
        if not targets:
            continue
        if len(m._PAIR) > 200000:                                           # the motion cache grows without end otherwise
            m._PAIR.clear()
        U, V, _, (cy, cx) = m.motion_field([(h, frames[h]) for h in hist])
        wet0 = (frames[t0] >= m.RAIN_MM).astype(np.float32)
        area_at = lambda L, xs, ys: np.nan_to_num(box_mean(wet0, xs, ys, NB_R[L]), nan=0.0) >= NB_T(L)
        feats, area = dl.features({lag: frames[t0 - timedelta(minutes=lag)] for lag in dl.LAGS}, U, V, cy, cx,
                                  sample_many, targets, at_origin=area_at, use_terrain=USE_TERRAIN)
        for L in targets:
            X = feats[L]
            fut = dl.coarse(frames[t0 + timedelta(minutes=L)])
            y = sum((fut >= t).astype(np.float32) for t in CLASS_MM)      # 0 dry, 1 rain, 2 moderate, 3 strong
            near = (X[:3].max(0) > 0.05) | (y > 0)                        # cells with rain around; skip empty sea/desert
            mask = ndimage.binary_dilation(near, iterations=6).astype(np.float32)
            S.append((X.astype(np.float16), y.astype(np.float16), mask.astype(np.float16), period[t0], L, area[L], t0))
    return S


class Net(nn.Module):
    DIL = [1, 2, 4, 8, 1]

    def __init__(self, cin=None, w=32):
        cin = cin or 4 + (dl.N_TERRAIN if USE_TERRAIN else 0)
        super().__init__()
        self.c = nn.ModuleList([nn.Conv2d(cin, w, 3, padding=1, dilation=1), nn.Conv2d(w, w, 3, padding=2, dilation=2),
                                nn.Conv2d(w, w, 3, padding=4, dilation=4), nn.Conv2d(w, w, 3, padding=8, dilation=8),
                                nn.Conv2d(w, K, 1)])
        # residual design: logit = scale * (carried rain - rain threshold) + learned correction.
        # It starts as exactly the advection forecast and only learns what that forecast gets wrong.
        self.scale = nn.Parameter(torch.tensor(30.0))
        with torch.no_grad():
            self.c[-1].weight.zero_(); self.c[-1].bias.zero_()

    def forward(self, x):
        base = self.scale * (x[:, :1] - torch.tensor(ADV_THRS, dtype=x.dtype)[None, :, None, None])
        h = x
        for k, c in enumerate(self.c):
            h = c(h)
            if k < len(self.c) - 1:
                h = torch.relu(h)
        return base + h                                                    # (batch, K, h, w) logits


CROP = 117                         # training patch (coarse cells, ~280 km): about a quarter of the map
BATCH = 32
FAST16 = os.path.exists("/proc/cpuinfo") and "avx512_bf16" in open("/proc/cpuinfo").read()    # else 16-bit is slower


def patch(sample, rng):
    """A random patch around a random cell that has rain near it, so no time is spent on empty sea and desert."""
    X, y, mask = sample[:3]
    h, w = y.shape
    r, q = np.nonzero(mask[::8, ::8])
    k = rng.integers(len(r)) if len(r) else 0
    cr, cq = (r[k] * 8, q[k] * 8) if len(r) else (h // 2, w // 2)
    a = int(np.clip(cr - rng.integers(CROP), 0, h - CROP)); b = int(np.clip(cq - rng.integers(CROP), 0, w - CROP))
    sl = (slice(a, a + CROP), slice(b, b + CROP))
    return X[(slice(None),) + sl], y[sl], mask[sl]


def train(samples, passes, seed=0, heavy_weight=1.0):
    """passes: amount of training, in whole maps (four patches = one map). The learning rate rises for a tenth of
    the way and then falls to zero. No mirror images: here rain comes from the sea side, and mirrored maps
    (with mirrored ground) teach weather that does not happen; without them the held-out scores are higher."""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net().to(memory_format=torch.channels_last)
    lr0 = 3e-3
    opt = torch.optim.AdamW(net.parameters(), lr=lr0, weight_decay=1e-4)
    steps = max(1, passes * 4 // BATCH)
    order, t1 = [], time.time()
    for step in range(steps):
        u = step / steps
        for g in opt.param_groups:
            g["lr"] = max(1e-5, lr0 * (u / 0.1 if u < 0.1 else 0.5 * (1 + np.cos(np.pi * (u - 0.1) / 0.9))))
        while len(order) < BATCH:
            order += list(rng.permutation(len(samples)))
        parts = [patch(samples[order.pop()], rng) for _ in range(BATCH)]
        xb, yb, mb = (torch.from_numpy(np.stack([p[i] for p in parts]).astype(np.float32)) for i in range(3))
        # target: rain or not; cells with strong rain count heavy_weight times in the loss
        wb = mb * (1 + (heavy_weight - 1) * (yb >= 2).float())
        with torch.autocast("cpu", torch.bfloat16, enabled=FAST16):
            out = net(xb.to(memory_format=torch.channels_last))
        out = out.float()
        bce = lambda k: nn.functional.binary_cross_entropy_with_logits(out[:, k], (yb >= k + 1).float(), reduction="none")
        loss = (bce(0) * wb).sum() / wb.sum().clamp(min=1)
        for cls in range(1, K):                                            # the intensity classes, half weight
            loss = loss + 0.5 * (bce(cls) * mb).sum() / mb.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); opt.step()
        if step + 1 == min(20, steps) or (step + 1) % 1000 == 0:
            print(f"    step {step + 1}/{steps}, {(time.time() - t1) / (step + 1):.2f} s a step, {mem()}", flush=True)
    return net


CAND = np.arange(0.15, 0.71, 0.05)          # probability thresholds tried for "rain"


def counts(pred, y, mask, k=0):
    """[hits, misses, false alarms] for class k (rain, moderate, strong), then [strong-rain cells caught, strong-rain cells]."""
    p, yy = pred[mask > 0], y[mask > 0]
    o, s = yy >= k + 1, yy >= 2
    return np.array([(p & o).sum(), (~p & o).sum(), (p & ~o).sum(), (p & s).sum(), s.sum()])


def score(net, samples):
    """{lead: [hits, misses, false alarms] for every threshold in CAND} (pooled), without keeping the maps."""
    out = {L: np.zeros((len(CAND), 5)) for L in dl.LEADS}
    with torch.no_grad():
        for s_ in samples:
            p = torch.sigmoid(net(torch.from_numpy(s_[0][None].astype(np.float32))))[0, 0].numpy()
            for c, thr in enumerate(CAND):
                out[s_[4]][c] += counts(p >= thr, s_[1], s_[2])
    return out


def score_classes(net, samples):
    """{lead: (K, thresholds, 5)}: counts for every intensity class (class 0 = rain, as score())."""
    out = {L: np.zeros((K, len(CAND), 5)) for L in dl.LEADS}
    with torch.no_grad():
        for s_ in samples:
            p = torch.sigmoid(net(torch.from_numpy(s_[0][None].astype(np.float32))))[0].numpy()
            for k in range(K):
                for c, thr in enumerate(CAND):
                    out[s_[4]][k, c] += counts(p[k] >= thr, s_[1], s_[2], k)
    return out


def pooled_csi(c):
    return c[..., 0] / np.maximum(1, c[..., :3].sum(-1))


def best_thr(sc, L):
    """Threshold with the best pooled CSI on these counts."""
    return int(np.argmax(pooled_csi(sc[L]))) if sc[L].sum() else int(np.argmin(np.abs(CAND - 0.5)))


def mem():
    try:
        import resource
        return f"peak memory {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB"
    except Exception:
        return ""


def save(net, path, thr, thr_k, info):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arrs = {}
    for k, c in enumerate(net.c):
        arrs[f"w{k}"] = c.weight.detach().numpy().astype(np.float32); arrs[f"b{k}"] = c.bias.detach().numpy().astype(np.float32)
    if thr_k is not None:
        arrs["thr_k"] = np.array(thr_k)
    np.savez(path, dil=np.array(Net.DIL), leads=np.array(dl.LEADS), thr=np.array(thr), info=info,
             scale=np.float32(net.scale.item()), adv_thr=np.float32(ADV_THR), adv_thrs=np.array(ADV_THRS, np.float32),
             classes_mm=np.array(CLASS_MM), **arrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive"); ap.add_argument("--cache"); ap.add_argument("--npy")
    ap.add_argument("--passes", type=int, default=36000, help="amount of training, in whole maps"); ap.add_argument("--max-origins", type=int, default=1800)
    ap.add_argument("--no-validation", action="store_true"); ap.add_argument("--heavy-weight", type=float, default=3.0)
    ap.add_argument("--out", default=dl.MODEL_PATH)
    ap.add_argument("--save-folds", help="folder: also keep each validation network, with the dates it was not trained on")
    ap.add_argument("--terrain", action="store_true", help="also give the network the ground the rain crosses")
    args = ap.parse_args()
    global USE_TERRAIN
    USE_TERRAIN = args.terrain
    frames = load(args)
    S = build_samples(frames, args.max_origins)
    periods = sorted({s[3] for s in S})
    n_frames, t_from, t_to = len(frames), min(frames), max(frames)
    del frames                                                             # only the samples are needed from here
    print(f"{n_frames} frames, {len(S)} samples, {len(periods)} rainy periods, {mem()}", flush=True)
    if not S:
        sys.exit("no samples: need runs of at least 7 consecutive frames plus later frames")
    adv_thr = ADV_THR
    report, ireport = {}, {}
    # validation: the rainy periods are split into up to 3 groups of neighbouring periods (about the same number of
    # samples each); the network is trained without one group and scored on it, for each group in turn. Scores are
    # pooled hits / misses / false alarms on the coarse grid cells, the same cells for the network and advection.
    folds = []
    if len(periods) >= 2 and not args.no_validation:
        k_folds = min(3, len(periods))
        per_p = {p: sum(1 for s_ in S if s_[3] == p) for p in periods}
        cum, total = 0, sum(per_p.values())
        fold_of = {}
        for p in periods:
            fold_of[p] = min(k_folds - 1, int(k_folds * cum / total)); cum += per_p[p]
        folds = [[p for p in periods if fold_of[p] == f] for f in range(k_folds)]
        folds = [f for f in folds if f]
    held_rain, held_cls = {L: 0 for L in dl.LEADS}, {L: 0 for L in dl.LEADS}     # counts on held-out periods, all folds
    if folds:
        # learned, advection (moved radar only), area method, and the site's main forecast
        # (moved radar up to SHORT_LEAD minutes, area method beyond)
        rows = {L: np.zeros((4, 5)) for L in dl.LEADS}
        irows = {L: np.zeros((K, 2, 5)) for L in dl.LEADS}             # intensity: learned, moved radar
        for f, held in enumerate(folds):
            tr = [s_ for s_ in S if s_[3] not in held]; te = [s_ for s_ in S if s_[3] in held]
            t1 = time.time()
            net = train(tr, args.passes, heavy_weight=args.heavy_weight)
            sc_tr, sc_te = score(net, tr), score(net, te)
            if args.save_folds:
                os.makedirs(args.save_folds, exist_ok=True)
                save(net, os.path.join(args.save_folds, f"fold{f + 1}.npz"), [float(CAND[best_thr(sc_tr, L)]) for L in dl.LEADS], None,
                     json.dumps({"held_out": sorted({f"{s_[6]:%Y-%m-%d %H:%M}" for s_ in te})}))
            ic_tr, ic_te = score_classes(net, tr), score_classes(net, te)
            for L in dl.LEADS:
                if not sc_te[L].sum(): continue
                held_rain[L] = held_rain[L] + sc_te[L]; held_cls[L] = held_cls[L] + ic_te[L]
                rows[L][0] += sc_te[L][best_thr(sc_tr, L)]          # threshold chosen on the training part
                for k in range(1, K):
                    irows[L][k, 0] += ic_te[L][k][int(np.argmax(pooled_csi(ic_tr[L][k])))]
                    for s_ in te:
                        if s_[4] == L:
                            irows[L][k, 1] += counts(s_[0][0].astype(np.float32) >= ADV_THRS[k], s_[1], s_[2], k)
                for s_ in te:
                    if s_[4] == L:
                        adv = s_[0][0].astype(np.float32) >= adv_thr
                        rows[L][1] += counts(adv, s_[1], s_[2])
                        rows[L][2] += counts(s_[5], s_[1], s_[2])
                        rows[L][3] += counts(adv if L <= SHORT_LEAD else s_[5], s_[1], s_[2])
            print(f"fold {f + 1}/{len(folds)}: {len(held)} periods held out, {len(te)} test samples ({time.time() - t1:.0f}s)", flush=True)
        print(f"strong-rain weight {args.heavy_weight}; CSI on periods left out of training, then % of strong-rain"
              f" cells (>= {HEAVY_MM} mm/h) forecast as rain")
        print("lead  learned  advection  area   main  |  strong: learned  advection  main")
        csi_ = lambda c: 100 * c[0] / max(1, c[:3].sum())
        pod_ = lambda c: 100 * c[3] / max(1, c[4])
        for L in dl.LEADS:
            r = rows[L]
            if r[0].sum():
                report[L] = [round(csi_(r[0]), 1), round(csi_(r[1]), 1), round(csi_(r[3]), 1),
                             round(pod_(r[0]), 1), round(pod_(r[1]), 1), round(pod_(r[3]), 1)]
                print(f"{L:4d}   {csi_(r[0]):5.1f}    {csi_(r[1]):5.1f}   {csi_(r[2]):5.1f}  {csi_(r[3]):5.1f}  |"
                      f"          {pod_(r[0]):5.1f}    {pod_(r[1]):5.1f}  {pod_(r[3]):5.1f}")
        print("intensity CSI (learned vs moved radar), by class: " + ", ".join(f">= {t} mm/h" for t in CLASS_MM[1:]))
        for L in dl.LEADS:
            if irows[L].sum():
                ireport[L] = [[round(csi_(irows[L][k, 0]), 1), round(csi_(irows[L][k, 1]), 1)] for k in range(1, K)]
                print(f"{L:4d}   " + "   ".join(f"{a:5.1f} vs {b:5.1f}" for a, b in ireport[L]))
    # never let a bad training replace the model on the site: it has to beat the moved radar on held-out rain
    worse = [L for L, r in report.items() if r[0] <= r[1]]
    if worse:
        sys.exit(f"the learned forecast is not better than the moved radar at leads {worse}: nothing saved")
    net = train(S, args.passes, heavy_weight=args.heavy_weight)
    # thresholds: from the forecasts for periods the network had not seen, when there are any; on its own training
    # data the network is surer of itself than it is on new rain
    if any(np.sum(v) for v in held_rain.values()):
        sc, ic = held_rain, held_cls
    else:
        sc, ic = score(net, S), score_classes(net, S)
    pick = lambda c: float(CAND[int(np.argmax(pooled_csi(c)))]) if np.sum(c) else 0.5
    thr = [pick(sc[L]) for L in dl.LEADS]
    thr_k = [[pick(ic[L][k]) if np.sum(ic[L]) else 0.5 for L in dl.LEADS] for k in range(K)]
    thr_k[0] = thr
    info = json.dumps({"frames": n_frames, "samples": len(S), "periods": len(periods),
                       "from": t_from.strftime("%Y-%m-%d %H:%M"), "to": t_to.strftime("%Y-%m-%d %H:%M"),
                       "trained": datetime.now(ZoneInfo("Asia/Jerusalem")).strftime("%Y-%m-%d %H:%M"), "validation": report,
                       "folds": len(folds), "passes": args.passes, "origins": len({(s_[3], s_[6]) for s_ in S}), "heavy_weight": args.heavy_weight, "terrain": USE_TERRAIN,
                       "validation_columns": ["learned", "advection", "main", "strong learned", "strong advection", "strong main"],
                       "rain_mm": m.RAIN_MM, "classes_mm": CLASS_MM, "intensity_validation": ireport})
    save(net, args.out, thr, thr_k, info)
    print("saved", args.out, "thresholds", thr)
    # check that the numpy forward pass gives the same numbers as PyTorch
    mdl = dl.Model(args.out)
    with torch.no_grad():
        p0 = torch.sigmoid(net(torch.from_numpy(S[0][0][None].astype(np.float32))))[0].numpy()
    print("numpy vs torch max diff:", float(np.abs(mdl.probs(S[0][0].astype(np.float32), monotone=False) - p0).max()))


if __name__ == "__main__":
    main()
