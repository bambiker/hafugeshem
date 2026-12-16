"""Does knowing the rain's life cycle help the forecast? Month check of the area method with two additions:

  surv  rain carried from big / strong rain areas counts more than rain from small / weak ones (cells live
        longer when they are big and strong: study_genesis.py)
  geo   the place it arrives at: sea / coast / plain / hills / mountains x wind up the slope / flat / lee
        (rain forms on the coast and on slopes the wind climbs, dies in the lee)
  both  the two together

Honest: each is a logistic regression learned on odd days and scored on even days, and the other way round;
"base" (the site's area method) gets the same treatment, so its threshold is tuned the same way.

Radar distortions (blocked rays, sea echoes, rays that see too much or too little) are found from the
month itself: how often each place had rain, compared with places at the same distance from the radar on
nearby bearings. Those places are left out of learning and scoring (scores with them are printed too).
"place" uses only height, coast and wind, never the map of where rain formed, so it cannot learn the radar's
distortions.

  python eval_lifecycle.py --archive-in archivedir --stats statsdir --out lifecycle [--wind wind.pkl]
"""
import argparse, math, os, pickle, time
from datetime import timedelta
import numpy as np
from scipy import ndimage
import backfill, declutter, dl, verify
import nowcast as n
import nowcast2 as m
import eval_motion as em

FIVE = timedelta(minutes=5)
LEADS = [15, 20, 30, 45, 60]
PTS = 1500
KM2 = 0.595 ** 2
SIZE_B = [30, 100, 300, 1000]          # km2
PEAK_B = [3, 8, 20]                    # mm/h
NCLS = (len(SIZE_B) + 1) * (len(PEAK_B) + 1)
GEO_NAMES = ["sea >20 km", "sea near coast", "coastal plain", "inland low", "hills 200-500 m", "mountains >500 m"]
SLOPE_NAMES = ["lee", "flat", "upslope"]


def quality_map(times, F, out):
    """Wet frequency per coarse place vs places at the same range on nearby bearings -> distortion mask."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    acc, cnt = None, 0
    t1 = time.time()
    for k, t in enumerate(times):
        c = dl.coarse(F.get(t)[1])
        if (c >= m.RAIN_MM).mean() < 0.002:
            continue
        acc = (c >= m.RAIN_MM).astype(np.float64) if acc is None else acc + (c >= m.RAIN_MM)
        cnt += 1
        if k % 1000 == 0:
            print(f"  quality {k}/{len(times)} ({time.time() - t1:.0f}s)", flush=True)
    fr = acc / cnt
    h, w = fr.shape
    yy, xx = np.mgrid[0:h, 0:w]
    rpx, rpy = n.to_px(32.007, 34.81456, 940, 940)
    dx, dy = (xx + .5) * dl.DS - rpx, (yy + .5) * dl.DS - rpy
    rng = np.hypot(dx, dy) * 0.595; az = (np.degrees(np.arctan2(dx, -dy)) + 360) % 360
    ref = np.full_like(fr, np.nan)
    rb = (rng // 5).astype(int)
    for r_ in np.unique(rb[rng <= 160]):
        ring = rb == r_
        a_ring, f_ring = az[ring], fr[ring]
        for i, j in zip(*np.where(ring)):
            d = np.abs((a_ring - az[i, j] + 180) % 360 - 180)
            ref[i, j] = np.median(f_ring[d <= 20])
    ratio = (fr + 0.002) / (ref + 0.002)
    bad = (rng > 150) | (ratio < 0.6) | (ratio > 1.7)
    print(f"radar distortions: {100 * bad[rng <= 150].mean():.1f}% of the area within 150 km "
          f"({100 * (ratio[rng <= 150] < 0.6).mean():.1f}% too little rain: blocked; {100 * (ratio[rng <= 150] > 1.7).mean():.1f}% too much: echoes)", flush=True)
    # bearings with the most blocking
    blk = [(a, (ratio[(np.abs(az - a) < 2.5) & (rng > 20) & (rng <= 150)] < 0.6).mean()) for a in range(0, 360, 5)]
    print("  most blocked bearings (deg from north: share of the ray): " +
          ", ".join(f"{a}: {100 * s:.0f}%" for a, s in sorted(blk, key=lambda e: -e[1])[:8]), flush=True)
    fig, axs = plt.subplots(1, 2, figsize=(12, 6))
    H, SEA = dl.terrain()
    for ax, (im, ttl, cm, vmin, vmax) in zip(axs, ((fr * 100, "how often it rained (% of rainy frames)", "Blues", 0, np.percentile(fr[rng <= 150] * 100, 99)),
                                                  (np.log2(np.where(rng <= 160, ratio, np.nan)), "vs same range, nearby bearings (log2): red = too much, blue = too little", "RdBu_r", -1.5, 1.5))):
        p = ax.imshow(np.where(rng <= 160, im, np.nan), cmap=cm, vmin=vmin, vmax=vmax)
        ax.contour(SEA, levels=[0.5], colors="k", linewidths=0.6); ax.contour(H, levels=[0.5], colors="g", linewidths=0.4)
        ax.set_title(ttl, fontsize=9); ax.set_xticks([]); ax.set_yticks([]); plt.colorbar(p, ax=ax, fraction=.046)
    plt.tight_layout(); plt.savefig(os.path.join(out, "radar_quality.png"), dpi=80); plt.close()
    np.savez_compressed(os.path.join(out, "radar_quality.npz"), ratio=ratio.astype(np.float32), bad=bad)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive-in", required=True); ap.add_argument("--stats", required=True)
    ap.add_argument("--out", default="lifecycle"); ap.add_argument("--wind"); ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    src = backfill.sources(argparse.Namespace(files=None, archive_in=args.archive_in))
    times = sorted(src)[:args.max_frames or None]
    have = set(times)
    print(f"{len(times)} frames, {times[0]} .. {times[-1]}", flush=True)
    F = backfill.Frames(src, declutter.Clutter(args.stats, (940, 940)))
    if args.wind and os.path.exists(args.wind):
        wind = pickle.load(open(args.wind, "rb"))[700]
    else:
        wind = em.nwp_wind(f"{times[0]:%Y-%m-%d}", f"{times[-1]:%Y-%m-%d}", 700)
        if args.wind:
            pickle.dump({700: wind}, open(args.wind, "wb"))

    bad = quality_map(times, F, args.out)
    Hh, SEA = dl.terrain()
    coast = np.where(SEA > 0.5, -ndimage.distance_transform_edt(SEA > 0.5), ndimage.distance_transform_edt(SEA <= 0.5)) * dl.DS * 0.595
    geo = np.select([coast < -20, coast < 0, (coast < 15) & (Hh < 0.2), Hh < 0.2, Hh < 0.5], [0, 1, 2, 3, 4], 5)
    gyy, gxx = np.gradient(ndimage.gaussian_filter(Hh, 1.5) * 1000, dl.DS * 595.0)

    rs = np.random.default_rng(1)
    origins = [t for t in times if t.minute % 10 == 0 and all(t + k * FIVE in have for k in range(-6, 13))]
    print(len(origins), "origins", flush=True)
    rows = {L: [] for L in LEADS}
    gy, gx = np.mgrid[100:840:6, 100:840:6]
    t1 = time.time()
    for k, t0 in enumerate(origins):
        past = [(t0 + j * FIVE, F.get(t0 + j * FIVE)[1]) for j in range(-6, 1)]
        f0 = past[-1][1]
        if (f0 >= m.RAIN_MM).mean() < backfill.WET_FRAC:
            continue
        futs = {L: F.get(t0 + timedelta(minutes=L))[1] for L in LEADS}
        cover = np.max([f for _, f in past] + list(futs.values()), 0) >= m.RAIN_MM
        sel = cover[gy, gx]
        if sel.sum() < 20:
            continue
        xs0, ys0 = gx[sel].astype(float), gy[sel].astype(float)
        if len(xs0) > PTS:
            pick = rs.choice(len(xs0), PTS, replace=False); xs0, ys0 = xs0[pick], ys0[pick]
        m._PAIR.clear()
        U, V, _, (cy, cx) = m.motion_field(past)
        nw = em.nwp_at(wind, t0)
        # classes of the rain at the start: each rain area's size and peak
        wet0 = f0 >= m.RAIN_MM
        lab, nl = ndimage.label(wet0)
        if nl:
            idx = np.arange(1, nl + 1)
            size = ndimage.sum(np.ones_like(f0), lab, idx) * KM2; peak = ndimage.maximum(f0, lab, idx)
            cls_of = np.digitize(size, SIZE_B) * (len(PEAK_B) + 1) + np.digitize(peak, PEAK_B)
            cls = np.where(lab > 0, np.concatenate([[0], cls_of])[lab], -1)
        else:
            cls = np.full(f0.shape, -1)
        ind = [(cls == c).astype(np.float32) for c in range(NCLS)]
        # wind push up the slope at each place (700 hPa wind at the radar area, m/s . slope)
        if nw is not None:
            rpx, rpy = n.to_px(32.007, 34.81456, 940, 940)
            u7, v7 = nw.at(np.array([rpx]), np.array([rpy]))
            ups = (u7[0] / 60 * 595) * gxx + (-v7[0] / 60 * 595) * (-gyy)
        else:
            ups = np.zeros_like(Hh)
        cxi = np.clip((xs0 / dl.DS).astype(int), 0, Hh.shape[1] - 1); cyi = np.clip((ys0 / dl.DS).astype(int), 0, Hh.shape[0] - 1)
        slope = np.digitize(ups[cyi, cxi], [-0.002, 0.002])
        g_here = geo[cyi, cxi] * 3 + slope
        bad_here = bad[cyi, cxi]
        x, y = xs0.copy(), ys0.copy()
        for minute in range(1, LEADS[-1] + 1):
            vx, vy = verify.sample_many(U, V, cy, cx, x, y); x, y = x - vx, y - vy
            if minute not in LEADS:
                continue
            R = verify.NB_R[minute]
            obs = verify.box_mean(futs[minute], xs0, ys0) >= m.RAIN_MM
            p = verify.box_mean(wet0.astype(float), x, y, R)
            fr = np.stack([verify.box_mean(a, x, y, R) for a in ind], 1)
            ok = ~np.isnan(p)
            rows[minute].append(np.column_stack([np.full(ok.sum(), t0.day % 2), bad_here[ok], obs[ok], p[ok], g_here[ok], fr[ok]]).astype(np.float32))
        if k % 50 == 0:
            print(f"  {k}/{len(origins)} origins ({time.time() - t1:.0f}s)", flush=True)

    lines = []
    P = lambda s: (print(s, flush=True), lines.append(s))
    P(f"\n{len(origins)} forecast times, {times[0]:%d/%m} .. {times[-1]:%d/%m}; learned on odd days, scored on even days and back")
    NG = len(GEO_NAMES) * 3
    def design(D, kind):
        p = D[:, 3:4]; g = np.eye(NG)[D[:, 4].astype(int)]; fr = D[:, 5:]
        cols = [np.ones((len(D), 1)), p, np.sqrt(p)]
        if kind in ("surv", "both"):
            cols.append(fr); cols.append(np.sqrt(fr))
        if kind in ("geo", "both"):
            cols.append(g[:, 1:]); cols.append(g[:, 1:] * p)
        return np.hstack(cols)

    def fit(X, y):
        b = np.zeros(X.shape[1])
        for _ in range(25):
            z = np.clip(X @ b, -30, 30); q = 1 / (1 + np.exp(-z)); W = q * (1 - q) + 1e-6
            b += np.linalg.solve(X.T @ (X * W[:, None]) + 1e-2 * np.eye(len(b)), X.T @ (y - q))
        return b

    def best_thr(q, y):
        best = (0, 0.5)
        for th in np.linspace(0.05, 0.8, 31):
            f_ = q >= th; csi = (f_ & y).sum() / max((f_ | y).sum(), 1)
            best = max(best, (csi, th))
        return best[1]

    kinds = ["base", "surv", "geo", "both"]
    res = {kd: {} for kd in kinds}
    for L in LEADS:
        D = np.concatenate(rows[L]) if rows[L] else np.zeros((0, 5 + NCLS))
        for kd in kinds:
            tot = {"clean": np.zeros(3), "all": np.zeros(3)}
            if kd == "base":
                # the site as it is: p >= NB_T, no learning
                st = {"clean": np.zeros(3), "all": np.zeros(3)}
                for nm, mk in (("clean", D[:, 1] == 0), ("all", np.ones(len(D), bool))):
                    y = D[mk, 2] > 0.5; f_ = D[mk, 3] >= verify.NB_T(L)
                    st[nm] += [(f_ & y).sum(), (~f_ & y).sum(), (f_ & ~y).sum()]
                res.setdefault("site", {})[L] = st
            for half in (0, 1):
                tr = (D[:, 0] == half) & (D[:, 1] == 0); te = D[:, 0] != half
                if tr.sum() < 1000:
                    continue
                sub = rs.choice(np.where(tr)[0], min(tr.sum(), 400000), replace=False)
                Xtr, ytr = design(D[sub], kd), D[sub, 2]
                b = fit(Xtr, ytr)
                th = best_thr(1 / (1 + np.exp(-np.clip(Xtr @ b, -30, 30))), ytr > 0.5)
                q = 1 / (1 + np.exp(-np.clip(design(D[te], kd) @ b, -30, 30)))
                for nm, mk in (("clean", D[te, 1] == 0), ("all", np.ones(te.sum(), bool))):
                    y = D[te][mk, 2] > 0.5; f_ = q[mk] >= th
                    tot[nm] += [(f_ & y).sum(), (~f_ & y).sum(), (f_ & ~y).sum()]
                if kd == "both" and half == 1 and L == 30:
                    nb = 3 + (2 * NCLS if kd in ("surv", "both") else 0)
                    gcoef = b[nb:nb + NG - 1]
                    P("  place effects at 30 min (log-odds vs 'sea >20 km, lee'; + = more rain than the carried rain says):")
                    for gi in range(1, NG):
                        P(f"    {GEO_NAMES[gi // 3]:<17} {SLOPE_NAMES[gi % 3]:<8} {gcoef[gi - 1]:+.2f}")
            res[kd][L] = tot
    csi = lambda c: 100 * c[0] / max(c.sum(), 1)
    pod = lambda c: 100 * c[0] / max(c[0] + c[1], 1)
    far = lambda c: 100 * c[2] / max(c[0] + c[2], 1)
    for nm, title in (("clean", "without the radar's distortions"), ("all", "everywhere")):
        P(f"\n=== success (CSI %), {title} ===")
        P("  method      " + "".join(f"{L:>8}" for L in LEADS) + "    mean")
        for kd in ["site"] + kinds:
            row = [csi(res[kd][L][nm]) for L in LEADS]
            P(f"  {kd:<10}  " + "".join(f"{v:8.1f}" for v in row) + f"  {np.mean(row):6.1f}")
        P("  rain caught / false alarms at 30 min: " + ", ".join(f"{kd} {pod(res[kd][30][nm]):.0f}/{far(res[kd][30][nm]):.0f}" for kd in ["site"] + kinds))
    P("\n(site = the area method exactly as on the site; base = the same input with its threshold re-learned; "
      "surv = + the size and peak of the rain areas it comes from; geo = + the place it reaches; both = all)")
    open(os.path.join(args.out, "report.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
