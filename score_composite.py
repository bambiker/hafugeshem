"""One-off: score the site's forecasts against the IMS composite (radars + rain gauges) instead of the raw radar.

Step 1, timing and position: the composite file named c holds the rain of 10 minutes; which raw scan (c-10 ..
c+10) does it match best, and does it line up better when moved by a few pixels? The best match decides which
composite stands for the rain at a given moment ("truth" at time T = composite c with c + offset = T).

Step 2, scoring: the forecasts made from the raw frames exactly as the site does (moved radar, the area
method, persistence, and the main forecast = moved radar up to SHORT_LEAD minutes, the area method after),
scored on the same points and times against two truths: the raw radar (as the site does) and the composite.
The learned model is left out: it was trained on this month, so it would be scored on rain it has seen.
"""
import argparse, os, time
from argparse import Namespace
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import numpy as np
import nowcast2 as m
import declutter
import imsdata
import verify
import backfill
import compare_composite as cc

FIVE = timedelta(minutes=5)
LEADS = verify.LEADS
SHORT_LEAD = 10
KEYS = [("main", "main forecast"), ("adv", "moved radar only"), ("nb", "area method"), ("per", "persistence")]
REGIONS = [("all", "all points"), ("near", "within 100 km of the radar")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppi", default="ppi"); ap.add_argument("--cache", default="compcache")
    ap.add_argument("--stats", default="statsdir")
    ap.add_argument("--max-origins", type=int, default=0)
    args = ap.parse_args()

    comps, _, _ = cc.comp_listing()
    ppis = imsdata.listing()
    os.makedirs(args.cache, exist_ok=True)

    def get_comp(t):
        p = os.path.join(args.cache, comps[t])
        if not (os.path.exists(p) and os.path.getsize(p) > 0):
            open(p, "wb").write(imsdata._curl(cc.COMP + comps[t]))
        return open(p, "rb").read()

    t1 = time.time()
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get_comp, sorted(comps)))
        list(ex.map(lambda nm: imsdata.fetch(nm, args.ppi), sorted(ppis.values())))
    print(f"downloaded {len(comps)} composite and {len(ppis)} raw files ({time.time() - t1:.0f}s)", flush=True)

    src = backfill.sources(Namespace(files=args.ppi, archive_in=None))
    F = backfill.Frames(src, declutter.Clutter(args.stats, (940, 940)))
    ri, ci, cok = cc.site_to_comp_index()
    RAIN = m.RAIN_MM

    def comp_site(t):
        c = cc.decode_comp(get_comp(t))
        return np.where(cok, c[ri, ci], 0.0).astype(np.float32)

    # which raw frames and composites have rain
    t1 = time.time()
    raw_wet, comp_wet = {}, {}
    for k, t in enumerate(sorted(src)):
        try:
            raw_wet[t] = (F.get(t)[1] >= RAIN).mean() > backfill.WET_FRAC
        except Exception as e:
            print("unreadable", t, e); src.pop(t)
        if k % 1000 == 0:
            print(f"  scanned {k}/{len(src)} raw ({time.time() - t1:.0f}s)", flush=True)
    comp_cache = {}                       # rainy composites as 1-byte class numbers (0 = dry)
    VALS = np.concatenate([[0.0], cc.CLS_MM10 * 6.0]).astype(np.float32)
    for t in sorted(comps):
        f = comp_site(t)
        comp_wet[t] = (f >= RAIN).mean() > backfill.WET_FRAC
        if comp_wet[t]:
            comp_cache[t] = np.searchsorted(VALS, f).astype(np.uint8)
    print(f"{sum(raw_wet.values())} raw frames and {sum(comp_wet.values())} composites with rain", flush=True)

    # ---- step 1: timing and position ----
    shifts = [(dy, dx) for dy in range(-6, 7, 2) for dx in range(-6, 7, 2)]
    OFFS = (-10, -5, 0, 5, 10)
    hits = {d: defaultdict(lambda: np.zeros(3)) for d in OFFS}
    sample = [t for t in sorted(comp_cache) if all((t + timedelta(minutes=d)) in src for d in OFFS)][::3][:500]
    for t in sample:
        C = VALS[comp_cache[t]] >= RAIN
        for d in OFFS:
            R = F.get(t + timedelta(minutes=d))[1] >= RAIN
            for sh in shifts:
                Cs = np.roll(np.roll(C, sh[0], 0), sh[1], 1)
                h = (R & Cs).sum()
                hits[d][sh] += [h, R.sum() - h, Cs.sum() - h]
    agree = lambda v: 100 * v[0] / max(1, v.sum())
    print(f"\n=== timing and position ({len(sample)} composites with rain) ===")
    print("  raw scan at        agreement as is   best move (rows, cols)   agreement moved")
    best = None
    for d in OFFS:
        b = max(shifts, key=lambda s: agree(hits[d][s]))
        print(f"  file time {d:+3d} min      {agree(hits[d][(0, 0)]):5.1f}%            {str(b):>10}             {agree(hits[d][b]):5.1f}%")
        if best is None or agree(hits[d][b]) > best[2]:
            best = (d, b, agree(hits[d][b]))
    d_best, sh_best = best[0], best[1]
    if agree(hits[d_best][sh_best]) - agree(hits[d_best][(0, 0)]) < 2:
        sh_best = (0, 0)
    print(f"  -> the composite named c stands for the rain at c{d_best:+d} min, moved by {sh_best} site pixels\n", flush=True)

    def truth_comp(T):
        c = T - timedelta(minutes=d_best)
        if c not in comps:
            return None
        f = VALS[comp_cache[c]] if c in comp_cache else np.zeros((940, 940), np.float32)
        return np.roll(np.roll(f, sh_best[0], 0), sh_best[1], 1)

    # ---- step 2: scoring ----
    wet_any = sorted([t for t, w in raw_wet.items() if w] + [t + timedelta(minutes=d_best) for t, w in comp_wet.items() if w])
    import bisect
    def near_rain(t):
        i = bisect.bisect_left(wet_any, t - timedelta(minutes=60))
        return i < len(wet_any) and wet_any[i] <= t + timedelta(minutes=60)
    origins = [t for t in sorted(src) if all((t - j * FIVE) in src for j in range(7)) and near_rain(t)]
    if args.max_origins:
        origins = origins[::max(1, len(origins) // args.max_origins)]
    print(f"{len(origins)} forecast times to score", flush=True)

    gy, gx = np.mgrid[100:840:6, 100:840:6]
    rx, ry = cc.n.to_px(cc.LAT0, cc.LON0, 940, 940)
    counts = {tr: {rg: {k: verify.zero() for k, _ in KEYS} for rg, _ in REGIONS} for tr in ("raw", "comp")}
    n_done, t1 = 0, time.time()
    for oi, t0 in enumerate(origins):
        past = [(t0 - (6 - j) * FIVE, F.get(t0 - (6 - j) * FIVE)[1]) for j in range(7)]
        targets = {L: t0 + timedelta(minutes=L) for L in LEADS}
        truths = {}
        for L, T in targets.items():
            c = truth_comp(T)
            if c is not None and T in src:
                truths[L] = {"comp": c, "raw": F.get(T)[1]}
        if not truths:
            continue
        cover = np.max([f for _, f in past] + [v for tr in truths.values() for v in tr.values()], 0) >= RAIN
        sel = cover[gy, gx] & cok[gy, gx]
        if not sel.any():
            continue
        xs0, ys0 = gx[sel].astype(float), gy[sel].astype(float)
        near = np.hypot(xs0 - rx, ys0 - ry) * 0.595 <= 100
        U, V, _, (cy, cx) = m.motion_field(past)
        f0 = past[-1][1]; wet0 = (f0 >= RAIN).astype(float)
        xs, ys = xs0.copy(), ys0.copy()
        per = verify.box_mean(f0, xs0, ys0) >= RAIN
        for minute in range(1, LEADS[-1] + 1):
            vx, vy = verify.sample_many(U, V, cy, cx, xs, ys)
            xs, ys = xs - vx, ys - vy
            if minute not in truths:
                continue
            k = LEADS.index(minute)
            adv_v = verify.box_mean(f0, xs, ys)
            nb_v = verify.box_mean(wet0, xs, ys, verify.NB_R[minute])
            ok_fc = ~np.isnan(adv_v) & ~np.isnan(nb_v)
            fc = {"adv": adv_v >= RAIN, "nb": nb_v >= verify.NB_T(minute), "per": per}
            fc["main"] = fc["adv"] if minute <= SHORT_LEAD else fc["nb"]
            for tr, frame in truths[minute].items():
                obs_v = verify.box_mean(frame, xs0, ys0)
                ok = ok_fc & ~np.isnan(obs_v)
                o = obs_v >= RAIN
                for rg, msk in (("all", ok), ("near", ok & near)):
                    for key, _ in KEYS:
                        f_ = fc[key]
                        c = counts[tr][rg][key][k]
                        c[0] += int((o & f_ & msk).sum()); c[1] += int((o & ~f_ & msk).sum()); c[2] += int((~o & f_ & msk).sum())
        n_done += 1
        if oi % 500 == 0:
            print(f"  {oi}/{len(origins)} ({time.time() - t1:.0f}s)", flush=True)
    print(f"{n_done} forecasts scored ({time.time() - t1:.0f}s)\n")

    csi = lambda c: 100 * c[0] / sum(c) if sum(c) else float("nan")
    pod = lambda c: 100 * c[0] / (c[0] + c[1]) if c[0] + c[1] else float("nan")
    far = lambda c: 100 * c[2] / (c[0] + c[2]) if c[0] + c[2] else float("nan")
    lead_ix = [i for i in range(len(LEADS)) if sum(counts["comp"]["all"]["main"][i])]
    for rg, rname in REGIONS:
        print(f"=== success (CSI), {rname}: truth = raw radar | truth = composite ===")
        print("  lead  " + "".join(f"{name[:16]:>17}" for _, name in KEYS) + "   |" + "".join(f"{name[:16]:>17}" for _, name in KEYS))
        for i in lead_ix:
            row = "".join(f"{csi(counts['raw'][rg][k][i]):17.1f}" for k, _ in KEYS)
            row2 = "".join(f"{csi(counts['comp'][rg][k][i]):17.1f}" for k, _ in KEYS)
            print(f"  {LEADS[i]:>4}  {row}   |{row2}")
        print(f"  main forecast, rain caught / false alarms:")
        for i in lead_ix:
            a, b = counts["raw"][rg]["main"][i], counts["comp"][rg]["main"][i]
            print(f"  {LEADS[i]:>4}   raw truth {pod(a):5.1f}% / {far(a):5.1f}%    composite truth {pod(b):5.1f}% / {far(b):5.1f}%"
                  f"    rain points: raw {a[0] + a[1]}, composite {b[0] + b[1]}")
        print()


if __name__ == "__main__":
    main()
