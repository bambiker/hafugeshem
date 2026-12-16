"""One-off: how well can the raw radar's rain amounts be corrected with the IMS composite (radars + rain gauges)?

The raw PPI shows ~3.5x less rain than the composite. The composite is ~11 minutes late, but the correction
changes slowly, so the correction for a raw frame at time t is learned from composites already published at t:
those whose 10 minutes ended at least 20 minutes before (the composite named c covers rain at about c-5 to c-10).

Methods (factor applied to the raw mm/h, clipped to 1..10):
  none      as the site shows it now
  global    one factor for the whole map: composite / raw summed where both saw rain in the last hour
  local15   a smooth map of that ratio (15 km), pulled towards the global factor where there was little rain
  local30   the same with 30 km
  class     rainfix.py without the map: a factor per raw strength class
  class_map rainfix.py as on the site: a factor per strength class times a smooth (~15 km) map
  qm, qm_map  quantile mapping (rainfix.learn_qm): keeps the composite's spread of strengths
  class_both, map_both   the same, learned only where both radars see rain (overstates weak rain)
  fixed     one factor for the whole month (fitted on the same month: a reference, not a fair method)

Each is checked against the composite of the same 10 minutes: typical error of the amount where both see rain,
whether the amount falls in the same strength class, the total, and the rain area.
"""
import argparse, os, time
from argparse import Namespace
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import numpy as np
from scipy.ndimage import gaussian_filter
import nowcast2 as m
import declutter
import imsdata
import backfill
import compare_composite as cc
import rainfix

TEN = timedelta(minutes=10)
SHIFT = (-4, 0)            # composite -> site grid (score_composite.py: ~2.4 km)
RAIN = 0.3                 # mm/h: the composite's lowest class (0.05 mm/10min)
HISTORY = 6                # composites (1 hour) for the correction
MIN_LAG = timedelta(minutes=20)
CLASSES = [(0.3, 1), (1, 4), (4, 12), (12, 1e9)]
PX_KM = 0.595


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppi", default="ppi"); ap.add_argument("--cache", default="compcache")
    ap.add_argument("--stats", default="statsdir")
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
    print(f"downloaded ({time.time() - t1:.0f}s)", flush=True)

    src = backfill.sources(Namespace(files=args.ppi, archive_in=None))
    F = backfill.Frames(src, declutter.Clutter(args.stats, (940, 940)))
    ri, ci, cok = cc.site_to_comp_index()

    def comp_site(t):
        c = cc.decode_comp(get_comp(t))
        f = np.where(cok, c[ri, ci], 0.0).astype(np.float32)
        return np.roll(np.roll(f, SHIFT[0], 0), SHIFT[1], 1)

    def raw_window(c):
        a, b = c - timedelta(minutes=10), c - timedelta(minutes=5)
        if a not in src or b not in src:
            return None
        return (F.get(a)[1] + F.get(b)[1]) / 2

    valid = cok & np.roll(np.roll(cok, SHIFT[0], 0), SHIFT[1], 1)
    yy, xx = np.mgrid[0:940, 0:940]
    rx, ry = cc.n.to_px(cc.LAT0, cc.LON0, 940, 940)
    dist = np.hypot(xx + 0.5 - rx, yy + 0.5 - ry) * PX_KM
    inside = valid & (dist <= 150)                    # where the raw radar is usable

    def sums(c, smooth):
        """What composite c teaches: raw and composite summed where both rain (+ their smooth maps)."""
        r = raw_window(c)
        if r is None:
            return None
        comp = comp_site(c)
        both = (r >= 0.1) & (comp >= RAIN) & inside
        if not both.any():
            return {"sr": 0.0, "sc": 0.0, "wet": bool((((r >= RAIN) | (comp >= RAIN)) & inside).any())}
        R, C = np.where(both, r, 0.0).astype(np.float32), np.where(both, comp, 0.0).astype(np.float32)
        out = {"sr": float(R.sum()), "sc": float(C.sum()), "wet": True}
        if smooth:
            out["s15"] = (gaussian_filter(R, 15 / PX_KM), gaussian_filter(C, 15 / PX_KM))
            out["s30"] = (gaussian_filter(R, 30 / PX_KM), gaussian_filter(C, 30 / PX_KM))
        return out

    # pass 1: the month-wide factor (reference only)
    t1 = time.time()
    tsr = tsc = 0.0
    wet = []
    for k, c in enumerate(sorted(comps)):
        v = sums(c, False)
        if v is None:
            continue
        tsr += v["sr"]; tsc += v["sc"]
        if v["wet"]:
            wet.append(c)
        if k % 1000 == 0:
            print(f"  pass 1: {k}/{len(comps)} ({time.time() - t1:.0f}s)", flush=True)
    fixed = tsc / max(1e-9, tsr)
    print(f"{len(wet)} composites with rain; month-wide factor {fixed:.2f}", flush=True)

    # pass 2: correct each rainy raw window with what was known then, compare with its composite
    METHODS = ["none", "global", "local15", "local30", "class", "class_map", "class_both", "map_both", "qm", "qm_map", "fixed"]
    pairs = {}
    st = {mth: defaultdict(float) for mth in METHODS}
    cls = {mth: np.zeros((len(CLASSES), 2)) for mth in METHODS}
    ring = {mth: defaultdict(lambda: np.zeros(2)) for mth in METHODS}
    RINGS = [(0, 50), (50, 100), (100, 150)]
    n_eval, cache, t1 = 0, {}, time.time()
    for k, c in enumerate(wet):
        past_t = [c - MIN_LAG - j * TEN for j in range(HISTORY)]
        for p in past_t:
            if p not in cache and p in comps:
                cache[p] = sums(p, True)
        for p in [p for p in cache if p < past_t[-1]]:
            del cache[p]
        for p in past_t:
            if p not in pairs and p in comps:
                rw = raw_window(p)
                pairs[p] = (rw, comp_site(p)) if rw is not None else None
        for p in [p for p in pairs if p < past_t[-1]]:
            del pairs[p]
        pp = [pairs[p] for p in past_t if pairs.get(p)]
        pw = [cache[p] for p in past_t if cache.get(p)]
        if not pw:
            continue
        sr, sc = sum(p["sr"] for p in pw), sum(p["sc"] for p in pw)
        g = float(np.clip(sc / sr, 1, 10)) if sr >= 50 else None     # too little rain lately: no correction
        r = raw_window(c); comp = comp_site(c)
        facs = {"none": 1.0, "fixed": fixed, "global": g if g else 1.0}
        for key, s_ in (("local15", "s15"), ("local30", "s30")):
            sm = [p[s_] for p in pw if s_ in p]
            if g is None or not sm:
                facs[key] = g if g else 1.0; continue
            R = sum(x[0] for x in sm); C = sum(x[1] for x in sm)
            a = 0.02 * len(pw)                         # pull towards the global factor where little rain
            facs[key] = np.clip((C + a * g) / (R + a), 1, 10)
        mod_c = rainfix.learn(pp, inside, local=False) if g else None
        mod_m = rainfix.learn(pp, inside, local=True) if g else None
        mod_cb = rainfix.learn(pp, inside, local=False, all_raw=False) if g else None
        mod_mb = rainfix.learn(pp, inside, local=True, all_raw=False) if g else None
        mod_q = rainfix.learn_qm(pp, inside, local=False) if g else None
        mod_qm = rainfix.learn_qm(pp, inside, local=True) if g else None
        n_eval += 1
        obs = (comp >= RAIN) & inside
        for mth in METHODS:
            mod = {"class": mod_c, "class_map": mod_m, "class_both": mod_cb, "map_both": mod_mb, "qm": mod_q, "qm_map": mod_qm}.get(mth, 0)
            cor = rainfix.apply(mod, r) if mod != 0 else r * facs[mth]
            fc = (cor >= RAIN) & inside
            both = fc & obs
            s = st[mth]
            s["hit"] += both.sum(); s["miss"] += (obs & ~fc).sum(); s["fa"] += (fc & ~obs).sum()
            lr = np.log10(cor[both] / comp[both])
            s["n"] += both.sum(); s["bias"] += lr.sum(); s["abs"] += np.abs(lr).sum()
            s["sum_cor"] += cor[fc].sum(); s["sum_comp"] += comp[obs].sum()
            for i, (lo, hi) in enumerate(CLASSES):
                mc = both & (comp >= lo) & (comp < hi)
                cls[mth][i] += [mc.sum(), (mc & (cor >= lo) & (cor < hi)).sum()]
            for q, (lo, hi) in enumerate(RINGS):
                mq = both & (dist >= lo) & (dist < hi)
                ring[mth][q] += [mq.sum(), np.abs(np.log10(cor[mq] / comp[mq])).sum()]
        if k % 300 == 0:
            print(f"  pass 2: {k}/{len(wet)} ({time.time() - t1:.0f}s)", flush=True)
    print(f"{n_eval} rainy 10-minute periods checked (within 150 km of the radar)\n")

    print("=== amounts where both see rain (composite = truth) ===")
    print("  method    typical factor off   bias (x)   total corrected/composite   rain area agreement   rain caught   false rain")
    for mth in METHODS:
        s = st[mth]
        print(f"  {mth:<9} {10 ** (s['abs'] / max(1, s['n'])):10.2f}x        {10 ** (s['bias'] / max(1, s['n'])):6.2f}"
              f"            {s['sum_cor'] / max(1e-9, s['sum_comp']):6.2f}                  "
              f"{100 * s['hit'] / max(1, s['hit'] + s['miss'] + s['fa']):5.1f}%            "
              f"{100 * s['hit'] / max(1, s['hit'] + s['miss']):5.1f}%      {100 * s['fa'] / max(1, s['hit'] + s['fa']):5.1f}%")
    print("\n=== same strength class as the composite (where both see rain) ===")
    print("  method    " + "".join(f"{f'{lo}-{hi if hi < 1e8 else ''}':>12}" for lo, hi in CLASSES))
    for mth in METHODS:
        print(f"  {mth:<9} " + "".join(f"{100 * b / max(1, a):11.1f}%" for a, b in cls[mth]))
    print("\n=== typical factor off, by distance from the radar ===")
    print("  method    " + "".join(f"{f'{lo}-{hi} km':>12}" for lo, hi in RINGS))
    for mth in METHODS:
        print(f"  {mth:<9} " + "".join(f"{10 ** (b / max(1, a)):11.2f}x" for a, b in (ring[mth][q] for q in range(len(RINGS)))))


if __name__ == "__main__":
    main()
