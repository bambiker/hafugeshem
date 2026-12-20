"""One-off: why does the IMS composite show more rain than the gauges? Prints totals only (no raw gauge data).
  python gauge_diag.py --composites ZIPDIR --from 2026-12-02 --to 2026-12-07"""
import argparse, os
from datetime import date, datetime, timedelta
import numpy as np
import gauge_check as gc, compare_composite as cc

ap = argparse.ArgumentParser(); ap.add_argument("--composites"); ap.add_argument("--from", dest="d0"); ap.add_argument("--to", dest="d1")
a = ap.parse_args()
tok = os.environ["IMS_API_TOKEN"].strip()
d0, d1 = date.fromisoformat(a.d0), date.fromisoformat(a.d1)
st = gc.stations(tok); G = gc.gauge_series(st, tok, d0, d1); C = gc.Composites(a.composites)
times = sorted(t for t in C.zips if d0 <= t.date() <= d1)
print(f"{len(st)} stations, {len(times)} composites", flush=True)
VARIANTS = {"old (nearest colour)": lambda b: cc.decode_comp_nearest(b), "path, class middle": lambda b: cc.decode_comp(b),
            "path, class lower bound": lambda b: cc.decode_comp(b, cc.CLS_MM10)}
vt = {}
for nm, f in VARIANTS.items():
    gs = xs = 0.0; xs_w = gs_w = 0.0; pairs = []
    for T in times[::2]:
        z, name = C.zips[T]; c = f(z.read(name)) / 6.0
        for s in st:
            g = G.get(s["id"], {}).get(T)
            if g is None: continue
            x = float(c[s["crow"], s["ccol"]]); gs += g; xs += x; pairs.append((g, x))
    P = np.array(pairs); both = (P[:, 0] >= 0.1) & (P[:, 1] > 0)
    print(f"{nm:26s}: composite/gauge x{xs / gs:.2f}; where both wet x{P[both, 1].sum() / P[both, 0].sum():.2f}; "
          f"correlation {np.corrcoef(P[:, 0], P[:, 1])[0, 1]:.3f}", flush=True)
    edges = [0, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 99]
    print("   by composite amount: " + " | ".join(f"{lo}-{hi}: n {((P[:, 1] >= lo) & (P[:, 1] < hi)).sum()} gauge {P[(P[:, 1] >= lo) & (P[:, 1] < hi), 0].mean() if ((P[:, 1] >= lo) & (P[:, 1] < hi)).any() else 0:.2f}"
                                       for lo, hi in zip(edges[1:-1], edges[2:])), flush=True)
cache = {}
def comp(t):
    if t not in cache:
        if len(cache) > 30: cache.clear()
        z, name = C.zips[t]; cache[t] = cc.decode_comp(z.read(name)) / 6.0
    return cache[t]
rows = []        # station index, gauge, comp point, comp 3x3, comp at T-10, T+10
for T in times:
    c = comp(T); cm = comp(T - timedelta(minutes=10)) if T - timedelta(minutes=10) in C.zips else None
    cp = comp(T + timedelta(minutes=10)) if T + timedelta(minutes=10) in C.zips else None
    for i, s in enumerate(st):
        g = G.get(s["id"], {}).get(T)
        if g is None: continue
        r, k = s["crow"], s["ccol"]
        pt = float(c[r, k]); m3 = float(c[max(0, r - 1):r + 2, max(0, k - 1):k + 2].mean())
        rows.append((i, g, pt, m3, float(cm[r, k]) if cm is not None else np.nan, float(cp[r, k]) if cp is not None else np.nan))
A = np.array(rows); I = A[:, 0].astype(int); g, pt, m3, prev, nxt = A[:, 1], A[:, 2], A[:, 3], A[:, 4], A[:, 5]
print(f"pairs {len(A)}; gauge total {g.sum():.1f} mm; composite point {pt.sum():.1f}, 3x3 {m3.sum():.1f}")
print(f"ratio over ALL pairs: point x{pt.sum() / g.sum():.2f}, 3x3 x{m3.sum() / g.sum():.2f}")
both = (g >= 0.1) & (pt > 0)
print(f"ratio where both wet: x{pt[both].sum() / g[both].sum():.2f}  ({both.sum()} pairs)")
print(f"composite rain where the gauge was dry: {pt[(g < 0.1)].sum():.1f} mm; gauge rain where composite dry: {g[pt == 0].sum():.1f} mm")
ok = ~np.isnan(prev) & ~np.isnan(nxt)
for nm, x in (("T-10", prev), ("T", pt), ("T+10", nxt)):
    print(f"time shift {nm}: correlation with the gauge {np.corrcoef(x[ok], g[ok])[0, 1]:.3f}")
print("\nby composite class (mm/10min lower bound): pairs, mean gauge mm, gauge share >= 0.1")
for v in sorted(set(np.round(pt, 3))):
    sel = np.isclose(pt, v)
    if sel.sum() >= 20:
        print(f"  {v:6.2f}: {sel.sum():6d}  gauge mean {g[sel].mean():6.3f}  wet {100 * (g[sel] >= 0.1).mean():5.1f}%")
print("\nby gauge amount: mean composite")
for lo, hi in ((0, 0.05), (0.1, 0.2), (0.2, 0.5), (0.5, 1), (1, 2), (2, 5), (5, 99)):
    sel = (g >= lo) & (g < hi)
    if sel.sum(): print(f"  gauge {lo}-{hi}: {sel.sum():6d} pairs, composite mean {pt[sel].mean():.3f}")
print("\nper station (total mm): gauge, composite, ratio, km from radar")
tot = [(st[i]["name"], g[I == i].sum(), pt[I == i].sum(), st[i]["km"]) for i in range(len(st))]
tot = [t for t in tot if t[2] > 1]
rat = np.array([t[2] / max(t[1], 0.1) for t in tot])
print(f"stations with rain {len(tot)}; median ratio x{np.median(rat):.2f}; ratio>3: {(rat > 3).sum()}; gauge total < 1 mm: {sum(t[1] < 1 for t in tot)}")
for t in sorted(tot, key=lambda t: -t[2] / max(t[1], 0.1))[:12]:
    print(f"  {t[0]:28s} gauge {t[1]:6.1f}  composite {t[2]:6.1f}  x{t[2] / max(t[1], 0.1):5.1f}  {t[3]:5.1f} km")
good = [t for t in tot if t[1] >= 1]
print(f"without stations whose gauge shows < 1 mm: x{sum(t[2] for t in good) / sum(t[1] for t in good):.2f}")
