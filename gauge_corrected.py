"""One-off: the radar after the amount correction (as the site's map shows it), and lower "it rains" limits, against
the IMS rain gauges. Prints totals only (no raw gauge data).
The correction is learned as in the live build: from the last hour of composites that were already out by then
(LATE minutes after the scans), never from the 10 minutes being checked.
  python gauge_corrected.py --archive DIR [--archive DIR2] --composites ZIPDIR --from 2026-12-01 --to 2026-12-17"""
import argparse, os, time
from datetime import date, datetime, timedelta
from multiprocessing import Pool
import numpy as np
from scipy import ndimage
import gauge_check as gc, compare_composite as cc, nowcast2 as m, dl, rainfix
from verify import sample_many

LATE = 20                                     # minutes: the newest composite usable for the window ending at T is T-LATE
five, ten = timedelta(minutes=5), timedelta(minutes=10)
RAW_T, COR_T = (0.05, 0.1, 0.15, 0.2, 0.3), (0.2, 0.3, 0.45, 0.6, 1.0)
LEADS, ADV_T, P_F = (10, 30, 60), (0.05, 0.1, 0.2), (0.4, 0.6, 0.8, 1.0)
HOURS = (0, 24)                               # part of the day to check (tests)
G = F = C = IDX = INSIDE = MDL = ST = None


def valid_area():
    idx = cc.site_to_comp_index(); shape = idx[2].shape; sh = rainfix.SHIFT
    ok = idx[2] & np.roll(np.roll(idx[2], sh[0], 0), sh[1], 1)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]; rx, ry = cc.n.to_px(cc.LAT0, cc.LON0, shape[1], shape[0])
    return idx, ok & (np.hypot(xx + 0.5 - rx, yy + 0.5 - ry) * rainfix.PX_KM <= 150)


def day(d):
    t1 = time.time(); N, S, comp = {}, {}, {}
    def add(key, pred, wet):
        N.setdefault(key, np.zeros(4, int)); N[key] += gc.cont(bool(pred), bool(wet))
    def amount(key, x, g):
        S.setdefault(key, np.zeros(2)); S[key] += (x, g)
    def on_site(c):
        if c not in comp:
            for k in [k for k in comp if k < c - timedelta(hours=2)]: del comp[k]
            z, name = C.zips[c]; comp[c] = rainfix.comp_on_site(z.read(name), IDX)
        return comp[c]
    start = datetime.combine(d, datetime.min.time()); hour = {}; corrected = 0
    for k in range(HOURS[0] * 6 + 1, HOURS[1] * 6 + 1):
        T = start + k * ten; a, b = rainfix.window(T)
        if a not in F or b not in F or T not in C: continue
        use = [c for c in (T - timedelta(minutes=LATE) - j * ten for j in range(rainfix.HISTORY))
               if c in C and all(t in F for t in rainfix.window(c))]
        model = None
        if use and max((F[a] >= 0.1).mean(), (F[b] >= 0.1).mean()) > 0:
            pairs = [((F[rainfix.window(c)[0]] + F[rainfix.window(c)[1]]) / 2, on_site(c)) for c in use]
            model = rainfix.learn_qm(pairs, INSIDE)
        corrected += model is not None
        V = {"raw": (F[a], F[b])}
        V["map"] = tuple(rainfix.apply(model, f, m.RAIN_MM) for f in V["raw"])      # as on the site: dry (<0.2) stays dry
        V["all"] = tuple(rainfix.apply(model, f, 0.1) for f in V["raw"])            # the faintest echoes corrected too
        for i, s in enumerate(ST):
            g = G.get(s["id"], {}).get(T)
            if g is None: continue
            wet = g >= gc.GAUGE_MM
            for nm, thr in (("raw", RAW_T), ("map", (0.2,)), ("all", COR_T)):
                x, y = (gc.at(f, s["px"], s["py"]) for f in V[nm])
                for t in thr: add((nm, t), max(x, y) >= t - 1e-6, wet)
                mm = (x + y) / 12; amount(nm, mm, g)
                hour.setdefault((i, (T - timedelta(minutes=1)).hour), {}).setdefault(nm, []).append((mm, g))
            c10 = C.mm10(T, s["crow"], s["ccol"]); add(("composite", 0.3), c10 >= cc.RAIN / 6, wet); amount("composite", c10, g)
            hour[(i, (T - timedelta(minutes=1)).hour)].setdefault("composite", []).append((c10, g))
    for v in hour.values():
        for nm, l in v.items():
            if len(l) == 6: add(("hour " + nm, 0.1), sum(x for x, _ in l) >= 0.1, sum(g for _, g in l) >= 0.1 - 1e-6)
    xs = np.array([s["px"] for s in ST]); ys = np.array([s["py"] for s in ST])
    cxp = np.clip(xs / dl.DS - 0.5, 0, 233.9); cyp = np.clip(ys / dl.DS - 0.5, 0, 233.9)
    for k in range(HOURS[0] * 60, HOURS[1] * 60, 30):
        t0 = start + timedelta(minutes=k)
        if not all(t0 - j * five in F for j in range(7)): continue
        U, V_, _, (cy, cx) = m.motion_field([(t0 - j * five, F[t0 - j * five]) for j in range(6, -1, -1)])
        P = {L: MDL.probs(x)[0] for L, x in dl.features({l: F[t0 - timedelta(minutes=l)] for l in dl.LAGS}, U, V_, cy, cx, sample_many,
             sorted({q for L in LEADS for q in (L - 10, L - 5) if q}), use_terrain=MDL.terrain).items()}
        P = {q: ndimage.map_coordinates(p, [cyp, cxp], order=1) for q, p in P.items()}
        pos = {0: (xs, ys)}
        for q in range(1, 56):
            vx, vy = sample_many(U, V_, cy, cx, *pos[q - 1]); pos[q] = (pos[q - 1][0] - vx, pos[q - 1][1] - vy)
        for L in LEADS:
            for i, s in enumerate(ST):
                g = G.get(s["id"], {}).get(t0 + timedelta(minutes=L))
                if g is None: continue
                wet = g >= gc.GAUGE_MM; r = max(gc.at(F[t0], pos[q][0][i], pos[q][1][i]) for q in (L - 10, L - 5))
                p = max(P[q][i] for q in (L - 10, L - 5) if q in P)
                for t in ADV_T: add((f"moved {L}", t), r >= t - 1e-6, wet)
                for f in P_F: add((f"learned {L}", f), p >= f * MDL.thr[L - 5], wet)
    print(f"{d}: corrected {corrected} of the windows ({time.time() - t1:.0f}s)", flush=True)
    return N, S


def report(res):
    N, S = {}, {}
    for n_, s_ in res:
        for k, v in n_.items(): N[k] = N.get(k, 0) + v
        for k, v in s_.items(): S[k] = S.get(k, 0) + v
    print("\nmethod        limit | caught  false  score | hits misses false-alarms")
    for (nm, t), c in N.items():
        h, mi, fa = c[:3]
        print(f"{nm:14s} {t:5.2f} | {100 * h / max(1, h + mi):5.1f}  {100 * fa / max(1, h + fa):5.1f}  {100 * h / max(1, h + mi + fa):5.1f} | {h} {mi} {fa}")
    for nm, (x, g) in S.items(): print(f"amount {nm:10s}: x{x / max(g, 0.1):.2f} of the gauges ({x:.0f} / {g:.0f} mm)")


def run(days):
    with Pool(min(4, os.cpu_count() or 1)) as p: report(p.map(day, days, chunksize=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--archive", action="append"); ap.add_argument("--composites")
    ap.add_argument("--from", dest="d0"); ap.add_argument("--to", dest="d1"); a = ap.parse_args()
    d0, d1 = date.fromisoformat(a.d0), date.fromisoformat(a.d1); tok = os.environ["IMS_API_TOKEN"].strip()
    ST = gc.stations(tok); G = gc.gauge_series(ST, tok, d0, d1)
    if sum(1 for v in G.values() if v) < gc.MIN_ANSWERED * len(ST): raise SystemExit("too few stations answered")
    F = gc.Frames(a.archive); C = gc.Composites(a.composites); C.zips = dict(C.zips); MDL = dl.Model(); IDX, INSIDE = valid_area()
    # one zip handle can't be shared between processes: read the pictures now
    class Mem:
        def __init__(s, b): s.b = b
        def read(s, name): return s.b
    C.zips = {t: (Mem(z.read(nm)), nm) for t, (z, nm) in C.zips.items()}
    run([d0 + timedelta(days=k) for k in range((d1 - d0).days + 1)])
