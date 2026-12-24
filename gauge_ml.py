"""Study: can rain amounts be corrected better than now by learning from the rain gauges when to multiply by how much?

For every 10 minutes and every IMS station: what the radar showed there and around it, what the correction the site
uses now (rainfix, learned from the composite) gives, the newest composite that was already out (LATE minutes old),
distance from the radar, height, hour.
"fair": the composite already contains the gauges, so for every station it is hidden within HIDE_KM of the stations of
its test group, and only what is left around is used. "older scans": rain needs minutes to fall, light rain more than
heavy, and it drifts on the way; so the scans of up to 25 minutes before, at the station itself and moved with the rain. The truth is the gauge. Every method is judged on days AND stations it was
not fitted on (blocks of days x groups of stations). Prints totals only: no raw gauge data leaves the run.
  python gauge_ml.py --archive DIR [--archive DIR2] --composites ZIPDIR --from 2026-11-17 --to 2026-12-17"""
import argparse, os, time
from datetime import date, datetime, timedelta
from multiprocessing import Pool
import numpy as np
from scipy.ndimage import uniform_filter, gaussian_filter
import gauge_check as gc, nowcast2 as m, rainfix
from gauge_corrected import valid_area, LATE, ten
from verify import sample_many

HIDE_KM, GROUPS = 20, 4
LAGS = (0, 5, 10, 15, 20, 25, 30)                # minutes before the end of the gauge's 10 minutes
HIDE = None                                    # per group of stations: where the composite may be seen

G = F = C = IDX = INSIDE = ST = TERR = None
STEP = 1                                       # 1: every 10 minutes (tests: fewer)
NAMES = ["raw", "raw_max", "raw5", "raw15", "wet15", "change", "map", "map5", "factor", "comp_old", "comp_old15", "ratio15",
         "km", "height", "hour_s", "hour_c", "gauge", "comp_now", "station", "day", "hour",
         "map_f", "map5_f", "factor_f", "comp_f", "ratio_f"] + [f"fix{l}" for l in LAGS] + [f"mov{l}" for l in LAGS]
I = {k: i for i, k in enumerate(NAMES)}
RADAR = ["raw", "raw_max", "raw5", "raw15", "wet15", "change"]
OLD = ["fix15", "fix20", "fix25", "mov15", "mov20", "mov25"]
SETS = {                                       # what each learned version may look at
    "ML radar only": RADAR,
    "ML radar, older scans": RADAR + OLD,
    "ML radar, older scans, km+height": RADAR + OLD + ["km", "height"],
    "ML +composite": RADAR + ["map", "map5", "factor", "comp_old", "comp_old15", "ratio15"],
    "ML +composite, fair": RADAR + ["map_f", "map5_f", "factor_f", "comp_f", "ratio_f"],
    "ML +composite, fair, older scans": RADAR + ["map_f", "map5_f", "factor_f", "comp_f", "ratio_f"] + OLD}
UP = {"raw", "raw5", "map", "comp_old", "map_f"}        # more here can never mean less rain


def day(d):
    comp, rows, start = {}, [], datetime.combine(d, datetime.min.time())
    xi = np.array([int(round(s["px"])) for s in ST]); yi = np.array([int(round(s["py"])) for s in ST])
    def on_site(c):
        if c not in comp:
            for k in [k for k in comp if k < c - timedelta(hours=2)]: del comp[k]
            z, name = C.zips[c]; comp[c] = rainfix.comp_on_site(z.read(name), IDX)
        return comp[c]
    full_ = lambda v: np.full(len(ST), v, float)
    box = lambda f, k: uniform_filter(f, k, mode="constant")[yi, xi]
    for k in range(1, 145, STEP):
        T = start + k * ten; a, b = rainfix.window(T)
        if a not in F or b not in F or T not in C: continue
        g = np.array([G.get(s["id"], {}).get(T, np.nan) for s in ST])
        if np.isnan(g).all(): continue
        use = [c for c in (T - timedelta(minutes=LATE) - j * ten for j in range(rainfix.HISTORY))
               if c in C and all(t in F for t in rainfix.window(c))]
        fa, fb = F[a], F[b]; r = (fa + fb) / 2; model = None
        if use and r.max() > 0:
            model = rainfix.learn_qm([((F[rainfix.window(c)[0]] + F[rainfix.window(c)[1]]) / 2, on_site(c)) for c in use], INSIDE)
        mp = (rainfix.apply(model, fa, m.RAIN_MM) + rainfix.apply(model, fb, m.RAIN_MM)) / 2
        co = on_site(use[0]) if use else np.zeros_like(r)
        ro = (F[rainfix.window(use[0])[0]] + F[rainfix.window(use[0])[1]]) / 2 if use else np.zeros_like(r)
        ra3 = box(r, 3); c15, r15 = box(co, 25), box(ro, 25); h = (k * 10 - 5) / 60
        # the same with the composite hidden around the tested stations
        fair = np.zeros((len(ST), 5)); gid = np.arange(len(ST)) % GROUPS
        if use and r.max() > 0:
            pairs = [((F[rainfix.window(c)[0]] + F[rainfix.window(c)[1]]) / 2, on_site(c)) for c in use]
            for q in range(GROUPS):
                see = HIDE[q]; mf = rainfix.learn_qm(pairs, INSIDE & see); s_ = gid == q
                mq = (rainfix.apply(mf, fa, m.RAIN_MM) + rainfix.apply(mf, fb, m.RAIN_MM)) / 2
                sm = lambda f: gaussian_filter(f[::4, ::4].astype(np.float32), 25 / .595 / 4)[yi // 4, xi // 4]
                w_ = sm(see * 1.) + 1e-3; cf, rf = sm(co * see) / w_, sm(ro * see) / w_
                fair[s_] = np.c_[box(mq, 3), box(mq, 9), full_(mf["g"] if mf else 0), cf, np.clip((cf + .05) / (rf + .05), .1, 30)][s_]
        # older scans, at the station and where that rain was then (moved with the rain)
        fx = np.full((len(ST), len(LAGS)), np.nan); mv = fx.copy()
        if r.max() > 0 and all(T - timedelta(minutes=l) in F for l in LAGS):
            U, V, _, (cy, cx) = m.motion_field([(T - timedelta(minutes=l), F[T - timedelta(minutes=l)]) for l in LAGS[::-1]])
            x, y = np.array([s["px"] for s in ST], float), np.array([s["py"] for s in ST], float)
            for q in range(LAGS[-1] + 1):
                if q in LAGS:
                    f = uniform_filter(F[T - timedelta(minutes=q)], 3, mode="constant"); j = LAGS.index(q); h_, w2 = f.shape
                    fx[:, j] = f[yi, xi]; mv[:, j] = f[np.clip(np.round(y).astype(int), 0, h_ - 1), np.clip(np.round(x).astype(int), 0, w2 - 1)]
                vx, vy = sample_many(U, V, cy, cx, x, y); x, y = x - vx, y - vy
        now = np.array([C.mm10(T, s["crow"], s["ccol"]) for s in ST])
        n_ = len(ST); full = full_
        rows.append(np.c_[ra3, np.maximum(box(fa, 3), box(fb, 3)), box(r, 9), box(r, 25), box((r >= .1).astype(np.float32), 25), box(fb, 3) - box(fa, 3),
                          box(mp, 3), box(mp, 9), full(model["g"] if model else 0), box(co, 3), c15, np.clip((c15 + .1) / (r15 + .1), .1, 30),
                          [s["km"] for s in ST], TERR[yi // 4, xi // 4], full(np.sin(h * np.pi / 12)), full(np.cos(h * np.pi / 12)),
                          g, now, np.arange(n_), full(d.toordinal()), full((k - 1) // 6), fair, fx, mv].astype(np.float32))
    return np.concatenate(rows) if rows else np.zeros((0, len(NAMES)), np.float32)


def fit_predict(X, Y, tr, te, cols):
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    mono = [1 if c in UP else 0 for c in cols]; ix = [I[c] for c in cols]
    return H(loss="poisson", learning_rate=.05, max_iter=250, max_leaf_nodes=15, min_samples_leaf=150, l2_regularization=5,
             monotonic_cst=mono, random_state=0).fit(X[tr][:, ix], Y[tr]).predict(X[te][:, ix])


def best_limit(p, wet, lims):
    def s(t): q = p >= t; h = (q & wet).sum(); return h / max(1, (q | wet).sum())
    return max(lims, key=s)


def lag_table(D, g):
    """The radar's mean at each time before the gauge's 10 minutes ended: where it peaks is how long the rain took."""
    ok = ~np.isnan(D[:, I["fix0"]]); km = D[:, I["km"]]
    print("\nradar mean by minutes before the end of the gauge's 10 minutes (100 = the highest); middle of the window = 5")
    print(f"{'':44s}" + "".join(f"{l:5d}" for l in LAGS) + "   center")
    for nm, lo, hi in (("light 0.1-0.2 mm", .05, .25), ("medium 0.3-0.9", .25, .95), ("heavy 1+", .95, 99)):
        for kn, a, b in (("0-60 km", 0, 60), ("60-100 km", 60, 100), ("100-150 km", 100, 151)):
            s = ok & (g >= lo) & (g < hi) & (km >= a) & (km < b)
            if s.sum() < 50: continue
            for how in ("fix", "mov"):
                v = np.array([np.log1p(D[s, I[f"{how}{l}"]] * 5).mean() for l in LAGS]); j = int(v.argmax()); c = float(LAGS[j])
                if 0 < j < len(LAGS) - 1: q = v[j - 1] - 2 * v[j] + v[j + 1]; c += 2.5 * (v[j - 1] - v[j + 1]) / q if q else 0
                print(f"{nm:17s}{kn:11s}{'at place' if how == 'fix' else 'moved':9s}n={s.sum():<5d}" + "".join(f"{100 * x / v.max():5.0f}" for x in v) + f"   {c:5.1f}")


def study(D):
    D = D[~np.isnan(D[:, I["gauge"]])]
    near = (D[:, I["raw15"]] > 0) | (D[:, I["comp_old15"]] > 0) | (D[:, I["comp_now"]] > 0) | (D[:, I["gauge"]] > 0)
    # where nothing at all is around, every method says 0; keep those out (they are all right and tell nothing)
    print(f"{len(D)} station windows, {near.sum()} with rain around, gauge wet {(D[:, I['gauge']] >= .1 - 1e-6).sum()}"); D = D[near]
    g = D[:, I["gauge"]].astype(float); wet = g >= .1 - 1e-6; raw = D[:, I["raw"]] / 6.; days = np.unique(D[:, I["day"]])
    w = np.array([g[D[:, I["day"]] == d].sum() for d in days]); cum = (np.cumsum(w) - w / 2) / w.sum()
    dblock = dict(zip(days, np.minimum(4, (cum * 5).astype(int))))                       # 5 runs of days with equal rain
    db = np.array([dblock[d] for d in D[:, I["day"]]]); sg = D[:, I["station"]].astype(int) % GROUPS
    lag_table(D, g)
    P = {k: np.full(len(D), np.nan) for k in ["one factor", "power law"] + list(SETS)}; lim = {k: np.zeros(len(D)) for k in P}
    LIM = np.round(np.arange(.01, .2, .01), 3)
    t0 = time.time()
    for b in range(5):
        for q in range(GROUPS):
            tr, te = (db != b) & (sg != q), (db == b) & (sg == q)
            if not te.any(): continue
            P["one factor"][te] = raw[te] * g[tr].sum() / raw[tr].sum()
            best = None
            for e in np.arange(.4, 1.21, .1):                  # mm = a * raw^e, the total kept
                a = g[tr].sum() / (raw[tr] ** e * (raw[tr] > 0)).sum(); er = np.abs(a * raw[tr] ** e * (raw[tr] > 0) - g[tr]).mean() + ((a * raw[tr] ** e * (raw[tr] > 0) - g[tr]) ** 2).mean()
                if best is None or er < best[0]: best = (er, a, e)
            P["power law"][te] = best[1] * raw[te] ** best[2] * (raw[te] > 0)
            for nm, cols in SETS.items():
                P[nm][te] = fit_predict(D, g, tr, te, cols)
            # the "it rains" limit of each learned version: from other days' predictions of a model that has not seen them
            v = next(v for j in range(1, 5) if (v := tr & (db == (b + j) % 5)).any()); t2 = tr & ~v
            for nm, cols in SETS.items():
                lim[nm][te] = best_limit(fit_predict(D, g, t2, v, cols), wet[v], LIM)
        print(f"  block {b + 1}/5 ({time.time() - t0:.0f}s)", flush=True)
    M = {"raw radar": raw, "site now (composite, ~20 min old)": D[:, I["map"]] / 6., "site now, fair": D[:, I["map_f"]] / 6., **P, "newest composite as is": D[:, I["comp_old"]] / 6.,
         "composite of these 10 min*": D[:, I["comp_now"]].astype(float)}
    RAINLIM = {"site now, fair": .2 / 6, "raw radar": .1 / 6, "site now (composite, ~20 min old)": .2 / 6, "one factor": None, "power law": None,
               "newest composite as is": .05, "composite of these 10 min*": .05}
    key = D[:, I["station"]] * 1e6 + D[:, I["day"]] % 10000 * 100 + D[:, I["hour"]]; _, inv = np.unique(key, return_inverse=True)
    hs = lambda v: np.bincount(inv, v); gh = hs(g)
    print("\nmethod                              total | 10 min: MAE  RMSE  corr | hour: MAE  RMSE  corr | rain or not: caught false score | hour >=2mm score, >=5mm")
    for nm, p in M.items():
        L = RAINLIM.get(nm, 0) if nm in RAINLIM else None
        say = p >= (lim[nm] if nm in lim and nm.startswith("ML") else (.1 / 6 if L is None else L) - 1e-6) if nm not in ("one factor", "power law") else raw >= .1 / 6 - 1e-6
        ph = hs(p); h_, mi, fa = (say & wet).sum(), (~say & wet).sum(), (say & ~wet).sum()
        c = lambda t: 100 * ((ph >= t) & (gh >= t)).sum() / max(1, ((ph >= t) | (gh >= t)).sum())
        print(f"{nm:36s} x{p.sum() / g.sum():.2f} | {np.abs(p - g).mean():.4f} {np.sqrt(((p - g) ** 2).mean()):.3f} {np.corrcoef(p, g)[0, 1]:.3f} | "
              f"{np.abs(ph - gh).mean():.3f} {np.sqrt(((ph - gh) ** 2).mean()):.3f} {np.corrcoef(ph, gh)[0, 1]:.3f} | {100 * h_ / (h_ + mi):.0f} {100 * fa / max(1, h_ + fa):.0f} {100 * h_ / (h_ + mi + fa):.1f} | {c(2):.0f} {c(5):.0f}")
    show = ["raw radar", "site now, fair", "ML radar only", "ML radar, older scans, km+height", "ML +composite, fair", "ML +composite, fair, older scans"]
    print("\nshown / measured by group (1 = right):  n | " + " | ".join(show))
    def grp(t, s):
        if g[s].sum() > 20: print(f"{t:26s} {s.sum():7d} | " + "  ".join(f"{M[k][s].sum() / g[s].sum():5.2f}" for k in show))
    r = D[:, I["raw"]]; km = D[:, I["km"]]; hr = D[:, I["hour"]]; ht = D[:, I["height"]]
    for lo, hi in ((0, .05), (.05, .3), (.3, 1), (1, 3), (3, 8), (8, 999)): grp(f"radar {lo}-{hi} mm/h", (r >= lo) & (r < hi))
    for lo, hi in ((0, 30), (30, 60), (60, 90), (90, 120), (120, 151)): grp(f"{lo}-{hi} km", (km >= lo) & (km < hi))
    for lo, hi in ((0, 6), (6, 12), (12, 18), (18, 24)): grp(f"hour {lo}-{hi}", (hr >= lo) & (hr < hi))
    for lo, hi in ((-500, 0), (0, 200), (200, 500), (500, 2000)): grp(f"height {lo}-{hi} m", (ht >= lo) & (ht < hi))
    print("\nhour MAE in each block of days:"); hb = np.zeros(inv.max() + 1, int); hb[inv] = db
    for k in show: print(f"{k:36s}", " ".join(f"{np.abs(hs(M[k]) - gh)[hb == b].mean():.3f}" for b in range(5)))
    print("* not available live: it comes out later, and the IMS already adjusts it with gauges, so it is not an independent check")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--archive", action="append"); ap.add_argument("--composites")
    ap.add_argument("--from", dest="d0"); ap.add_argument("--to", dest="d1"); ap.add_argument("--step", type=int, default=1); ap.add_argument("--fake", action="store_true", help="test without the gauge API")
    a = ap.parse_args(); STEP = a.step; d0, d1 = date.fromisoformat(a.d0), date.fromisoformat(a.d1)
    F = gc.Frames(a.archive); C = gc.Composites(a.composites); C.zips = dict(C.zips); IDX, INSIDE = valid_area()
    TERR = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "terrain.npz"))["height"]
    class Mem:
        def __init__(s, b): s.b = b
        def read(s, name): return s.b
    C.zips = {t: (Mem(z.read(nm)), nm) for t, (z, nm) in C.zips.items() if d0 - timedelta(days=1) <= t.date() <= d1 + timedelta(days=1)}
    def hidden():
        yy, xx = np.mgrid[0:INSIDE.shape[0], 0:INSIDE.shape[1]]; H = [np.ones(INSIDE.shape, bool) for _ in range(GROUPS)]
        for i, s in enumerate(ST): H[i % GROUPS] &= np.hypot(xx - s["px"], yy - s["py"]) * rainfix.PX_KM > HIDE_KM
        return H
    days = [d0 + timedelta(days=k) for k in range((d1 - d0).days + 1)]
    if a.fake:
        rg = np.random.default_rng(0); ST = []; G = {}
        for i in range(60):
            la, lo = rg.uniform(31, 33), rg.uniform(34.7, 35.5); x, y = gc.cc.aed(la, lo); px, py = gc.n.to_px(la, lo, gc.cc.SIZE, gc.cc.SIZE)
            ST.append({"id": i, "km": float(np.hypot(x, y)) / 1000, "px": float(px), "py": float(py), "crow": int((gc.cc.HALF - y) // gc.cc.RES), "ccol": int((x + gc.cc.HALF) // gc.cc.RES)})
        G = {s["id"]: {} for s in ST}
        for t in sorted(C.zips):
            if (t.hour * 6 + t.minute // 10 - 1) % STEP: continue
            for s in ST: G[s["id"]][t] = np.floor(C.mm10(t, s["crow"], s["ccol"]) * rg.gamma(4, .25) * 10 + .3) / 10
    else:
        tok = os.environ["IMS_API_TOKEN"].strip()
        for tr in range(8):                        # the API answers on and off
            ST = gc.stations(tok)
            if ST: break
            print("  no station list; again in 3 minutes", flush=True); time.sleep(180)
        if not ST: raise SystemExit("the gauge API does not answer")
        G = gc.gauge_series(ST, tok, d0, d1)
        if sum(1 for v in G.values() if v) < gc.MIN_ANSWERED * len(ST): raise SystemExit("too few stations answered")
    HIDE = hidden(); print("composite left to see per group:", [f"{100 * (h & INSIDE).sum() / INSIDE.sum():.0f}%" for h in HIDE])
    t1 = time.time()
    with Pool(min(4, os.cpu_count() or 1)) as p: D = np.concatenate(p.map(day, days, chunksize=1))
    print(f"table {D.shape} ({time.time() - t1:.0f}s)", flush=True); os.environ["OMP_NUM_THREADS"] = "4"; study(D)
