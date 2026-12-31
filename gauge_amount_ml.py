"""Study: do amounts calibrated to the rain gauges come closer to them than the amounts the site shows now?

Every 20 minutes, at every IMS station, 10, 30 and 60 minutes ahead: the amount shown now (six levels, corrected by the
composite as it was known then: gauge_check.Corrections), and calibrations fitted to the gauges. Every day is forecast by
networks that did not learn from it, and every calibration is judged on blocks of days AND stations it was not fitted on.
Score: the lab's overlap (sum of the smaller of forecast and measured / sum of the larger), no scaling. Prints totals only.
  python gauge_amount_ml.py --archive DIR [--archive DIR2] --composites ZIPDIR --from 2026-11-17 --to 2026-12-30"""
import argparse, os, time
from datetime import date, datetime, timedelta
from multiprocessing import Pool
import numpy as np
from scipy import ndimage
import gauge_check as gc, nowcast2 as m, dl
from verify import sample_many

five = timedelta(minutes=5)
LEADS, ORIGIN, GROUPS, WET, HEAVY = (10, 30, 60), 20, 4, .1 - 1e-6, .5 - 1e-6
QS = sorted({q for L in LEADS for q in (L - 10, L - 5) if q})
FEAT = ["shown", "c1", "c2", "m1", "m2", "m5", "m15", "wet15", "now", "p1", "p2", "q1", "q2", "q3", "q4", "q5", "factor", "km", "height"]
UP = {"shown", "c1", "c2", "m1", "m2", "p1", "p2"}          # more here never means less rain
NAMES = FEAT + ["lead", "gauge", "radar", "station", "day"]
I = {k: i for i, k in enumerate(NAMES)}
G = F = C = ST = TERR = NETS = None


def day(d):
    fixes, rows, start, later = gc.Corrections(F, C), [], datetime.combine(d, datetime.min.time()), {}
    xs = np.array([s["px"] for s in ST], float); ys = np.array([s["py"] for s in ST], float); n_ = len(ST)
    at_ = [np.clip(ys / dl.DS - .5, 0, 233.9), np.clip(xs / dl.DS - .5, 0, 233.9)]
    height = TERR[np.clip((ys / 4).astype(int), 0, 234), np.clip((xs / 4).astype(int), 0, 234)]; km = np.array([s["km"] for s in ST])
    pick = lambda f, x, y: f[np.clip(np.round(y).astype(int), 0, f.shape[0] - 1), np.clip(np.round(x).astype(int), 0, f.shape[1] - 1)]
    b3 = lambda f: ndimage.uniform_filter(f, 3, mode="nearest"); rains = lambda v: np.where(v >= m.RAIN_MM, v, 0)
    def radar_later(T):
        if T not in later:
            q = fixes.at(T); later[T] = sum(rains(pick(b3(fixes.frame(q, F[t])), xs, ys)) for t in (T - 2 * five, T - five)) / 12
        return later[T]
    for k in range(0, 1440, ORIGIN):
        t0 = start + timedelta(minutes=k)
        if not all(t0 - j * five in F for j in range(7)): continue
        T = [L for L in LEADS if t0 + timedelta(minutes=L - 10) in F and t0 + timedelta(minutes=L - 5) in F]
        g = {L: np.array([G.get(s["id"], {}).get(t0 + timedelta(minutes=L), np.nan) for s in ST]) for L in T}
        f0 = F[t0]
        if not T or all(np.isnan(v).all() for v in g.values()) or (f0.max() < .1 and all(np.nansum(v) == 0 for v in g.values())): continue
        U, V, _, (cy, cx) = m.motion_field([(t0 - j * five, F[t0 - j * five]) for j in range(6, -1, -1)])
        mdl, six = NETS.at(t0), NETS.amounts_at(t0)
        X = dl.features({l: F[t0 - timedelta(minutes=l)] for l in dl.AMOUNT_LAGS}, U, V, cy, cx, sample_many, QS, use_terrain=True, lags=dl.AMOUNT_LAGS)
        P = {q: np.array([ndimage.map_coordinates(c, at_, order=1) for c in (mdl.probs(x[[0, 1, 2, 5, 6, 7, 8, 9, 10]])[0], *dl.amount_probs(six, x))]) for q, x in X.items()}
        pos = {0: (xs, ys)}
        for q in range(1, max(QS) + 1):
            vx, vy = sample_many(U, V, cy, cx, *pos[q - 1]); pos[q] = (pos[q - 1][0] - vx, pos[q - 1][1] - vy)
        fix = fixes.at(t0); B, top = fixes.classes(fix, f0, six.classes_mm); raw3, cor3 = b3(f0), b3(fixes.frame(fix, f0))
        b9, b25 = (ndimage.uniform_filter(f0, z, mode="constant") for z in (9, 25)); w25 = ndimage.uniform_filter((f0 >= .1).astype(np.float32), 25, mode="constant")
        one = lambda q: rains(pick(cor3, *pos[0])) if q == 0 else np.array([gc.shown_mm(v, P[q][:, i], [mdl.thr[q]] + [six.thr[q]] * 5, B, top) for i, v in enumerate(pick(cor3, *pos[q]))])
        full = lambda v: np.full(n_, v, float)
        for L in T:
            a, b = L - 10, L - 5; pa = P[a][0] if a else (pick(raw3, xs, ys) >= .1) * 1.
            rows.append(np.c_[(one(a) + one(b)) / 12, pick(cor3, *pos[a]), pick(cor3, *pos[b]), pick(raw3, *pos[a]), pick(raw3, *pos[b]), pick(b9, *pos[b]), pick(b25, *pos[b]), pick(w25, *pos[b]),
                              pick(raw3, xs, ys), pa, P[b][0], P[b][1:].T, full(fix["g"] if fix else 1), km, height, full(L), g[L], radar_later(t0 + timedelta(minutes=L)), np.arange(n_), full(d.toordinal())].astype(np.float32))
    print(f"{d} done", flush=True)
    return np.concatenate(rows) if rows else np.zeros((0, len(NAMES)), np.float32)


def fit(X, y, tr, te, loss, w=None):
    from sklearn.ensemble import HistGradientBoostingRegressor as R, HistGradientBoostingClassifier as K
    kw = dict(learning_rate=.06, max_iter=150, max_leaf_nodes=12, min_samples_leaf=150, l2_regularization=5, random_state=0, monotonic_cst=[1 if c in UP else 0 for c in FEAT])
    Z = X[:, :len(FEAT)]
    if loss == "rain": return K(**kw).fit(Z[tr], y[tr] >= WET).predict_proba(Z[te])[:, 1]
    if loss == "mean": return R(loss="poisson", **kw).fit(Z[tr], y[tr]).predict(Z[te])
    return np.maximum(0, R(loss="quantile", quantile=loss, **kw).fit(Z[tr], y[tr]).predict(Z[te]))


def overlap(x, g): return 100 * np.minimum(x, g).sum() / max(1e-9, np.maximum(x, g).sum())
def score(a, b): return 100 * (a & b).sum() / max(1, (a | b).sum())
def best(p, ok, lims): return max(lims, key=lambda t: ok(p, t))


def report(L, X, V, g, db):
    st = X[:, I["station"]].astype(int); la, lo = np.array([s.get("lat", 32) for s in ST])[st], np.array([s.get("lon", 35) for s in ST])[st]; rad = X[:, I["radar"]].astype(float)
    jer = np.hypot((la - 31.78) * 111, (lo - 35.2) * 94) < 20; north, south = la >= 32.4, la < 31.5
    print(f"\n{L} MINUTES AHEAD: {len(X)} cases, wet {(g >= WET).sum()}, 3+ mm/h {(g >= HEAVY).sum()}, Jerusalem wet {(g[jer] >= WET).sum()}\n{'':34s}overlap  shown/measured | rain-dry  3+ mm/h | Jerusalem north south | by blocks of days            | against the radar later")
    for nm, x in V.items():
        print(f"{nm:34s}{overlap(x, g):6.1f}   x{x.sum() / g.sum():.2f}          | {score(x >= WET / 2, g >= WET):6.1f}  {score(x >= HEAVY, g >= HEAVY):6.1f}  | {overlap(x[jer], g[jer]):6.1f} {overlap(x[north], g[north]):6.1f} {overlap(x[south], g[south]):6.1f}   | "
              + " ".join(f"{overlap(x[db == b], g[db == b]):4.1f}" for b in range(5)) + f"     | {overlap(x, rad):5.1f} x{x.sum() / max(1e-9, rad.sum()):.2f}", flush=True)


def study(D):
    for L in LEADS:
        X = D[(D[:, I["lead"]] == L) & ~np.isnan(D[:, I["gauge"]])]
        X = X[(X[:, I["m15"]] > 0) | (X[:, I["p2"]] > .02) | (X[:, I["gauge"]] > 0) | (X[:, I["shown"]] > 0)]
        g = X[:, I["gauge"]].astype(float); now = X[:, I["shown"]].astype(float); dy = X[:, I["day"]]; days = np.unique(dy)
        w = np.array([g[dy == d].sum() for d in days]); cum = (np.cumsum(w) - w / 2) / max(1e-9, w.sum()); db = np.array([min(4, int(c * 5)) for c in cum])[np.searchsorted(days, dy)]
        sg = X[:, I["station"]].astype(int) % GROUPS; V = {"site now": now}
        for k in ("site x one factor", "site's rain-dry, gauge amounts", "gauges: rain-dry and amounts", "gauges: straight to the score", "same, the site's rain-dry", "average of it and the site"): V[k] = np.zeros(len(X))
        for b in range(5):
            for q in range(GROUPS):
                tr, te = (db != b) & (sg != q), (db == b) & (sg == q)
                if not te.any() or now[tr].sum() <= 0: continue
                V["site x one factor"][te] = now[te] * best(now[tr], lambda p, t: overlap(p * t, g[tr]), np.geomspace(.5, 3, 40))
                wet = tr & (g >= WET); say = tr & (now > 0)
                a = fit(X, g, wet, te, "mean")                                    # how much, when it does rain
                V["site's rain-dry, gauge amounts"][te] = np.where(now[te] > 0, fit(X, g, say, te, "mean"), 0)
                v = next(v for j in range(1, 5) if (g[v := tr & (db == (b + j) % 5)] >= WET).any()); t2 = tr & ~v
                p2 = fit(X, g, t2, v, "rain"); lim = best(p2, lambda p, t: score(p >= t, g[v] >= WET), np.linspace(.1, .7, 31))
                V["gauges: rain-dry and amounts"][te] = np.where(fit(X, g, tr, te, "rain") >= lim, a, 0)
                # the amount that gives the best overlap J is the one passed 1/(1+J) of the time
                J = max(.1, overlap(now[tr], g[tr]) / 100); z = fit(X, g, tr, te, 1 / (1 + J)); z = np.where(z >= .02, z, 0)
                V["gauges: straight to the score"][te] = z
                zs = fit(X, g, say, te, 1 / (1 + J)); V["same, the site's rain-dry"][te] = np.where(now[te] > 0, np.maximum(zs, .02), 0)
                V["average of it and the site"][te] = (V["same, the site's rain-dry"][te] + now[te]) / 2
        report(L, X, V, g, db)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--archive", action="append"); ap.add_argument("--composites"); ap.add_argument("--from", dest="d0"); ap.add_argument("--to", dest="d1")
    ap.add_argument("--origin", type=int, default=ORIGIN); ap.add_argument("--fake", action="store_true", help="test without the gauge API"); a = ap.parse_args()
    ORIGIN = a.origin; d0, d1 = date.fromisoformat(a.d0), date.fromisoformat(a.d1); here = os.path.dirname(os.path.abspath(__file__))
    F, C, NETS = gc.Frames(a.archive), gc.Composites(a.composites), gc.Networks(os.path.join(here, "model")); TERR = np.load(os.path.join(here, "model", "terrain.npz"))["height"]
    C.zips = dict(C.zips); zipdir = a.composites
    days = [d0 + timedelta(days=k) for k in range((d1 - d0).days + 1)]; days = [d for d in days if any(t.date() == d for t in F.path)]
    if a.fake:
        rg = np.random.default_rng(0); ST = [{"id": i, "px": rg.uniform(380, 560), "py": rg.uniform(300, 640), "km": rg.uniform(5, 140)} for i in range(60)]; G = {i: {} for i in range(60)}
        for s in ST: s["lat"], s["lon"] = 33.3 - (s["py"] - 300) / 110, 34.3 + (s["px"] - 380) / 120
        for t in F.path:
            if t.date() in days and t.minute % 10 == 0 and t - five in F and t - 2 * five in F:
                f = (F[t - five] + F[t - 2 * five]) / 2
                for s in ST: G[s["id"]][t] = np.floor(gc.at(f, s["px"], s["py"]) * 4 / 6 * rg.gamma(4, .25) * 10 + .3) / 10
    else:
        tok = os.environ["IMS_API_TOKEN"].strip()
        for tr in range(8):                        # the API answers on and off
            ST = gc.stations(tok)
            if ST: break
            print("  no station list; again in 3 minutes", flush=True); time.sleep(180)
        if not ST: raise SystemExit("the gauge API does not answer")
        G = gc.gauge_series(ST, tok, d0, d1)
        if sum(1 for v in G.values() if v) < gc.MIN_ANSWERED * len(ST): raise SystemExit("too few stations answered")
    def init():                                    # zip files can't be shared between processes
        global C
        C = gc.Composites(zipdir)
    t1 = time.time()
    with Pool(min(4, os.cpu_count() or 1), init) as p: D = np.concatenate(p.map(day, days, chunksize=1))
    print(f"table {D.shape} ({time.time() - t1:.0f}s)", flush=True); study(D)
