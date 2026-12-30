"""Study: does calibrating to the rain gauges make the FORECAST right more often, or only the amounts?

From an origin every ORIGIN minutes, at every IMS station, LEADS minutes ahead: rain or dry in the 10 minutes ending
then, by the moved radar and the learned model as they are, with only their limit chosen again for the gauges, and with
a small model fitted to the gauges on top (the calibration: strength, surroundings, distance, height). Each is judged
twice: against the gauges, and against the raw radar that came later, as in the site's own accuracy chart.
Every day is forecast by a network that was not trained on it (model/folds), and every calibration is judged on days
and stations it was not fitted on. Prints totals only.
--train FILE: fit the calibration on all the days, for every 10 minutes ahead, and save it (calib.py), with its result
by distance, height and strength on days and stations it was not fitted on.
--frozen FILE: judge a saved calibration and the site's network (model/dl.npz) on days neither has seen.
--drizzle: when the site says dry, how often do the gauges get rain, by how close the chance was to the limit?
--regions: does it hold where there are no gauges? Each region is judged by a calibration that saw none of its stations.
  python gauge_forecast_ml.py --archive DIR [--archive DIR2] --from 2026-11-17 --to 2026-12-17"""
import argparse, glob, json, os, time
from datetime import date, datetime, timedelta
from multiprocessing import Pool
import numpy as np
from scipy import ndimage
import gauge_check as gc, nowcast2 as m, dl
from verify import sample_many

five = timedelta(minutes=5)
LEADS, ORIGIN, GROUPS, WET = (10, 30, 60), 20, 4, .1 - 1e-6
G = F = ST = TERR = FOLDS = None
QS = sorted({q for L in LEADS for q in (L - 10, L - 5) if q})
MOVED = ["m1", "m2", "m5", "m15", "wet15", "now"]
NET = ["p1", "p2", "q1", "q2", "r2"]
NAMES = MOVED + NET + ["km", "height", "lead", "gauge", "radar", "thr", "station", "day", "minute"]
I = {k: i for i, k in enumerate(NAMES)}


def day(d):
    rows, start = [], datetime.combine(d, datetime.min.time())
    xs = np.array([s["px"] for s in ST], float); ys = np.array([s["py"] for s in ST], float); n_ = len(ST)
    cx_ = np.clip(xs / dl.DS - .5, 0, 233.9); cy_ = np.clip(ys / dl.DS - .5, 0, 233.9)
    height = TERR[np.clip((ys / 4).astype(int), 0, 234), np.clip((xs / 4).astype(int), 0, 234)]; km = np.array([s["km"] for s in ST])
    pick = lambda f, x, y: f[np.clip(np.round(y).astype(int), 0, f.shape[0] - 1), np.clip(np.round(x).astype(int), 0, f.shape[1] - 1)]
    for k in range(0, 1440, ORIGIN):
        t0 = start + timedelta(minutes=k)
        if not all(t0 - j * five in F for j in range(7)): continue
        targets = [L for L in LEADS if t0 + timedelta(minutes=L - 10) in F and t0 + timedelta(minutes=L - 5) in F]
        g = {L: np.array([G.get(s["id"], {}).get(t0 + timedelta(minutes=L), np.nan) for s in ST]) for L in targets}
        if not targets or all(np.isnan(v).all() for v in g.values()): continue
        f0 = F[t0]
        if f0.max() < .1 and all(np.nansum(v) == 0 for v in g.values()): continue
        mdl = min(FOLDS, key=lambda x: min(abs(t0 - h) for h in x[0]))[1]
        U, V, _, (cy, cx) = m.motion_field([(t0 - j * five, F[t0 - j * five]) for j in range(6, -1, -1)])
        X = dl.features({l: F[t0 - timedelta(minutes=l)] for l in dl.LAGS}, U, V, cy, cx, sample_many, QS, use_terrain=mdl.terrain)
        P = {q: [ndimage.map_coordinates(c, [cy_, cx_], order=1) for c in mdl.probs(X[q])] for q in QS}
        pos = {0: (xs, ys)}
        for q in range(1, max(QS) + 1):
            vx, vy = sample_many(U, V, cy, cx, *pos[q - 1]); pos[q] = (pos[q - 1][0] - vx, pos[q - 1][1] - vy)
        b3, b9, b25 = (ndimage.uniform_filter(f0, z, mode="constant") for z in (3, 9, 25)); w25 = ndimage.uniform_filter((f0 >= .1).astype(np.float32), 25, mode="constant")
        for L in targets:
            a, b = L - 10, L - 5; pa = P[a] if a else [pick(b3, xs, ys) >= thr for thr in (.1, 2, 6)]
            fut = np.maximum(pick(ndimage.uniform_filter(F[t0 + a * five / 5], 3), xs, ys), pick(ndimage.uniform_filter(F[t0 + b * five / 5], 3), xs, ys))
            full = lambda v: np.full(n_, v, float)
            rows.append(np.c_[pick(b3, *pos[a]), pick(b3, *pos[b]), pick(b9, *pos[b]), pick(b25, *pos[b]), pick(w25, *pos[b]), pick(b3, xs, ys),
                              pa[0], P[b][0], pa[1], P[b][1], P[b][2], km, height, full(L), g[L], fut, full(mdl.thr[b]), np.arange(n_), full(d.toordinal()), full(k)].astype(np.float32))
    print(f"{d} done", flush=True)
    return np.concatenate(rows) if rows else np.zeros((0, len(NAMES)), np.float32)


def model(loss, cols):
    from sklearn.ensemble import HistGradientBoostingRegressor as R, HistGradientBoostingClassifier as K
    kw = dict(learning_rate=.05, max_iter=200, max_leaf_nodes=12, min_samples_leaf=150, l2_regularization=5, random_state=0,
              monotonic_cst=[1 if c in ("m1", "m2", "p1", "p2", "q2") else 0 for c in cols])
    return K(**kw) if loss == "rain" else R(loss="poisson", **kw)


COLS = NET + MOVED + ["km", "height"]


def cases(D, L):
    X = D[(D[:, I["lead"]] == L) & ~np.isnan(D[:, I["gauge"]])]
    X = X[(X[:, I["m15"]] > 0) | (X[:, I["p2"]] > .02) | (X[:, I["gauge"]] > 0) | (X[:, I["radar"]] > 0)]
    site = np.maximum(X[:, I["p1"]], X[:, I["p2"]]) >= X[:, I["thr"]]
    return X, X[:, I["gauge"]] >= WET, site


def compare(L, X, wet, site, cal, mm):
    """One lead: the site's forecast against the calibrated one, all together and by group."""
    g = X[:, I["gauge"]].astype(float); radar = X[:, I["radar"]] >= .1 - 1e-6; now = np.maximum(X[:, I["m1"]], X[:, I["m2"]])
    ln = lambda s_, k: f"{100 * (s_[k] & wet[k]).sum() / max(1, wet[k].sum()):5.1f} {100 * (s_[k] & ~wet[k]).sum() / max(1, s_[k].sum()):5.1f} {sc(s_[k], wet[k]):5.1f}"
    al = np.ones(len(X), bool)
    print(f"\n{L} MINUTES AHEAD: {len(X)} cases, gauge wet {wet.sum()}; amount shown / measured x{mm.sum() / max(.1, g.sum()):.2f}; vs radar: site {sc(site, radar):.1f}, calibrated {sc(cal, radar):.1f}\n"
          f"{'caught false score':26s} {'site now':>18s}   {'calibrated':>18s}   wet cases\n{'all':26s} {ln(site, al):>18s}   {ln(cal, al):>18s}")
    km, h = X[:, I["km"]], X[:, I["height"]]
    G_ = [(f"{a}-{b} km", (km >= a) & (km < b)) for a, b in ((0, 60), (60, 100), (100, 151))] + [(f"{a}-{b} m high", (h >= a) & (h < b)) for a, b in ((-500, 200), (200, 500), (500, 2000))]
    G_ += [(f"radar brings {a}-{b} mm/h", (now >= a) & (now < b)) for a, b in ((0, .1), (.1, .5), (.5, 2), (2, 999))]
    for d in np.unique(X[:, I["day"]]) if len(np.unique(X[:, I["day"]])) <= 8 else []: G_.append((date.fromordinal(int(d)).isoformat(), X[:, I["day"]] == d))
    for nm, k in G_:
        if wet[k].sum() >= 30: print(f"{nm:26s} {ln(site, k):>18s}   {ln(cal, k):>18s}   {wet[k].sum()}")


def train(D, path):
    import calib
    out = {}; ix = [I[c] for c in COLS]
    for L in LEADS:
        X, wet, site = cases(D, L); g = X[:, I["gauge"]].astype(float); dy = X[:, I["day"]]; days = np.unique(dy)
        w = np.array([wet[dy == d].sum() for d in days]); cum = (np.cumsum(w) - w / 2) / max(1, w.sum())
        db = np.array([min(4, int(c * 5)) for c in cum])[np.searchsorted(days, dy)]; sg = X[:, I["station"]].astype(int) % GROUPS
        p, a = np.zeros(len(X)), np.zeros(len(X))
        for b in range(5):
            for q in range(GROUPS):
                tr, te = (db != b) & (sg != q), (db == b) & (sg == q)
                if te.any(): p[te] = fit(X, g, tr, te, COLS, "rain"); a[te] = fit(X, g, tr, te, COLS, "mm")
        say = np.zeros(len(X), bool)                        # the limit for each block of days comes from the other blocks
        for b in range(5): say[db == b] = p[db == b] >= best(p[db != b], wet[db != b])
        compare(L, X, wet, site, say, a)
        k, e = model("rain", COLS).fit(X[:, ix], wet), model("mm", COLS).fit(X[:, ix], g)
        out[L] = {"rain": calib.pack(k), "mm": calib.pack(e), "limit": float(best(p, wet))}
        d1 = np.abs(calib.run(out[L]["rain"], X[:, ix], True) - k.predict_proba(X[:, ix])[:, 1]).max(); d2 = np.abs(calib.run(out[L]["mm"], X[:, ix], False) - e.predict(X[:, ix])).max()
        print(f"limit {out[L]['limit']:.3f}; numpy against scikit-learn: {d1:.1e} {d2:.1e}", flush=True)
    ds = np.unique(D[:, I["day"]]); f_ = lambda v: date.fromordinal(int(v)).isoformat()
    calib.save(path, out, {"cols": COLS, "from": f_(ds[0]), "to": f_(ds[-1]), "made": f"{datetime.utcnow():%Y-%m-%d %H:%M} UTC"}); print("saved", os.path.getsize(path), "bytes")


def frozen(D, path):
    import calib
    c = calib.Calib(path); print("calibration", {k: c.info[k] for k in ("from", "to", "made")})
    for L in LEADS:
        X, wet, site = cases(D, L)
        if wet.sum() < 30: print(f"\n{L} minutes: too little rain ({wet.sum()} wet)"); continue
        Z = X[:, [I[k] for k in c.cols]]; compare(L, X, wet, site, c.chance(L, Z) >= c.limit[L], c.amount(L, Z))


def fit(X, Y, tr, te, cols, loss):
    ix = [I[c] for c in cols]
    if loss == "rain": return model(loss, cols).fit(X[tr][:, ix], Y[tr] >= WET).predict_proba(X[te][:, ix])[:, 1]
    return model(loss, cols).fit(X[tr][:, ix], Y[tr]).predict(X[te][:, ix])


def sc(say, wet): return 100 * (say & wet).sum() / max(1, (say | wet).sum())


def best(p, wet):
    lims = np.unique(np.quantile(p[p > 0], np.linspace(.02, .995, 80))) if (p > 0).any() else [1.]
    return max(lims, key=lambda t: sc(p >= t, wet))


def drizzle(D):
    """The site says dry: how often was it wet at the gauge, by the largest chance / limit and by rain on the radar nearby."""
    D = D[~np.isnan(D[:, I["gauge"]])]
    r = np.maximum(D[:, I["p1"]], D[:, I["p2"]]) / D[:, I["thr"]]; r0 = np.where(D[:, I["lead"]] == 10, np.where(D[:, I["p1"]] > .5, 1, D[:, I["p2"]] / D[:, I["thr"]]), r)
    wet = D[:, I["gauge"]] >= WET; near = D[:, I["m15"]] > 0; B = [0, .02, .05, .1, .15, .2, .3, .4, .5, .65, .8, 1]
    def table(name, r, wet, near):
        dry = r < 1; print(f"\n{name}: {len(r)} cases, site dry {dry.sum()}, of them wet {wet[dry].sum()} ({100 * wet[dry].mean():.1f}%)\nchance/limit   share of dry  wet %   | no rain within ~5 km: share, wet % | rain near: share, wet %")
        for a, b in zip(B, B[1:]):
            c = [dry & (r >= a) & (r < b) & k for k in (np.ones(len(r), bool), ~near, near)]
            print(f"{a:4.2f}-{b:4.2f}      " + " | ".join(f"{100 * k.sum() / dry.sum():6.1f} {100 * wet[k].mean() if k.any() else float('nan'):6.1f}" for k in c))
        for t in (.1, .15, .2, .3, .4, .5):
            for nm, k in (("chance", dry & (r >= t)), ("chance or rain near", dry & ((r >= t) | near))):
                o = dry & ~k; print(f"  maybe drizzle from {t:.2f} ({nm}): said {100 * k.sum() / dry.sum():.1f}% of dry, wet then {100 * wet[k].mean():.1f}%; plain dry: wet {100 * wet[o].mean():.2f}%, rain still missed {100 * (o & wet).sum() / max(1, wet.sum()):.1f}% (was {100 * (dry & wet).sum() / max(1, wet.sum()):.1f}%)")
    for L in (10, 30, 60):
        k = D[:, I["lead"]] == L; table(f"{L} MINUTES AHEAD", r0[k], wet[k], near[k])
    key = (D[:, I["day"]].astype(np.int64) * 1440 + D[:, I["minute"]].astype(np.int64)) * 1000 + D[:, I["station"]].astype(np.int64)
    _, inv, n_ = np.unique(key, return_inverse=True, return_counts=True); R = np.zeros(len(n_)); np.maximum.at(R, inv, r0)
    W, N = np.zeros(len(n_), bool), np.zeros(len(n_), bool); np.logical_or.at(W, inv, wet); np.logical_or.at(N, inv, near); f = n_ == len(LEADS)
    table("ANY TIME IN THE COMING HOUR", R[f], W[f], N[f])


REGIONS = ("north", "south", "coast and lowland", "hills and Jordan valley")


def region(lat, lon): return 0 if lat >= 32.4 else 1 if lat < 31.5 else 2 if lon < 35.0 else 3


def regions(D):
    """Calibrations that never saw the day they are judged on, nor: the station / anything in its region. Scores also with
    every station weighted by how alone it is, so that places crowded with gauges do not decide for the whole country."""
    la, lo = np.array([s["lat"] for s in ST]), np.array([s["lon"] for s in ST])
    d2 = ((la[:, None] - la) * 110.6) ** 2 + ((lo[:, None] - lo) * 111.3 * np.cos(np.radians(32))) ** 2
    alone = 1 / np.exp(-d2 / 2 / 15 ** 2).sum(1); rg = np.array([region(a, b) for a, b in zip(la, lo)])
    print("stations by region:", {r: int((rg == i).sum()) for i, r in enumerate(REGIONS)})
    near = np.sqrt(np.where(rg[:, None] == rg, np.inf, d2).min(1)); print(f"km to the nearest station of another region: median {np.median(near):.0f}")
    wsc = lambda s_, w_, u: 100 * u[s_ & w_].sum() / max(1e-9, u[s_ | w_].sum())
    for L in LEADS:
        X, wet, site = cases(D, L); st = X[:, I["station"]].astype(int); u, r = alone[st], rg[st]; dy = X[:, I["day"]]; days = np.unique(dy)
        w = np.array([wet[dy == d].sum() for d in days]); cum = (np.cumsum(w) - w / 2) / max(1, w.sum()); db = np.array([min(4, int(c * 5)) for c in cum])[np.searchsorted(days, dy)]
        plain = [c for c in COLS if c not in ("km", "height")]; say = {"site now": site}
        for nm, grp, cols in (("station unseen", st % GROUPS, COLS), ("region unseen", r, COLS), ("region unseen, no km/height", r, plain)):
            y = say[nm] = np.zeros(len(X), bool)
            for b in range(5):
                for q in range(4):
                    tr, te = (db != b) & (grp != q), (db == b) & (grp == q)
                    if not te.any(): continue
                    v = next(v for j in range(1, 5) if wet[v := tr & (db == (b + j) % 5)].any()); t2 = tr & ~v
                    lim = best(fit(X, X[:, I["gauge"]], t2, v, cols, "rain"), wet[v]); y[te] = fit(X, X[:, I["gauge"]], tr, te, cols, "rain") >= lim
        print(f"\n{L} MINUTES AHEAD: {wet.sum()} wet cases; score against the gauges\n{'':30s}  all  even | " + " | ".join(REGIONS) + "   || false alarms | stations better than the site")
        for nm, s_ in say.items():
            b_ = [sc(s_[st == i], wet[st == i]) - sc(site[st == i], wet[st == i]) for i in range(len(ST)) if wet[st == i].sum() >= 20]
            print(f"{nm:30s} {sc(s_, wet):5.1f} {wsc(s_, wet, u):5.1f} | " + " ".join(f"{sc(s_[r == i], wet[r == i]):5.1f}" for i in range(4)) +
                  f" || {100 * (s_ & ~wet).sum() / max(1, s_.sum()):5.1f} | {sum(x > 0 for x in b_)}/{len(b_)}", flush=True)
        print("wet cases by region:", [int(wet[r == i].sum()) for i in range(4)])


def study(D):
    for L in LEADS:
        X = D[(D[:, I["lead"]] == L) & ~np.isnan(D[:, I["gauge"]])]
        X = X[(X[:, I["m15"]] > 0) | (X[:, I["p2"]] > .02) | (X[:, I["gauge"]] > 0) | (X[:, I["radar"]] > 0)]
        g = X[:, I["gauge"]].astype(float); wet = g >= WET; heavy = g >= .5 - 1e-6; radar = X[:, I["radar"]] >= .1 - 1e-6
        dy = X[:, I["day"]]; days = np.unique(dy); w = np.array([wet[dy == d].sum() for d in days]); cum = (np.cumsum(w) - w / 2) / max(1, w.sum())
        db = np.array([min(4, int(c * 5)) for c in cum])[np.searchsorted(days, dy)]; sg = X[:, I["station"]].astype(int) % GROUPS
        mv = np.maximum(X[:, I["m1"]], X[:, I["m2"]]); net = np.maximum(X[:, I["p1"]], X[:, I["p2"]]); q2 = np.maximum(X[:, I["q1"]], X[:, I["q2"]])
        asis = {"moved radar, as is": mv >= .1 - 1e-6, "learned (the site), as is": net >= X[:, I["thr"]]}
        cal = {"moved radar + calibration": MOVED + ["km", "height"], "learned + calibration": NET + MOVED + ["km", "height"]}
        say = {k: np.zeros(len(X), bool) for k in ["moved radar, new limit", "learned, new limit", *cal]}
        sayh = {k: np.zeros(len(X), bool) for k in ["moved radar, new limit", "learned, new limit", *cal]}; amt = {k: np.zeros(len(X)) for k in cal}
        for b in range(5):
            for q in range(GROUPS):
                tr, te = (db != b) & (sg != q), (db == b) & (sg == q)
                if not te.any(): continue
                say["moved radar, new limit"][te] = mv[te] >= best(mv[tr], wet[tr]); sayh["moved radar, new limit"][te] = mv[te] >= best(mv[tr], heavy[tr])
                r_ = net / X[:, I["thr"]]; say["learned, new limit"][te] = r_[te] >= best(r_[tr], wet[tr]); sayh["learned, new limit"][te] = q2[te] >= best(q2[tr], heavy[tr])
                v = next(v for j in range(1, 5) if (v := tr & (db == (b + j) % 5)).any()); t2 = tr & ~v
                for k, cols in cal.items():
                    say[k][te] = fit(X, g, tr, te, cols, "rain") >= best(fit(X, g, t2, v, cols, "rain"), wet[v])
                    amt[k][te] = fit(X, g, tr, te, cols, "mm"); sayh[k][te] = amt[k][te] >= best(fit(X, g, t2, v, cols, "mm"), heavy[v])
        print(f"\n{L} MINUTES AHEAD: {len(X)} cases, gauge wet {wet.sum()}, 3+ mm/h {heavy.sum()}\n{'':30s} vs GAUGES caught false score | by block of days          | 3+ mm/h score | vs RADAR (site chart) score")
        for k, s_ in {**asis, **say}.items():
            h = (s_ & wet).sum(); print(f"{k:30s}           {100 * h / wet.sum():5.1f} {100 * (s_ & ~wet).sum() / max(1, s_.sum()):5.1f} {sc(s_, wet):5.1f} | " +
                " ".join(f"{sc(s_[db == b], wet[db == b]):4.1f}" for b in range(5)) + f"  | {sc(sayh[k], heavy) if k in sayh else float('nan'):5.1f}        | {sc(s_, radar):5.1f}")
        print("rain shown / measured: " + ", ".join(f"{k} x{v.sum() / g.sum():.2f}" for k, v in amt.items()) + f"; moved radar as is x{(X[:, I['m1']] + X[:, I['m2']]).sum() / 12 / g.sum():.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--archive", action="append"); ap.add_argument("--from", dest="d0"); ap.add_argument("--to", dest="d1")
    ap.add_argument("--drizzle", action="store_true"); ap.add_argument("--regions", action="store_true"); ap.add_argument("--train"); ap.add_argument("--frozen"); ap.add_argument("--origin", type=int, default=ORIGIN); ap.add_argument("--fake", action="store_true", help="test without the gauge API"); a = ap.parse_args()
    if a.train or a.frozen or a.drizzle:
        LEADS = (10, 20, 30, 40, 50, 60); QS = sorted({q for L in LEADS for q in (L - 10, L - 5) if q})
    ORIGIN = a.origin; d0, d1 = date.fromisoformat(a.d0), date.fromisoformat(a.d1); here = os.path.dirname(os.path.abspath(__file__))
    F = gc.Frames(a.archive); TERR = np.load(os.path.join(here, "model", "terrain.npz"))["height"]; FOLDS = []
    for p in sorted(glob.glob(os.path.join(here, "model", "folds", "fold*.npz"))):
        mdl = dl.Model(p); FOLDS.append(([datetime.strptime(s, "%Y-%m-%d %H:%M") for s in json.loads(mdl.info)["held_out"]], mdl))
    if a.frozen: FOLDS = [([datetime(2000, 1, 1)], dl.Model())]           # the site's own network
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
    t1 = time.time()
    with Pool(min(4, os.cpu_count() or 1)) as p: D = np.concatenate(p.map(day, days, chunksize=1))
    print(f"table {D.shape} ({time.time() - t1:.0f}s)", flush=True); train(D, a.train) if a.train else frozen(D, a.frozen) if a.frozen else drizzle(D) if a.drizzle else regions(D) if a.regions else study(D)
