"""Once, before the background trial (shadow.py): on the past rainy days and the rain gauges, fit the calibration of the
amounts and choose the new network's limits; both are then frozen. Saves OUT/calib.joblib, limits.json, stations.json
(places only, no measurements).
  python experiment/shadow_fit.py OUT --archive DIR [--archive DIR2] --composites ZIPDIR --from 2026-11-17 --to 2026-12-30"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [ROOT, HERE]
from datetime import date, timedelta
from multiprocessing import Pool
import numpy as np, joblib
import gauge_check as gc, gauge_amount_ml as A, duo_check as D_, net as N, duo as Q
from sklearn.ensemble import HistGradientBoostingRegressor as R


def amounts(D):
    out = {}
    for L in A.LEADS:
        X = D[(D[:, A.I["lead"]] == L) & ~np.isnan(D[:, A.I["gauge"]])]; now, g = X[:, A.I["shown"]].astype(float), X[:, A.I["gauge"]].astype(float); say = now > 0; J = max(.1, A.overlap(now, g) / 100)
        out[L] = R(loss="quantile", quantile=1 / (1 + J), learning_rate=.06, max_iter=150, max_leaf_nodes=12, min_samples_leaf=150, l2_regularization=5, random_state=0, monotonic_cst=[1 if c in A.UP else 0 for c in A.FEAT]).fit(X[say, :len(A.FEAT)], g[say])
        z = np.where(say, np.maximum(.02, out[L].predict(X[:, :len(A.FEAT)])), 0); print(f"{L} min: site {A.overlap(now, g):.1f}, calibrated on its own data {A.overlap(z, g):.1f} ({say.sum()} cases)", flush=True)
    return out


def limits(D):
    out = {}
    for L in A.LEADS:
        X = D[(D[:, D_.I["lead"]] == L) & ~np.isnan(D[:, D_.I["g"]])]; g = X[:, D_.I["g"]]; c = lambda k: X[:, D_.I[k]]
        out[L] = {"site_heavy": float(D_.best(c("site|heavy"), g >= A.HEAVY)), "mix_rain": float(D_.best(c("duo mix|rain"), g >= A.WET)), "mix_heavy": float(D_.best(c("duo mix|heavy"), g >= A.HEAVY))}
        print(L, out[L], "new network on its own days:", round(D_.sc(c("duo mix|rain") >= out[L]["mix_rain"], g >= A.WET), 1), "site", round(D_.sc(c("site_says") > 0, g >= A.WET), 1), flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("out"); ap.add_argument("--archive", action="append"); ap.add_argument("--composites"); ap.add_argument("--from", dest="d0"); ap.add_argument("--to", dest="d1"); ap.add_argument("--step", type=int, default=20); ap.add_argument("--fake", action="store_true"); a = ap.parse_args()
    d0, d1 = date.fromisoformat(a.d0), date.fromisoformat(a.d1); F, NETS = gc.Frames(a.archive), gc.Networks(os.path.join(ROOT, "model")); days = [d0 + timedelta(days=k) for k in range((d1 - d0).days + 1)]; days = [d for d in days if any(t.date() == d for t in F.path)]
    if a.fake:
        rg = np.random.default_rng(0); ST = [{"id": i, "px": rg.uniform(380, 560), "py": rg.uniform(300, 640), "km": rg.uniform(5, 140)} for i in range(60)]; G = {i: {} for i in range(60)}
        for s in ST: s["lat"], s["lon"] = 33.3 - (s["py"] - 300) / 110, 34.3 + (s["px"] - 380) / 120
        for t in F.path:
            if t.date() in days and t.minute % 10 == 0 and t - A.five in F and t - 2 * A.five in F:
                f = (F[t - A.five] + F[t - 2 * A.five]) / 2
                for s in ST: G[s["id"]][t] = np.floor(gc.at(f, s["px"], s["py"]) * 4 / 6 * 10 + .3) / 10
    else:
        tok = os.environ["IMS_API_TOKEN"].strip(); ST = gc.stations(tok); G, t_end = {}, time.time() + 7200
        for tr in range(8):
            miss = [s for s in ST if not G.get(s["id"])]
            if len(miss) <= (.1 if tr < 3 else .3) * len(ST) or time.time() > t_end: break
            if tr: print(f"  {len(miss)} stations missing; again in 10 minutes", flush=True); time.sleep(600)
            G.update({k: v for k, v in gc.gauge_series(miss, tok, d0, d1).items() if v})
        if len(G) < gc.MIN_ANSWERED * len(ST): raise SystemExit("too few stations answered")
    WH = ("fold1", "fold2", "fold3", "all")
    for M in (A, D_): M.F, M.G, M.ST, M.NETS = F, G, ST, NETS
    A.ORIGIN = D_.STEP = a.step; A.TERR = np.load(os.path.join(ROOT, "model", "terrain.npz"))["height"]; D_.SMALL = [D_.load(N.Small, f"small_{w}") for w in WH]; D_.DUO = [{"duo": [D_.load(Q.Duo, f"duo_{w}")]} for w in WH]
    def init(): A.C = D_.C = gc.Composites(a.composites)          # zip files can't be shared between processes
    os.makedirs(a.out, exist_ok=True)
    with Pool(min(4, os.cpu_count() or 1), init) as p: one = np.concatenate(p.map(A.day, days, chunksize=1)); cal = amounts(one); two = np.concatenate(p.map(D_.day, days, chunksize=1)); lim = limits(two)
    joblib.dump(cal, os.path.join(a.out, "calib.joblib"), compress=3); json.dump(lim, open(os.path.join(a.out, "limits.json"), "w"), indent=1)
    json.dump([{k: s[k] for k in ("id", "lat", "lon", "km", "px", "py")} for s in ST], open(os.path.join(a.out, "stations.json"), "w")); print("saved", flush=True)
