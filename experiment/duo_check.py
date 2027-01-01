"""Study (not used by the site): networks that also learn the IMS composite (radars + gauges), and see the newest one already out,
against the site's own network, at the rain gauges.

"Now" is the newest raw scan for every method, so all are judged on the same clock time; the composite a network may see is at
least LATE minutes old. Every origin is forecast by networks not trained on it (17/11-17/12: held-out networks; later: the final ones).
Limits are chosen for every method on other days than the ones it is judged on. Prints totals only.
  python experiment/duo_check.py --archive DIR [--archive DIR2] --composites ZIPDIR --from 2026-11-17 --to 2026-12-30"""
import argparse, glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [ROOT, HERE]
from datetime import date, datetime, timedelta
from multiprocessing import Pool
import numpy as np, torch
from scipy import ndimage
import gauge_check as gc, nowcast2 as m, dl, net as N, duo as Q
from verify import sample_many
try:
    import ecf; ECM = ecf.load(os.path.join(HERE, "ec")) if glob.glob(os.path.join(HERE, "ec", "*.npz")) else None
except ImportError: ECM = None
torch.set_num_threads(1)                    # before the work is split into processes, or they hang

five = timedelta(minutes=5); LEADS = (10, 30, 60); QS = sorted({q for L in LEADS for q in (L - 10, L - 5) if q}); LATE = 20
SETS = {k: v for k, v in json.load(open(os.path.join(HERE, "duo_sets.json"))).items() if all(os.path.exists(os.path.join(HERE, f + "_all.npz")) for f in v)}
TAUS = (.2, .3, .4, .5); CC = [.3, .6, 1.5, 3, 6, 12]
KINDS = ["site", "carried composite", "small+"] + [f"{k} {h}" for k in SETS for h in ("raw", "comp", "mix")]
COLS = [f"{k}|{c}" for k in KINDS for c in ("rain", "heavy")] + ["mm site"] + [f"mm {k} {t}" for k in SETS for t in TAUS] + ["site_says", "g", "radar", "st", "day", "lead"]
I = {k: i for i, k in enumerate(COLS)}
ST = G = F = C = NETS = SMALL = DUO = None


def load(cls, name):
    z = np.load(os.path.join(HERE, name + ".npz")); net = cls(); net.load_state_dict({k: torch.from_numpy(z[k].astype(np.float32)) for k in z.files}); return net.eval()


def day(d):
    torch.set_num_threads(1); rows, start = [], datetime.combine(d, datetime.min.time()); fixes = gc.Corrections(F, C); n_ = len(ST)
    xs = np.array([s["px"] for s in ST], float); ys = np.array([s["py"] for s in ST], float); cyx = [np.clip(ys / 4 - .5, 0, 233.9), np.clip(xs / 4 - .5, 0, 233.9)]
    pick = lambda f, x, y: f[np.clip(np.round(y).astype(int), 0, f.shape[0] - 1), np.clip(np.round(x).astype(int), 0, f.shape[1] - 1)]
    at = lambda c: ndimage.map_coordinates(c, cyx, order=1); rains = lambda v: np.where(v >= m.RAIN_MM, v, 0); full = lambda v: np.full(n_, float(v))
    for k in range(0, 1440, STEP):
        t0 = start + timedelta(minutes=k)
        if not all(t0 - j * five in F for j in range(7)): continue
        T = [L for L in LEADS if t0 + timedelta(minutes=L - 10) in F and t0 + timedelta(minutes=L - 5) in F]
        g = {L: np.array([G.get(s["id"], {}).get(t0 + timedelta(minutes=L), np.nan) for s in ST]) for L in T}; f0 = F[t0]
        if not T or all(np.isnan(v).all() for v in g.values()) or (f0.max() < .1 and all(np.nansum(v) == 0 for v in g.values())): continue
        fold = None
        if NETS.folds and t0 <= NETS.unseen_to: fold = int(np.argmin([abs(h - t0).min() for h, _ in NETS.folds]))
        mdl, six = NETS.at(t0), NETS.amounts_at(t0); w = 3 if fold is None else fold
        U, V, _, (cy, cx) = m.motion_field([(t0 - j * five, F[t0 - j * five]) for j in range(6, -1, -1)])
        X = dl.features({l: F[t0 - timedelta(minutes=l)] for l in dl.AMOUNT_LAGS}, U, V, cy, cx, sample_many, QS, use_terrain=True, lags=dl.AMOUNT_LAGS)
        c = t0 - timedelta(minutes=LATE); c -= timedelta(minutes=c.minute % 10); lag = int((t0 - c).total_seconds() // 60) + 5
        E = {q: x[0] for q, x in dl.features({lag: fixes.on_site(c)}, U, V, cy, cx, sample_many, QS, lags=(lag,)).items()} if c in C else None
        pos = {0: (xs, ys)}
        for q in range(1, max(QS) + 1):
            vx, vy = sample_many(U, V, cy, cx, *pos[q - 1]); pos[q] = (pos[q - 1][0] - vx, pos[q - 1][1] - vy)
        fix = fixes.at(t0); B, top = fixes.classes(fix, f0, six.classes_mm); b3 = ndimage.uniform_filter(f0, 3); cor3 = ndimage.uniform_filter(fixes.frame(fix, f0), 3)
        P, mm = {0: {}}, {0: rains(pick(cor3, xs, ys))}; now = pick(b3, xs, ys)
        for q in QS:
            x = X[q]; s_ = [at(v) for v in (*mdl.probs(x[[0, 1, 2, 5, 6, 7, 8, 9, 10]])[:2], *dl.amount_probs(six, x))]
            P[q] = {"site": (s_[0] / mdl.thr[q], s_[1])}; mv = pick(cor3, *pos[q]); ch = [s_[0], *s_[2:]]
            mm[q] = np.array([gc.shown_mm(mv[i], [v[i] for v in ch], [mdl.thr[q]] + [six.thr[q]] * 5, B, top) for i in range(n_)])
            carried = at(E[q]) if E is not None else full(0); P[q]["carried composite"] = (carried, carried)
            z = np.concatenate([x[:5], x[6:11], np.zeros((2, 235, 235)), x[5:6]]).astype(np.float32); e = np.stack([E[q], np.ones((235, 235))] if E is not None else [np.zeros((235, 235))] * 2).astype(np.float32)
            with torch.no_grad():
                p = torch.sigmoid(SMALL[w](torch.from_numpy(z[None])))[0].numpy(); P[q]["small+"] = (at(p[0]), at(p[3]))
                w_ = ecf.field(t0 + timedelta(minutes=q), ECM) if ECM else None
                w_ = np.zeros((17, 235, 235), np.float32) if w_ is None else np.concatenate([w_, np.ones((1, 235, 235), np.float32)]).astype(np.float32)
                for nm in SETS:
                    p = np.mean([torch.sigmoid(net(torch.from_numpy(np.concatenate([z, e, w_][:3 if net.c[0].in_channels > 15 else 2])[None])))[0].numpy() for net in DUO[w][nm]], 0); p = [at(v) for v in p]
                    P[q][nm + " raw"] = (p[0], p[3]); P[q][nm + " comp"] = (p[7], p[9]); P[q]["all " + nm] = np.minimum.accumulate(np.array(p[6:]), 0)
        for L in T:
            a, b = L - 10, L - 5; r = []
            for nm in KINDS:
                for j in (0, 1): r.append((r[-2] + r[-4]) / 2 if nm.endswith(" mix") else P[b][nm][j] if not a and nm.endswith("comp") or not a and nm == "carried composite" else np.maximum(P[b][nm][j], P[a][nm][j] if a else (now >= (.1, 2)[j]) * (1. if nm != "site" or j else 9.)))
            r.append((mm[a] + mm[b]) / 12)
            for nm in SETS:
                p = P[b]["all " + nm] if not a else (P[a]["all " + nm] + P[b]["all " + nm]) / 2; mid = np.sqrt(np.array(CC) * np.array(CC[1:] + [24])); mid = np.r_[0, mid]
                for t in TAUS: r.append(mid[(p >= t).sum(0)] / 6)
            fut = np.maximum(*(pick(ndimage.uniform_filter(F[t0 + timedelta(minutes=q)], 3), xs, ys) for q in (a, b)))
            says = P[b]["site"][0] >= 1 if a == 0 else np.maximum(P[a]["site"][0], P[b]["site"][0]) >= 1
            rows.append(np.c_[tuple(r) + (says | (now >= .1) if a == 0 else says, g[L], fut, np.arange(n_), full(d.toordinal()), full(L))].astype(np.float32))
    print(d, "done", flush=True)
    return np.concatenate(rows) if rows else np.zeros((0, len(COLS)), np.float32)


sc = lambda s, w: 100 * (s & w).sum() / max(1, (s | w).sum())
ov = lambda x, g: 100 * np.minimum(x, g).sum() / max(1e-9, np.maximum(x, g).sum())


def best(p, w):
    lim = np.unique(np.quantile(p[p > 0], np.linspace(.02, .998, 100))) if (p > 0).any() else [1.]
    return max(lim, key=lambda t: sc(p >= t, w))


def report(D):
    la, lo = np.array([s["lat"] for s in ST]), np.array([s["lon"] for s in ST]); W = {"all": la > 0, "Jerusalem": (abs(la - 31.77) < .2) & (lo > 35) & (lo < 35.4), "north": la > 32.4, "south": la < 31.5}
    tail = date(2026, 12, 17).toordinal(); rng = np.random.default_rng(0)
    for truth in ("gauges", "raw radar later"):
        for what, col in (("RAIN", "rain"), ("HEAVY", "heavy")):
            for L in LEADS:
                X = D[(D[:, I["lead"]] == L) & ~np.isnan(D[:, I["g"]])]; w = X[:, I["g"]] >= (.1 if col == "rain" else .5) - 1e-6 if truth == "gauges" else X[:, I["radar"]] >= (.1 if col == "rain" else 2) - 1e-6
                dy = X[:, I["day"]]; st = X[:, I["st"]].astype(int); days = np.unique(dy); c = np.array([w[dy == d].sum() for d in days]); cum = (np.cumsum(c) - c / 2) / max(1, c.sum()); db = np.array([min(4, int(v * 5)) for v in cum])[np.searchsorted(days, dy)]
                S = {"site as it is": X[:, I["site_says"]] > 0} if col == "rain" else {}
                for k in KINDS:
                    p = X[:, I[f"{k}|{col}"]]; s = np.zeros(len(X), bool)
                    for b in np.unique(db): s[db == b] = p[db == b] >= best(p[db != b], w[db != b])
                    S[k] = s
                V = {**{n_: v[st] for n_, v in W.items()}, "after 17/12": dy > tail}
                print(f"\n{what} {L} min, against the {truth}: score (caught/false)\n{'':24s}" + "".join(f"{n_ + ' n=' + str(int(w[q].sum())):>22s}" for n_, q in V.items()) + "   minus site (same limits rule), 90% range by days")
                for k, s in S.items():
                    A = np.array([[(s & w)[dy == d].sum(), (s | w)[dy == d].sum(), (S["site"] & w)[dy == d].sum(), (S["site"] | w)[dy == d].sum()] for d in days]); R = A[rng.integers(len(days), size=(1000, len(days)))].sum(1); f = 100 * R[:, 0] / np.maximum(1, R[:, 1]) - 100 * R[:, 2] / np.maximum(1, R[:, 3])
                    print(f"{k:24s}" + "".join(f"{f'{sc(s[q], w[q]):.1f} ({100 * (s & w)[q].sum() / max(1, w[q].sum()):.0f}/{100 * (s & ~w)[q].sum() / max(1, s[q].sum()):.0f})':>22s}" for q in V.values()) + f"   {np.quantile(f, .05):+.1f}..{np.quantile(f, .95):+.1f}", flush=True)
    for L in LEADS:
        X = D[(D[:, I["lead"]] == L) & ~np.isnan(D[:, I["g"]])]; g = X[:, I["g"]].astype(float); dy = X[:, I["day"]]; st = X[:, I["st"]].astype(int); days = np.unique(dy); c = np.array([g[dy == d].sum() for d in days]); cum = (np.cumsum(c) - c / 2) / max(1e-9, c.sum()); db = np.array([min(4, int(v * 5)) for v in cum])[np.searchsorted(days, dy)]
        V = {"site": X[:, I["mm site"]].astype(float)}
        for k in SETS:
            o = np.zeros(len(X))
            for b in np.unique(db): t = max(TAUS, key=lambda t: ov(X[db != b, I[f"mm {k} {t}"]], g[db != b])); o[db == b] = X[db == b, I[f"mm {k} {t}"]]
            V[k + " comp"] = o
        print(f"\nAMOUNTS {L} min, overlap with the gauges: " + ", ".join(W) + ", after 17/12 | shown/measured")
        for k, x in V.items(): print(f"{k:24s}" + " ".join(f"{ov(x[q], g[q]):6.1f}" for q in [v[st] for v in W.values()] + [dy > tail]) + f" | x{x.sum() / max(1e-9, g.sum()):.2f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--archive", action="append"); ap.add_argument("--composites"); ap.add_argument("--from", dest="d0"); ap.add_argument("--to", dest="d1"); ap.add_argument("--fake", action="store_true")
    ap.add_argument("--proxy", action="store_true", help="no gauges: the composite itself at 400 land points stands for them"); ap.add_argument("--step", type=int, default=20); ap.add_argument("--jobs", type=int, default=4); a = ap.parse_args()
    d0, d1 = date.fromisoformat(a.d0), date.fromisoformat(a.d1); F = gc.Frames(a.archive); NETS = gc.Networks(os.path.join(ROOT, "model")); WH = ("fold1", "fold2", "fold3", "all")
    SMALL = [load(N.Small, f"small_{w}") for w in WH]; DUO = [{k: [load((lambda: Q.Duo(cin=32)) if f.endswith("ec") else Q.Duo, f"{f}_{w}") for f in v] for k, v in SETS.items()} for w in WH]
    days = [d0 + timedelta(days=k) for k in range((d1 - d0).days + 1)]; days = [d for d in days if any(t.date() == d for t in F.path)]
    STEP = a.step
    if a.proxy:
        from verify import on_land
        fx = gc.Corrections(F, gc.Composites(a.composites)); rg = np.random.default_rng(0); gy, gx = np.nonzero(on_land(*np.meshgrid(np.arange(940), np.arange(940))) & fx.inside)
        k = rg.choice(len(gy), 400, replace=False); ST = [{"id": i, "px": float(gx[j]), "py": float(gy[j])} for i, j in enumerate(k)]; G = {i: {} for i in range(400)}
        import nowcast as n0
        my = lambda y: n0.merc_y(n0.N) - y / 940 * (n0.merc_y(n0.N) - n0.merc_y(n0.S)); LA = np.linspace(n0.S, n0.N, 4001); MY = np.array([n0.merc_y(v) for v in LA])
        for s in ST: s["lat"], s["lon"] = float(np.interp(my(s["py"]), MY, LA)), n0.W + s["px"] / 940 * (n0.E - n0.W)
        for c in sorted(fx.C.zips):
            if c.date() in days:
                v = fx.on_site(c); v = ndimage.uniform_filter(v, 3)
                for s in ST: x = v[int(s["py"]), int(s["px"])]; G[s["id"]][c] = max(.1, float(x) / 6) if x >= .3 else 0.
    elif a.fake:
        rg = np.random.default_rng(0); ST = [{"id": i, "px": rg.uniform(380, 560), "py": rg.uniform(300, 640)} for i in range(60)]; G = {i: {} for i in range(60)}
        for s in ST: s["lat"], s["lon"] = 33.3 - (s["py"] - 300) / 110, 34.3 + (s["px"] - 380) / 120
        for t in F.path:
            if t.date() in days and t.minute % 10 == 0 and t - five in F and t - 2 * five in F:
                f = (F[t - five] + F[t - 2 * five]) / 2
                for s in ST: G[s["id"]][t] = np.floor(gc.at(f, s["px"], s["py"]) * 4 / 6 * 10 + .3) / 10
    else:
        tok = os.environ["IMS_API_TOKEN"].strip()
        for tr in range(8):
            ST = gc.stations(tok)
            if ST: break
            print("  no station list; again in 10 minutes", flush=True); time.sleep(600)
        if not ST: raise SystemExit("the gauge API does not answer")
        G, t_end = {}, time.time() + 7200               # the service answers on and off: keep what came, ask only the others again
        for tr in range(8):
            miss = [s for s in ST if not G.get(s["id"])]
            if len(miss) <= (.1 if tr < 3 else .3) * len(ST) or time.time() > t_end: break
            if tr: print(f"  {len(miss)} stations missing; again in 10 minutes", flush=True); time.sleep(600)
            G.update({k: v for k, v in gc.gauge_series(miss, tok, d0, d1).items() if v})
        if sum(1 for v in G.values() if v) < gc.MIN_ANSWERED * len(ST): raise SystemExit("too few stations answered")
    def init():
        global C
        C = gc.Composites(a.composites)
    t1 = time.time()
    with Pool(min(a.jobs, os.cpu_count() or 1), init) as p: D = np.concatenate(p.map(day, days, chunksize=1))
    print(f"table {D.shape} ({time.time() - t1:.0f}s)", flush=True); report(D)
