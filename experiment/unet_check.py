"""Study (not used by the site): the networks trained on two more winters against the site's own network, by place.

Judged at the gauge stations (10 minutes ending LEAD minutes ahead), or with --radar at a grid of land points against the
radar that came later. Every origin is forecast by networks that were not trained on it: 17/11-17/12 by the three
held-out networks of each kind, later days by the final ones (nothing here was trained on data after 17/12).
Limits for "rain" and "heavy" are chosen for every method on other days than the ones it is judged on. Prints totals only.
  python experiment/unet_check.py --archive DIR [--archive DIR2] --from 2026-11-17 --to 2026-12-30 [--radar]"""
import argparse, glob, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [ROOT, HERE]
from datetime import date, datetime, timedelta
from multiprocessing import Pool
import numpy as np, torch
from scipy import ndimage
import gauge_check as gc, nowcast2 as m, dl
from verify import sample_many
import net as N
torch.set_num_threads(1)                    # before the work is split into processes, or they hang

five = timedelta(minutes=5); LEADS = (10, 30, 60); QS = sorted({q for L in LEADS for q in (L - 10, L - 5) if q}); LAGS = (0, 5, 10, 20, 30)
BLOCKED = np.load(os.path.join(ROOT, "hybrid_elev.npz"))["choice"] > 0
NETS = {"small+": "small", "large+": "big", "small+hw": "smallx", "large+hw": "bigx"}      # hw: also told the hour and the motion (wind)
NETS = {k: v for k, v in NETS.items() if os.path.exists(os.path.join(HERE, v + "_all.npz"))}
KINDS = ("moved radar", "site", *NETS); COLS = [f"{k}|{c}" for k in KINDS for c in ("rain", "heavy")] + [f"mm {k}" for k in ("site", *NETS)] + ["site_says", "g", "radar", "st", "day", "lead", "tail"]
I = {k: i for i, k in enumerate(COLS)}
ST = G = F = OLD = NEW = None


def amount(mv, P, t, B):
    """mm/h as the page shows it: the moved radar's amount kept inside the strongest class that passes its limit (and all below it)"""
    c = np.zeros(len(mv), int); ok = np.ones(len(mv), bool); out = np.zeros(len(mv))
    for p, x in zip(P, t): ok &= p >= x; c += ok
    for k in range(1, len(t) + 1):
        lo, hi, s = B[k - 1], B[k] if k < len(B) else 30., c == k; out[s] = np.where(mv[s] >= .1, np.clip(mv[s], lo, hi * .999), np.sqrt(lo * hi) if k < len(B) else lo)
    return out


def load(kind, which):
    z = np.load(os.path.join(HERE, f"{kind}_{which}.npz")); net = (N.Big if kind[:3] == "big" else N.Small)(cin=17 if kind[-1] == "x" else 13)
    net.load_state_dict({k: torch.from_numpy(z[k].astype(np.float32)) for k in z.files}); return net.eval()


def day(d):
    torch.set_num_threads(1); dl.LAGS = LAGS; rows = []; start = datetime.combine(d, datetime.min.time())
    xs = np.array([s["px"] for s in ST], float); ys = np.array([s["py"] for s in ST], float); n_ = len(ST)
    cyx = [np.clip(ys / 4 - .5, 0, 233.9), np.clip(xs / 4 - .5, 0, 233.9)]
    pick = lambda f, x, y: f[np.clip(np.round(y).astype(int), 0, f.shape[0] - 1), np.clip(np.round(x).astype(int), 0, f.shape[1] - 1)]
    for k in range(0, 1440, 20):
        t0 = start + timedelta(minutes=k)
        if not all(t0 - j * five in F for j in range(7)): continue
        T = [L for L in LEADS if t0 + timedelta(minutes=L - 10) in F and t0 + timedelta(minutes=L - 5) in F]
        fut = {L: np.maximum(*(pick(ndimage.uniform_filter(F[t0 + timedelta(minutes=q)], 3), xs, ys) for q in (L - 10, L - 5))) for L in T}
        g = fut if G is None else {L: np.array([G.get(s["id"], {}).get(t0 + timedelta(minutes=L), np.nan) for s in ST]) for L in T}
        f0 = F[t0]
        if not T or all(np.isnan(v).all() for v in g.values()) or (f0.max() < .1 and all(np.nansum(v) == 0 for v in g.values())): continue
        fold = None if d > date(2026, 12, 17) else int(np.argmin([min(abs(t0 - h) for h in hh) for hh, _ in OLD[:3]])); old = OLD[3 if fold is None else fold][1]; new = NEW[3 if fold is None else fold]
        U, V, _, (cy, cx) = m.motion_field([(t0 - j * five, F[t0 - j * five]) for j in range(6, -1, -1)])
        X = dl.features({l: F[t0 - timedelta(minutes=l)] for l in LAGS}, U, V, cy, cx, sample_many, QS, use_terrain=True)
        at = lambda c: ndimage.map_coordinates(c, cyx, order=1); b3 = ndimage.uniform_filter(f0, 3)
        pos = {0: (xs, ys)}
        for q in range(1, max(QS) + 1):
            vx, vy = sample_many(U, V, cy, cx, *pos[q - 1]); pos[q] = (pos[q - 1][0] - vx, pos[q - 1][1] - vy)
        now = pick(b3, xs, ys); P = {0: {k_: (now >= .1, now >= 2) for k_ in KINDS[1:]}}; mm = {0: {k_: now for k_ in KINDS[1:]}}; b3p = lambda q: pick(b3, *pos[q])
        ang = 2 * np.pi * (t0.hour + t0.minute / 60) / 24; yy, xx = np.mgrid[0:47, 0:47] * 20 + 10.
        mo = [np.repeat(np.repeat(c.reshape(47, 47).astype(np.float32), 5, 0), 5, 1) for c in sample_many(U, V, cy, cx, xx.ravel(), yy.ravel())]
        ex = np.stack(mo + [np.full((235, 235), np.sin(ang)), np.full((235, 235), np.cos(ang))]).astype(np.float32)[None]
        for q in QS:
            # (the held-out networks have no limits of their own for amounts: the site's)
            x = X[q]; o = old.probs(x[[0, 1, 2, 5, 6, 7, 8, 9, 10]]); P[q] = {"site": (at(o[0]), at(o[1]))}; oo = [at(c) for c in o]; lim = [old.thr[q]] + [OLD[3][1].thr_k[k][q] for k in (1, 2)]; mm[q] = {"site": amount(b3p(q), oo, lim, [.1, 2, 6])}
            z = np.concatenate([x[:5], x[6:11], np.zeros((2, 235, 235)), x[5:6]]).astype(np.float32)[None]
            with torch.no_grad():
                for k_, net in zip(KINDS[2:], new): p = torch.sigmoid(net(torch.from_numpy(np.concatenate([z, ex], 1) if k_.endswith("hw") else z))[0]).numpy(); pp = [at(c) for c in p]; P[q][k_] = (pp[0], pp[3]); mm[q][k_] = amount(b3p(q), [oo[0]] + pp[1:], [lim[0]] + [.2] * 5, [.1, .5, 1.2, 2, 6, 13])
        for L in T:
            a, b = L - 10, L - 5; mv = np.maximum(pick(b3, *pos[a]), pick(b3, *pos[b])); c = [mv, mv]
            for k_ in KINDS[1:]: c += [np.maximum(P[a][k_][j], P[b][k_][j]) for j in (0, 1)]
            c += [(mm[a][k_] + mm[b][k_]) / 12 for k_ in KINDS[1:]]            # mm in the 10 minutes
            says = np.maximum(P[a]["site"][0] * 1., P[b]["site"][0]) >= old.thr[b]
            full = lambda v: np.full(n_, float(v)); rows.append(np.c_[tuple(c) + (says, g[L], fut[L], np.arange(n_), full(d.toordinal()), full(L), full(fold is None))].astype(np.float32))
    print(d, "done", flush=True)
    return np.concatenate(rows) if rows else np.zeros((0, len(COLS)), np.float32)


sc = lambda s, w: 100 * (s & w).sum() / max(1, (s | w).sum())


def best(p, w):
    lim = np.unique(np.quantile(p[p > 0], np.linspace(.02, .998, 100))) if (p > 0).any() else [1.]
    return max(lim, key=lambda t: sc(p >= t, w))


def places():
    la, lo, px, py = (np.array([s[k] for s in ST], float) for k in ("lat", "lon", "px", "py")); H = np.load(os.path.join(ROOT, "model", "terrain.npz"))["height"]
    ij = np.clip((py / 4).astype(int), 0, 234), np.clip((px / 4).astype(int), 0, 234); h, bl = H[ij], BLOCKED[ij]; hill = h >= 400; west = lo < 34.72 + (la - 31.6) * .23
    return {"all": np.ones(len(ST), bool), "Jerusalem area": (abs(la - 31.77) < .2) & (lo > 35) & (lo < 35.4), "low scan blocked": bl, "low scan sees": ~bl, "hills 400+ m": hill,
            "coast": ~hill & west & (la > 31.5), "north": la > 32.4, "south": la < 31.5}


def report(D, title, gauge):
    print(f"\n===== {title}"); W = places(); rng = np.random.default_rng(0)
    for what, col, edge in (("RAIN", "rain", .1 - 1e-6), ("HEAVY", "heavy", (.5 if gauge else 2) - 1e-6)):
        for L in LEADS:
            X = D[(D[:, I["lead"]] == L) & ~np.isnan(D[:, I["g"]])]; w = X[:, I["g"]] >= edge; dy = X[:, I["day"]]; st = X[:, I["st"]].astype(int); days = np.unique(dy)
            if w.sum() < 30: print(what, L, "too few", w.sum()); continue
            c = np.array([w[dy == d].sum() for d in days]); cum = (np.cumsum(c) - c / 2) / c.sum(); db = np.array([min(4, int(v * 5)) for v in cum])[np.searchsorted(days, dy)]; S = {}
            if what == "RAIN": S["site as it is"] = X[:, I["site_says"]] > 0
            for k in KINDS:
                p = X[:, I[f"{k}|{col}"]]; s = np.zeros(len(X), bool)
                for b in np.unique(db): s[db == b] = p[db == b] >= best(p[db != b], w[db != b])
                S[k] = s
            print(f"\n{what} {L} minutes ahead  score (caught/false), wet cases {w.sum()}\n{'':18s}" + "".join(f"{k:>18s}" for k in S) + "   minus site, 90% range by days: " + ", ".join(KINDS[2:]))
            for nm, sel in W.items():
                q = sel[st]
                if w[q].sum() < 30: print(f"{nm:18s} too few ({w[q].sum()})"); continue
                cell = lambda s: f"{sc(s[q], w[q]):.1f} ({100 * (s & w)[q].sum() / w[q].sum():.0f}/{100 * (s & ~w)[q].sum() / max(1, s[q].sum()):.0f})"
                A = np.array([[f(S[k][q & (dy == d)], w[q & (dy == d)]).sum() for k in KINDS[1:] for f in (np.logical_and, np.logical_or)] for d in days])
                R = A[rng.integers(len(days), size=(1000, len(days)))].sum(1); C = 100 * R[:, ::2] / np.maximum(1, R[:, 1::2]); df = C[:, 1:] - C[:, :1]
                print(f"{nm:18s}" + "".join(f"{cell(s):>18s}" for s in S.values()) + "   " + ", ".join(f"{np.quantile(v, .05):+.1f}..{np.quantile(v, .95):+.1f}" for v in df.T) + f"   n={w[q].sum()} stations={sel.sum()}", flush=True)


def amounts(D, title, gauge):
    """Amounts as shown (rain or dry always by the site's network; the levels by each network), scaled to the measured total of the other days."""
    print(f"\n===== AMOUNTS, {title}: overlap (sum of the smaller / sum of the larger); score at 1, 3, 6 mm/h; total before scaling"); W = places()
    for L in LEADS:
        X = D[(D[:, I["lead"]] == L) & ~np.isnan(D[:, I["g"]])]; g = X[:, I["g"]].astype(float) if gauge else X[:, I["radar"]] / 6.; dy = X[:, I["day"]]; st = X[:, I["st"]].astype(int); days = np.unique(dy); V = {}
        for k in ("site", *NETS):
            v = X[:, I[f"mm {k}"]].astype(float); V[k] = v.copy()
            for d in days: V[k][dy == d] *= g[dy != d].sum() / max(1e-9, v[dy != d].sum())
        for nm, sel in W.items():
            q = sel[st]; print(f"{L} min {nm:18s}" + " | ".join(f"{k} {100 * np.minimum(v[q], g[q]).sum() / max(1e-9, np.maximum(v[q], g[q]).sum()):.1f}; " + " ".join(f"{sc(v[q] >= t / 6 - 1e-6, g[q] >= t / 6 - 1e-6):.1f}" for t in (1, 3, 6)) + f"; x{X[q, I[f'mm {k}']].sum() / max(1e-9, g[q].sum()):.2f}" for k, v in V.items()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--archive", action="append"); ap.add_argument("--from", dest="d0"); ap.add_argument("--to", dest="d1"); ap.add_argument("--radar", action="store_true"); ap.add_argument("--save"); a = ap.parse_args()
    d0, d1 = date.fromisoformat(a.d0), date.fromisoformat(a.d1); F = gc.Frames(a.archive); OLD = []
    for p in sorted(glob.glob(os.path.join(ROOT, "model", "folds", "fold*.npz"))):
        md = dl.Model(p); OLD.append(([datetime.strptime(s, "%Y-%m-%d %H:%M") for s in json.loads(md.info)["held_out"]], md))
    OLD.append(([], dl.Model())); NEW = [[load(k, w) for k in NETS.values()] for w in ("fold1", "fold2", "fold3", "all")]
    days = [d0 + timedelta(days=k) for k in range((d1 - d0).days + 1)]; days = [d for d in days if any(t.date() == d for t in F.path)]
    if a.radar:
        import nowcast as n
        sea = np.load(os.path.join(ROOT, "model", "terrain.npz"))["sea"]; ST = []
        for la in np.arange(29.6, 33.3, .06):
            for lo in np.arange(34.25, 35.65, .07):
                x, y = n.to_px(la, lo, 940, 940)
                if 0 <= x < 940 and 0 <= y < 940 and sea[int(y / 4), int(x / 4)] < .5 and lo > 34.2 + max(0, (31.3 - la)) * .3 and lo < 35.6: ST.append({"lat": la, "lon": lo, "px": float(x), "py": float(y)})
    else:
        tok = os.environ["IMS_API_TOKEN"].strip(); ST = gc.stations(tok); G = gc.gauge_series(ST, tok, d0, d1)
        if sum(1 for v in G.values() if v) < gc.MIN_ANSWERED * len(ST): raise SystemExit("too few stations answered")
    t1 = time.time()
    with Pool(min(4, os.cpu_count() or 1)) as p: D = np.concatenate(p.map(day, days, chunksize=1))
    print(f"{len(ST)} places, table {D.shape}, {time.time() - t1:.0f}s", flush=True)
    if a.save: np.save(a.save, D)
    gauge = not a.radar; tail = D[:, I["tail"]] > 0
    amounts(D, "ALL DAYS", gauge)
    if tail.any() and not tail.all(): amounts(D[tail], "AFTER 17/12", gauge)
    report(D, "ALL DAYS", gauge)
    if tail.any() and not tail.all(): report(D[tail], "ONLY AFTER 17/12 (the site's network against the final new ones)", gauge)
