"""Study: can we tell where and when rain forms, strengthens or dies out? Over the month in the archive.

Four questions, each with a test that tells a real pattern from noise (odd days vs even days, or vs random):
  A. Places: is there a fixed map of where rain forms / dies (hills, coast)? Does it depend on the wind
     direction (upslope vs lee)? -> maps per wind sector, rates by height / coast / upslope wind,
     and the odd-vs-even-day correlation of the maps (0 = noise, 1 = a fixed pattern).
  B. Cell life: how long does a rain cell live, and does its age / trend / size tell if it will still be
     there in 30 minutes? -> survival tables and the skill of those tables on the other half of the days.
  C. New cells near old ones: are new cells born next to existing ones, and on which side relative to the
     wind (ahead, behind, flanks)? -> compared with random places at the same time.
  D. Fronts vs scattered showers: organised rain (one big band) vs many small cells; how genesis, decay and
     cell life differ between them.

All on a 4x coarser grid (~2.4 km), within 150 km of the radar. Motion: half radar, half ECMWF 700 hPa wind
(the best in eval_motion.py), frozen at the start of each forecast.

  python study_genesis.py --archive-in archivedir --stats statsdir --out study [--wind wind.pkl]
"""
import argparse, json, math, os, pickle, time
from collections import defaultdict
from datetime import timedelta
import numpy as np
from scipy import ndimage
import backfill, declutter, dl
import nowcast as n
import nowcast2 as m
import eval_motion as em

DS = 4
KM = 0.595 * DS                 # km per coarse px
WET = 0.2                       # mm/h: rain (coarse mean)
CELL = 1.0                      # mm/h: a rain cell (coarse mean)
CELL_MIN = 2                    # coarse px (~11 km2)
NEAR_KM = 5                     # genesis/decay must be this far from the carried rain (not an edge error)
LEAD = 30
FIVE = timedelta(minutes=5)
SECTORS = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]   # where the 700 hPa wind comes FROM


def coarse(f):
    return dl.coarse(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive-in", required=True); ap.add_argument("--stats", required=True)
    ap.add_argument("--out", default="study"); ap.add_argument("--wind")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    src = backfill.sources(argparse.Namespace(files=None, archive_in=args.archive_in))
    times = sorted(src)
    if args.max_frames:
        times = times[:args.max_frames]
    have = set(times)
    print(f"{len(times)} frames, {times[0]} .. {times[-1]}", flush=True)
    F = backfill.Frames(src, declutter.Clutter(args.stats, (940, 940)))
    if args.wind and os.path.exists(args.wind):
        wind = pickle.load(open(args.wind, "rb"))[700]
    else:
        wind = em.nwp_wind(f"{times[0]:%Y-%m-%d}", f"{times[-1]:%Y-%m-%d}", 700)
        if args.wind:
            pickle.dump({700: wind}, open(args.wind, "wb"))
    print("wind hours", len(wind), flush=True)

    Hh, SEA = dl.terrain()                                  # km, 0..1 on the coarse grid
    h, w = Hh.shape
    ry, rx = np.mgrid[0:h, 0:w]
    rpx, rpy = n.to_px(32.007, 34.81456, 940, 940)
    rng = np.hypot((rx + .5) * DS - rpx, (ry + .5) * DS - rpy) * 0.595
    inside = rng <= 150
    gy_, gx_ = np.gradient(ndimage.gaussian_filter(Hh, 1.5) * 1000, KM * 1000)   # m per m (slope), y down
    coast_km = np.where(SEA > 0.5, -ndimage.distance_transform_edt(SEA > 0.5),
                        ndimage.distance_transform_edt(SEA <= 0.5)) * KM          # <0 at sea
    near = np.hypot(*np.mgrid[-3:4, -3:4]) * KM <= NEAR_KM
    fx = (rx + 0.5) * DS - 0.5; fy = (ry + 0.5) * DS - 0.5                       # coarse centres in fine px

    cache = {}
    def C(t):
        if t not in cache:
            if len(cache) > 60:
                for k in sorted(cache)[:30]:
                    del cache[k]
            cache[t] = coarse(F.get(t)[1])
        return cache[t]

    # ---------------- A + D: genesis / decay maps -----------------
    G = defaultdict(lambda: np.zeros((h, w)))      # counts per key: (sector, regime, "gen"/"gopp"/"dec"/"dopp"/"wet")
    origins = [t for t in times if t.minute % 10 == 0 and all(t + k * FIVE in have for k in range(-6, 7))]
    print(len(origins), "origins", flush=True)
    t1 = time.time(); used = 0
    regime_of = {}
    upslope_bins = np.array([-np.inf, -0.004, -0.001, 0.001, 0.004, np.inf])
    up_stats = defaultdict(lambda: np.zeros((len(upslope_bins) - 1, 4)))     # per sector: gen, gopp, dec, dopp
    for k, t0 in enumerate(origins):
        c0 = C(t0)
        if (c0[inside] >= WET).mean() < 0.005:
            continue
        past = [(t0 + j * FIVE, F.get(t0 + j * FIVE)[1]) for j in range(-6, 1)]
        m._PAIR.clear()
        U, V, _, (cy, cx) = m.motion_field(past)
        rad = em.Field(U, V, np.array(cy), np.array(cx), m.STRIDE)
        nw = em.nwp_at(wind, t0)
        if nw is None:
            continue
        x, y = fx.ravel().copy(), fy.ravel().copy()
        for _ in range(LEAD):
            a = rad.at(x, y); b = nw.at(x, y)
            x, y = x - (a[0] + b[0]) / 2, y - (a[1] + b[1]) / 2
        xi = np.clip(np.rint(x / DS - 0.5).astype(int), 0, w - 1); yi = np.clip(np.rint(y / DS - 0.5).astype(int), 0, h - 1)
        adv = c0[yi, xi].reshape(h, w)
        out = ((x < 0) | (y < 0) | (x > 939) | (y > 939)).reshape(h, w)
        obs = C(t0 + timedelta(minutes=LEAD))
        aw, ow = adv >= WET, obs >= WET
        aw_near = ndimage.binary_dilation(aw, near); ow_near = ndimage.binary_dilation(ow, near)
        ok = inside & ~out
        gen = ok & ow & ~aw_near; gopp = ok & ~aw_near
        dec = ok & aw & ~ow_near; dopp = ok & aw
        # wind (where it comes from) over the radar area
        u7, v7 = nw.at(np.array([rpx]), np.array([rpy]))      # px/min, y down
        frm = (math.degrees(math.atan2(-u7[0], v7[0])) + 360) % 360
        sec = SECTORS[int((frm + 22.5) // 45) % 8]
        # regime: share of the rain in the biggest connected rain area
        lab, nl = ndimage.label((c0 >= WET) & inside)
        sizes = np.bincount(lab.ravel())[1:] if nl else np.array([0])
        share = sizes.max() / max(sizes.sum(), 1)
        reg = "band" if share >= 0.5 and sizes.max() * KM * KM >= 1000 else "scattered"
        regime_of[t0] = reg
        half = "odd" if t0.day % 2 else "even"
        for key in (("all", "all", half), (sec, "all", half), ("all", reg, half)):
            G[key + ("gen",)] += gen; G[key + ("gopp",)] += gopp
            G[key + ("dec",)] += dec; G[key + ("dopp",)] += dopp
            G[key + ("n",)] += ok
        # upslope component of the wind (m/s along the slope direction, per m of rise per m)
        uk = (u7[0] / 60 * 0.595 * 1000)                       # m/s east
        vk = (-v7[0] / 60 * 0.595 * 1000)                      # m/s north
        ups = uk * gx_ + vk * (-gy_)                           # wind . grad(h): >0 blowing uphill
        bi = np.digitize(ups, upslope_bins) - 1
        land = SEA < 0.5
        for b_ in range(len(upslope_bins) - 1):
            sel = (bi == b_) & land
            up_stats[sec][b_] += [(gen & sel).sum(), (gopp & sel).sum(), (dec & sel).sum(), (dopp & sel).sum()]
            up_stats["all"][b_] += [(gen & sel).sum(), (gopp & sel).sum(), (dec & sel).sum(), (dopp & sel).sum()]
        used += 1
        if k % 100 == 0:
            print(f"  maps {k}/{len(origins)} ({time.time() - t1:.0f}s)", flush=True)
    print(f"maps: {used} forecasts", flush=True)

    # ---------------- B + C: cell tracking -----------------
    tracks, alive, nid = {}, {}, 0
    births_rel, births_rand = [], []
    rs = np.random.default_rng(0)
    prev_t, prev_cells = None, None
    t1 = time.time()
    for k, t in enumerate(times):
        c = C(t)
        lab, nl = ndimage.label((c >= CELL) & inside)
        idx = ndimage.find_objects(lab)
        cells = []
        for j in range(nl):
            msk = lab[idx[j]] == j + 1
            area = int(msk.sum())
            if area < CELL_MIN:
                continue
            vals = c[idx[j]][msk]
            yy, xx = np.nonzero(msk); yy = yy + idx[j][0].start; xx = xx + idx[j][1].start
            edge = (rng[yy, xx] > 145).any()
            cells.append(dict(lab=j + 1, area=area, mx=float(vals.max()), cy=yy.mean(), cx=xx.mean(), edge=edge, yy=yy, xx=xx))
        cont = prev_t is not None and t - prev_t == FIVE
        ids, split = {}, set()
        if cont:
            # move the previous cells 5 minutes along the motion and see which new cell they land on
            m._PAIR.clear()
            past = [(prev_t + j * FIVE, F.get(prev_t + j * FIVE)[1]) for j in range(-6, 1) if prev_t + j * FIVE in have]
            if len(past) >= 3:
                U, V, _, (cy, cx) = m.motion_field(past); rad = em.Field(U, V, np.array(cy), np.array(cx), m.STRIDE)
            else:
                rad = None
            nw = em.nwp_at(wind, prev_t)
            claims = defaultdict(list)
            for pc in prev_cells:
                px_, py_ = (pc["xx"] + .5) * DS, (pc["yy"] + .5) * DS
                vx = vy = 0
                if rad is not None and nw is not None:
                    a = rad.at(np.array([pc["cx"] * DS]), np.array([pc["cy"] * DS])); b = nw.at(np.array([pc["cx"] * DS]), np.array([pc["cy"] * DS]))
                    vx, vy = (a[0][0] + b[0][0]) / 2 * 5, (a[1][0] + b[1][0]) / 2 * 5
                nx = np.clip(np.rint((px_ + vx) / DS - .5).astype(int), 0, w - 1); ny = np.clip(np.rint((py_ + vy) / DS - .5).astype(int), 0, h - 1)
                hit = lab[ny, nx]; hit = hit[hit > 0]
                if hit.size:
                    claims[int(np.bincount(hit).argmax())].append((pc["area"], pc["id"]))
            used_ids, split = set(), set()
            for cc in sorted(cells, key=lambda e: -e["area"]):
                if claims.get(cc["lab"]):
                    tid = max(claims[cc["lab"]])[1]          # the biggest predecessor continues
                    if tid in used_ids:
                        split.add(cc["lab"])                 # a piece split off an existing cell: not a birth
                    else:
                        ids[cc["lab"]] = tid; used_ids.add(tid)
            # ended tracks: predecessors that nobody continued
            cont_ids = set(ids.values())
            for pc in prev_cells:
                if pc["id"] not in cont_ids:
                    tracks[pc["id"]]["end"] = "died"
        else:
            for pc in (prev_cells or []):
                tracks[pc["id"]]["end"] = "gap"
        u7 = v7 = None
        nw0 = em.nwp_at(wind, t)
        for cc in cells:
            if cc["lab"] in ids:
                cc["id"] = ids[cc["lab"]]
            else:
                nid += 1; cc["id"] = nid
                tracks[nid] = {"birth": "split" if cc["lab"] in split else "born" if cont else "gap", "t0": t, "series": [], "day": t.day}
                # where it was born relative to the cells that were already there (C)
                if cont and cc["lab"] not in split and not cc["edge"] and nw0 is not None:
                    olds = [pc for pc in cells if pc["lab"] in ids]
                    a = nw0.at(np.array([cc["cx"] * DS]), np.array([cc["cy"] * DS]))
                    ang = math.atan2(-a[1][0], a[0][0])          # wind blowing towards (east=0, north=90), math axes
                    def rel(y0, x0):
                        if not olds:
                            return None
                        d = [((x0 - pc["cx"]) * KM, -(y0 - pc["cy"]) * KM) for pc in olds]   # east, north from old cell
                        dx, dy = min(d, key=lambda e: e[0] ** 2 + e[1] ** 2)
                        along = dx * math.cos(ang) + dy * math.sin(ang)          # >0: ahead (downwind) of the old cell
                        across = -dx * math.sin(ang) + dy * math.cos(ang)        # >0: left of the wind
                        return math.hypot(dx, dy), along, across
                    r = rel(cc["cy"], cc["cx"])
                    if r:
                        births_rel.append(r)
                        # random places in the range, not on rain, at the same time
                        dry = np.argwhere(inside & (c < WET) & (rng <= 140))
                        for q in dry[rs.integers(0, len(dry), 5)]:
                            rr = rel(q[0], q[1])
                            if rr:
                                births_rand.append(rr)
            tracks[cc["id"]]["series"].append((cc["area"], cc["mx"], cc["edge"], regime_of.get(t.replace(minute=t.minute // 10 * 10))))
        prev_cells, prev_t = cells, t
        if k % 500 == 0:
            print(f"  cells {k}/{len(times)} ({time.time() - t1:.0f}s), tracks {nid}", flush=True)
    for pc in (prev_cells or []):
        tracks[pc["id"]].setdefault("end", "gap")

    report(args.out, G, up_stats, tracks, births_rel, births_rand, Hh, SEA, coast_km, inside, regime_of)


def rate(G, key, a, b, smooth=2):
    num, den = G.get(key + (a,)), G.get(key + (b,))
    if num is None:
        return None, None
    return ndimage.gaussian_filter(num, smooth), ndimage.gaussian_filter(den, smooth)


def report(out, G, up_stats, tracks, births_rel, births_rand, Hh, SEA, coast_km, inside, regime_of):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lines = []
    P = lambda *a: (print(*a), lines.append(" ".join(str(x) for x in a)))
    def pair(sec, reg, a, b):
        res = {}
        for half in ("odd", "even"):
            num, den = rate(G, (sec, reg, half), a, b)
            res[half] = (num, den)
        return res
    P("\n=== A. fixed places where rain forms / dies (30 minutes ahead) ===")
    P("odd-vs-even-day correlation of the smoothed rate maps, where both halves had enough chances (0 = noise, 1 = fixed):")
    figs = []
    for sec in ["all"] + SECTORS:
        for what, a, b in (("forms", "gen", "gopp"), ("dies", "dec", "dopp")):
            r = pair(sec, "all", a, b)
            (n1, d1), (n2, d2) = r["odd"], r["even"]
            if n1 is None or n2 is None:
                continue
            nmin = 30 if a == "gen" else 15
            ok = inside & (d1 >= nmin) & (d2 >= nmin)
            if ok.sum() < 200:
                continue
            r1, r2 = n1[ok] / d1[ok], n2[ok] / d2[ok]
            cor = np.corrcoef(r1, r2)[0, 1]
            tot = (G[(sec, "all", "odd", a)] + G[(sec, "all", "even", a)]).sum()
            P(f"  wind from {sec:<3} rain {what:<5}: correlation {cor:5.2f}  over {ok.sum()} cells of 2.4 km, {int(tot)} events, "
              f"mean rate {100 * (n1.sum() + n2.sum()) / max(d1.sum() + d2.sum(), 1):.2f}%")
            if what == "forms" or sec == "all":
                figs.append((sec, what, (n1 + n2) / np.maximum(d1 + d2, 1e-9), ok | (inside & (d1 + d2 >= 2 * nmin))))
    # maps
    sel = [f for f in figs if f[0] == "all"] + [f for f in figs if f[0] != "all" and f[1] == "forms"]
    if sel:
        ncol = 3; nrow = math.ceil(len(sel) / ncol)
        fig, axs = plt.subplots(nrow, ncol, figsize=(5 * ncol, 5 * nrow))
        for ax, (sec, what, r, ok) in zip(np.ravel(axs), sel):
            im = ax.imshow(np.where(ok, r * 100, np.nan), cmap="magma_r" if what == "forms" else "viridis_r", vmin=0,
                           vmax=np.nanpercentile(np.where(ok, r * 100, np.nan), 98))
            ax.contour(Hh, levels=[0.3, 0.6, 0.9], colors="k", linewidths=0.5, alpha=.6)
            ax.contour(SEA, levels=[0.5], colors="b", linewidths=0.8)
            ax.set_title(f"rain {what} (% per 30 min), wind from {sec}"); ax.set_xticks([]); ax.set_yticks([])
            plt.colorbar(im, ax=ax, fraction=.046)
        for ax in np.ravel(axs)[len(sel):]:
            ax.axis("off")
        plt.tight_layout(); plt.savefig(os.path.join(out, "genesis_maps.png"), dpi=80); plt.close()

    P("\nrain forming / dying by ground (all winds; % of chances):")
    num_g = G[("all", "all", "odd", "gen")] + G[("all", "all", "even", "gen")]; den_g = G[("all", "all", "odd", "gopp")] + G[("all", "all", "even", "gopp")]
    num_d = G[("all", "all", "odd", "dec")] + G[("all", "all", "even", "dec")]; den_d = G[("all", "all", "odd", "dopp")] + G[("all", "all", "even", "dopp")]
    for name, msk in (("sea, >20 km out", inside & (coast_km < -20)), ("sea, near coast", inside & (coast_km < 0) & (coast_km >= -20)),
                      ("coastal plain <15 km", inside & (coast_km >= 0) & (coast_km < 15) & (Hh < 0.2)),
                      ("land below 200 m", inside & (coast_km >= 15) & (Hh < 0.2)), ("hills 200-500 m", inside & (Hh >= 0.2) & (Hh < 0.5)),
                      ("mountains >500 m", inside & (Hh >= 0.5))):
        P(f"  {name:<22} forms {100 * num_g[msk].sum() / max(den_g[msk].sum(), 1):5.2f}%   dies {100 * num_d[msk].sum() / max(den_d[msk].sum(), 1):5.1f}%")
    P("\nrain forming / dying on land by the wind's push up or down the slope (700 hPa wind . slope):")
    names = ["strong downslope (lee)", "downslope", "flat", "upslope", "strong upslope"]
    for sec in ["all"] + SECTORS:
        s = up_stats.get(sec)
        if s is None or s[:, 1].sum() < 1e5:
            continue
        P(f"  wind from {sec}: " + " | ".join(f"{nm} forms {100 * a / max(b, 1):.2f}% dies {100 * c / max(d, 1):.0f}%" for nm, (a, b, c, d) in zip(names, s)))

    # ---------------- B ----------------
    P("\n=== B. rain cells (>= 1 mm/h, >= 11 km2, followed every 5 minutes) ===")
    full = [tr for tr in tracks.values() if tr["birth"] == "born" and tr.get("end") == "died" and not any(e for _, _, e, _ in tr["series"])]
    life = np.array([5 * len(tr["series"]) for tr in full])
    P(f"{len(tracks)} cells followed, {len(full)} seen from birth to death inside the range")
    if len(life):
        P(f"  life: median {np.median(life):.0f} min, 25-75% {np.percentile(life, 25):.0f}-{np.percentile(life, 75):.0f}, 90% {np.percentile(life, 90):.0f};"
          f" share living <=10 min {100 * (life <= 10).mean():.0f}%, >=60 min {100 * (life >= 60).mean():.0f}%")
        for reg in ("band", "scattered"):
            lr = np.array([5 * len(tr["series"]) for tr in full if tr["series"][0][3] == reg])
            if len(lr):
                P(f"  {reg:<9}: {len(lr)} cells, median life {np.median(lr):.0f} min, 75% {np.percentile(lr, 75):.0f}")
        by_size = [(np.max([a for a, *_ in tr["series"]]) * KM * KM, 5 * len(tr["series"])) for tr in full]
        for lo, hi in ((0, 30), (30, 100), (100, 300), (300, 1e9)):
            l2 = [L for s, L in by_size if lo <= s < hi]
            if l2:
                P(f"  biggest size {lo:g}-{hi:g} km2: {len(l2)} cells, median life {np.median(l2):.0f} min")
    # survival 30 minutes on, from age / trend / size, honest: tables from odd days scored on even days and back
    rows = []
    for tr in tracks.values():
        if tr["birth"] != "born":
            continue
        S = tr["series"]; L = len(S); end_known = tr.get("end") == "died"
        for i in range(2, L):
            if any(e for _, _, e, _ in S[:i + 1]):
                break
            alive30 = i + 6 < L
            if not alive30 and not end_known:
                continue
            age = 5 * i
            tr_a = S[i][0] / max(S[i - 2][0], 1); tr_m = S[i][1] / max(S[i - 2][1], .1)
            rows.append((tr["day"] % 2, age, tr_a, tr_m, S[i][0] * KM * KM, S[i][1], alive30))
    if rows:
        R = np.array(rows, dtype=float)
        y = R[:, 6]
        ab = np.digitize(R[:, 1], [15, 30, 60]); tb = np.digitize(R[:, 2], [0.7, 0.95, 1.05, 1.4])
        sb = np.digitize(R[:, 4], [30, 100, 300]); ib = np.digitize(R[:, 5], [3, 8, 20])
        P(f"\nsurvival 30 minutes later: {len(R)} cases, base rate {100 * y.mean():.0f}%")
        for nm, b, labels in (("age", ab, ["10 min", "15-25", "30-55", "60+"]), ("area trend (last 10 min)", tb, ["shrinking fast", "shrinking", "steady", "growing", "growing fast"]),
                              ("size", sb, ["<30 km2", "30-100", "100-300", "300+"]), ("peak rain", ib, ["<3 mm/h", "3-8", "8-20", "20+"])):
            P(f"  by {nm}: " + ", ".join(f"{lb} {100 * y[b == q].mean():.0f}% (n={int((b == q).sum())})" for q, lb in enumerate(labels) if (b == q).sum() >= 30))
        key = ab * 1000 + tb * 100 + sb * 10 + ib
        def skill(keys):
            bs, bs0 = 0, 0
            for half in (0, 1):
                tr_ = R[:, 0] == half; te = ~tr_
                base = y[tr_].mean(); tab = {}
                for kk in np.unique(keys[tr_]):
                    s_ = keys[tr_] == kk
                    tab[kk] = (y[tr_][s_].sum() + 10 * base) / (s_.sum() + 10)
                p = np.array([tab.get(kk, base) for kk in keys[te]])
                bs += ((p - y[te]) ** 2).sum(); bs0 += ((base - y[te]) ** 2).sum()
            return 1 - bs / bs0
        P("  how much each tells (Brier skill vs the base rate, learned on half the days, scored on the other half; 0 = nothing):")
        for nm, kk in (("age", ab), ("area trend", tb), ("size", sb), ("peak rain", ib), ("size+peak", sb * 10 + ib),
                       ("size+peak+trend", sb * 100 + ib * 10 + tb)):
            P(f"    {nm:<16} {skill(kk):.3f}")
        # all together, as a logistic regression on the logs (fewer numbers to learn than a big table)
        X = np.column_stack([np.ones(len(R)), np.log(R[:, 1]), np.log(R[:, 2]), np.log(R[:, 3]), np.log(R[:, 4]), np.log(R[:, 5])])
        def logit(Xt, yt):
            b = np.zeros(Xt.shape[1])
            for _ in range(30):
                p_ = 1 / (1 + np.exp(-Xt @ b)); W_ = p_ * (1 - p_) + 1e-6
                b += np.linalg.solve(Xt.T @ (Xt * W_[:, None]) + 1e-3 * np.eye(len(b)), Xt.T @ (yt - p_))
            return b
        bs = bs0 = 0
        for half in (0, 1):
            tr_ = R[:, 0] == half; te = ~tr_
            b = logit(X[tr_], y[tr_]); p_ = 1 / (1 + np.exp(-X[te] @ b))
            bs += ((p_ - y[te]) ** 2).sum(); bs0 += ((y[tr_].mean() - y[te]) ** 2).sum()
        P(f"    all five (logistic: age, area trend, rain trend, size, peak) {1 - bs / bs0:.3f}")

    # ---------------- C ----------------
    P("\n=== C. where new cells are born, relative to the nearest existing cell (wind = 700 hPa) ===")
    if births_rel:
        B = np.array(births_rel); Rn = np.array(births_rand)
        for nm, A in (("new cells", B), ("random dry places", Rn)):
            d = A[:, 0]
            P(f"  {nm:<17}: n={len(A)}, within 10 km {100 * (d < 10).mean():.0f}%, 10-25 {100 * ((d >= 10) & (d < 25)).mean():.0f}%, "
              f"25-50 {100 * ((d >= 25) & (d < 50)).mean():.0f}%, 50+ {100 * (d >= 50).mean():.0f}%")
        for nm, A in (("new cells", B), ("random dry places", Rn)):
            c = A[A[:, 0] < 30]
            if len(c):
                ah = c[:, 1] > np.abs(c[:, 2]); bh = -c[:, 1] > np.abs(c[:, 2]); lf = c[:, 2] >= np.abs(c[:, 1]); rt = -c[:, 2] > np.abs(c[:, 1])
                P(f"  {nm:<17} (within 30 km): ahead {100 * ah.mean():.0f}%, behind {100 * bh.mean():.0f}%, left flank {100 * lf.mean():.0f}%, right flank {100 * rt.mean():.0f}%")
        fig, axs = plt.subplots(1, 2, figsize=(10, 5))
        for ax, (nm, A) in zip(axs, (("new cells", B), ("random dry places", Rn))):
            c = A[A[:, 0] < 50]
            ax.hist2d(c[:, 1], c[:, 2], bins=25, range=[[-50, 50], [-50, 50]], density=True, cmap="Blues")
            ax.set_title(f"{nm}: position vs nearest old cell (km)\nx: ahead(+)/behind(-) the wind, y: left(+)/right(-)")
            ax.axhline(0, c="k", lw=.5); ax.axvline(0, c="k", lw=.5)
        plt.tight_layout(); plt.savefig(os.path.join(out, "births.png"), dpi=80); plt.close()

    # ---------------- D ----------------
    P("\n=== D. organised band vs scattered showers ===")
    regs = list(regime_of.values())
    P(f"  forecasts: band {regs.count('band')}, scattered {regs.count('scattered')}")
    for reg in ("band", "scattered"):
        num_g = G[("all", reg, "odd", "gen")] + G[("all", reg, "even", "gen")]; den_g = G[("all", reg, "odd", "gopp")] + G[("all", reg, "even", "gopp")]
        num_d = G[("all", reg, "odd", "dec")] + G[("all", reg, "even", "dec")]; den_d = G[("all", reg, "odd", "dopp")] + G[("all", reg, "even", "dopp")]
        P(f"  {reg:<9}: rain forms {100 * num_g.sum() / max(den_g.sum(), 1):.2f}% of dry chances, dies {100 * num_d.sum() / max(den_d.sum(), 1):.1f}% of rainy ones (30 min)")
    open(os.path.join(out, "report.txt"), "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
