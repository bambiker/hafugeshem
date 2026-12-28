"""Forecast verification, shared by the live build (build.py) and the month backfill (backfill.py).

verify_each(frames, snaps) forecasts from every frame that has 30 minutes of history and scores each method
against what the radar showed 5..60 minutes later; summarise() turns summed counts into percentages.
"""
import glob, json, os
from datetime import timedelta
import numpy as np
import nowcast as n
import nowcast2 as m
import nwp
import decay
import growth
import dl

LEADS = list(range(5, 61, 5))
# adv/per: forecast and persistence on a dense grid of radar pixels where it rained lately.
# g_adv/g_per/g_nwp: the same plus ECMWF, on the 0.25° ECMWF grid, so the three are compared on the same points.
KEYS = ["adv", "per", "dec", "g_adv", "g_per", "g_nwp", "g_dec", "gro", "g_gro", "nb", "g_nb", "smo", "g_smo", "dl", "g_dl"]   # dec: experimental small-cell decay
zero = lambda: [[0, 0, 0] for _ in LEADS]
REPLAY_BEFORE = "2026-12-23"  # days before this are read from the replay (backfill.py) when it has them: they were
                              # scored live on another radar image (to 14/12) or with the old rain limit (0.2, to 22/12)


# The success rates are for land only, in the area of the ECMWF points (Israel and its surroundings): over the sea and at
# the far edges the radar sees more false echoes, and nobody plans a break there. Files under stats/land/.
SEA = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "terrain.npz"))["sea"]    # share of sea, 4 px cells


def on_land(xs, ys, w=940, h=940):
    """Which pixels are on land and inside the box of the ECMWF points."""
    x0, y0 = n.to_px(max(nwp.LATS), min(nwp.LONS), w, h); x1, y1 = n.to_px(min(nwp.LATS), max(nwp.LONS), w, h)
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    i = np.clip(ys / h * SEA.shape[0], 0, SEA.shape[0] - 1).astype(int); j = np.clip(xs / w * SEA.shape[1], 0, SEA.shape[1] - 1).astype(int)
    e = 1e-6
    return (SEA[i, j] < 0.5) & (xs >= x0 - e) & (xs <= x1 + e) & (ys >= y0 - e) & (ys <= y1 + e)


# ---------------- verification helpers ----------------
def sample_many(U, V, cy, cx, xs, ys):
    """Vectorised bilinear interpolation of the tile field at many pixels."""
    fy = np.clip((ys - cy[0]) / m.STRIDE, 0, len(cy) - 1.0001); fx = np.clip((xs - cx[0]) / m.STRIDE, 0, len(cx) - 1.0001)
    i, j = fy.astype(int), fx.astype(int); ay, ax = fy - i, fx - j
    bl = lambda A: (A[i, j] * (1 - ay) * (1 - ax) + A[i + 1, j] * ay * (1 - ax) +
                    A[i, j + 1] * (1 - ay) * ax + A[i + 1, j + 1] * ay * ax)
    return bl(U), bl(V)


def box_mean(f, xs, ys, r=2):
    """Mean rain in a (2r+1)^2 box around each point; NaN outside the image."""
    h, w = f.shape
    xi, yi = np.rint(xs).astype(int), np.rint(ys).astype(int)
    inside = (xi >= r) & (yi >= r) & (xi < w - r) & (yi < h - r)
    res = np.full(xs.shape, np.nan)
    c = np.pad(f, 1).cumsum(0).cumsum(1)    # integral image
    x0, x1, y0, y1 = xi[inside] - r, xi[inside] + r + 1, yi[inside] - r, yi[inside] + r + 1
    res[inside] = (c[y1, x1] - c[y0, x1] - c[y1, x0] + c[y0, x0]) / (2 * r + 1) ** 2
    return np.round(res, 4)                 # a box full of 0.1 is 0.1, not 0.0999999


# area method: rain if the share of wet pixels within NB_R(lead) of the trajectory origin passes NB_T(lead)
NB_R = {5: 2, 10: 4, 15: 6, 20: 6, 25: 8, 30: 10, 35: 10, 40: 13, 45: 16, 50: 20, 55: 25, 60: 30}
NB_T = lambda lead: 0.4 if lead <= 15 else 0.3 if lead <= 35 else 0.2
SMOOTH_FRAMES, SMOOTH_PASSES = 13, 3       # smoothed motion: the last hour, smoothed more in space


DL = dl.Model()


def verify_each(allf, snaps, only=None, points=None, lean=False):
    """For every frame that has 30 minutes of history, forecast up to 60 minutes ahead and compare with
    what the radar then showed. Returns {origin_time: {"adv": [[hit, miss, false_alarm] per lead],
    "per": [...], "complete": bool}}. "adv" is the forecast, "per" is persistence ("what was, will be").
    Points: a grid over the land (on_land) where the radar saw rain lately; dry-dry points don't enter the score.
    only: score just these origin times (the backfill replays the live build's windows).
    points: (xs, ys) in pixels, to score there instead.
    lean: only the lines the site draws, without the experimental methods (much faster, for the backfill)."""
    cover = np.max([f for _, f in allf], 0) >= m.RAIN_MM
    gy, gx = np.mgrid[100:840:6, 100:840:6]
    sel = cover[gy, gx] & on_land(gx, gy, cover.shape[1], cover.shape[0])
    xs0, ys0 = gx[sel].astype(float), gy[sel].astype(float)
    if points is not None:
        xs0, ys0 = (np.asarray(v, float) for v in points)
    times = [t for t, _ in allf]
    h, w = allf[-1][1].shape
    gpx = np.array([n.to_px(la, lo, w, h) for la, lo in nwp.POINTS])
    gx0, gy0 = gpx[:, 0], gpx[:, 1]
    gland = on_land(gx0, gy0, w, h)
    res = {}
    dc = decay.Decay(sample_many, m.RAIN_MM)
    gr = growth.Growth(sample_many, m.RAIN_MM)
    for i in range(6, len(allf) - 1):
        t0, f0 = allf[i]
        if only is not None and t0 not in only:
            continue
        past = allf[i - 6:i + 1]
        U, V, _, (cy, cx) = m.motion_field(past)
        if not lean:
            dc.prepare(past, U, V, cy, cx)
            gr.prepare(allf[max(0, i - 12):i + 1], U, V, cy, cx)    # growth/decay places from the last hour
        acc, gacc = np.zeros_like(xs0), np.zeros_like(gx0)
        if not lean:
            Us, Vs, _, _ = m.motion_field(allf[max(0, i - SMOOTH_FRAMES + 1):i + 1], passes=SMOOTH_PASSES)
        sx, sy, sgx, sgy = xs0.copy(), ys0.copy(), gx0.copy(), gy0.copy()
        wet0 = (f0 >= m.RAIN_MM).astype(float)
        # learned model (experimental): probability maps on the coarse grid for every lead, from t0, t0-5, t0-10
        dlp = {}
        if DL.ok and i >= 2:
            feats = dl.features({lag: allf[i - lag // 5][1] for lag in dl.LAGS}, U, V, cy, cx, sample_many,
                                use_terrain=DL.terrain)
            dlp = {L: DL.prob(x) for L, x in feats.items()}

        def dl_fc(X, Y, lead):
            if lead not in dlp:
                return np.full(X.shape, np.nan)
            P = dlp[lead]; hh, ww = P.shape
            xi, yi = (X // dl.DS).astype(int), (Y // dl.DS).astype(int)
            ok_ = (xi >= 0) & (yi >= 0) & (xi < ww) & (yi < hh)
            out = np.full(X.shape, np.nan)
            out[ok_] = (P[yi[ok_], xi[ok_]] >= DL.thr[lead]) * 1e3
            return out
        nb_fc = lambda X, Y, lead: np.where(np.isnan(p := box_mean(wet0, X, Y, NB_R[lead])), np.nan, (p >= NB_T(lead)) * 1e3)
        counts = {k: zero() for k in KEYS}
        xs, ys = xs0.copy(), ys0.copy()
        gx, gy = gx0.copy(), gy0.copy()
        complete, has_nwp = True, False
        for minute in range(1, LEADS[-1] + 1):
            if not lean:
                acc += gr.rate(xs, ys); gacc += gr.rate(gx, gy)        # growth met along the way
            vx, vy = sample_many(U, V, cy, cx, xs, ys)
            xs, ys = xs - vx, ys - vy
            vx, vy = sample_many(U, V, cy, cx, gx, gy)
            gx, gy = gx - vx, gy - vy
            if not lean:
                vx, vy = sample_many(Us, Vs, cy, cx, sx, sy); sx, sy = sx - vx, sy - vy
                vx, vy = sample_many(Us, Vs, cy, cx, sgx, sgy); sgx, sgy = sgx - vx, sgy - vy
            if minute not in LEADS:
                continue
            target = t0 + timedelta(minutes=minute)
            if target not in times:
                complete = False
                continue
            fobs = allf[times.index(target)][1]
            obs = box_mean(fobs, xs0, ys0)
            k = LEADS.index(minute)

            def add(key, o_mm, fc_bool_or_mm, is_bool=False):
                fcv = np.array([np.nan if v is None else float(v) for v in fc_bool_or_mm]) if is_bool else fc_bool_or_mm
                ok_ = ~np.isnan(o_mm) & ~np.isnan(fcv)
                o = o_mm[ok_] >= m.RAIN_MM
                f_ = fcv[ok_] >= (0.5 if is_bool else m.RAIN_MM)
                c = counts[key][k]
                c[0] += int((o & f_).sum()); c[1] += int((o & ~f_).sum()); c[2] += int((~o & f_).sum())

            add("adv", obs, box_mean(f0, xs, ys))
            add("per", obs, box_mean(f0, xs0, ys0))
            add("nb", obs, nb_fc(xs, ys, minute))
            if not lean:
                dfield, dthr = dc.field(minute)
                as_rain = lambda v: np.where(np.isnan(v), np.nan, (v >= dthr).astype(float) * 1e3)   # >= RAIN_MM when wet
                add("dec", obs, as_rain(box_mean(dfield, xs, ys)))
                add("gro", obs, gr.wet(box_mean(f0, xs, ys), acc))
                add("smo", obs, box_mean(f0, sx, sy))
            add("dl", obs, dl_fc(xs0, ys0, minute))
            ecm, model = nwp.rain_at(snaps, t0, target, m.RAIN_MM)
            if ecm is not None:
                has_nwp = True
                gobs = box_mean(fobs, gx0, gy0)
                gok = np.array([v is not None for v in ecm]) & gland
                gobs = np.where(gok, gobs, np.nan)          # the same points for all three
                add("g_adv", gobs, box_mean(f0, gx, gy))
                add("g_per", gobs, box_mean(f0, gx0, gy0))
                add("g_nwp", gobs, ecm, is_bool=True)
                add("g_nb", gobs, nb_fc(gx, gy, minute))
                if not lean:
                    add("g_dec", gobs, as_rain(box_mean(dfield, gx, gy)))
                    add("g_gro", gobs, gr.wet(box_mean(f0, gx, gy), gacc))
                    add("g_smo", gobs, box_mean(f0, sgx, sgy))
                add("g_dl", gobs, dl_fc(gx0, gy0, minute))
                counts["model"] = model
        counts["complete"] = complete
        counts["has_nwp"] = has_nwp
        if lean:
            for k in ("dec", "g_dec", "gro", "g_gro", "smo", "g_smo"):
                counts.pop(k)
        res[t0] = counts
    return res


def summarise(groups, label_from, label_to, n_forecasts, land=True):
    """Sum [hit, miss, fa] lists and turn them into % success (CSI), hit rate and false-alarm ratio per lead."""
    tot = {k: zero() for k in KEYS}
    n_nwp = 0
    for g in groups:
        n_nwp += g.get("nwp_forecasts", 1 if g.get("has_nwp") else 0)
        for key in KEYS:
            if key not in g:
                continue
            for k in range(len(LEADS)):
                for j in range(3):
                    tot[key][k][j] += g[key][k][j]
    pct = lambda c: round(100 * c[0] / sum(c), 1) if sum(c) else None
    pod = lambda c: round(100 * c[0] / (c[0] + c[1]), 1) if c[0] + c[1] else None     # rain that we caught
    far = lambda c: round(100 * c[2] / (c[0] + c[2]), 1) if c[0] + c[2] else None     # our "rain" that didn't come
    res = {"leads": LEADS, "forecasts": n_forecasts, "nwp_forecasts": n_nwp, "from": label_from, "to": label_to,
           "land": land,
           "cases": [sum(c) for c in tot["adv"]], "nwp_cases": [sum(c) for c in tot["g_nwp"]]}
    for metric, f in (("csi", pct), ("pod", pod), ("far", far)):
        res[metric] = {name: [f(c) for c in tot[key]] for key, name in
                       (("adv", "advection"), ("per", "persistence"), ("g_adv", "g_advection"),
                        ("g_per", "g_persistence"), ("g_nwp", "g_ecmwf"),
                        ("dec", "decay"), ("g_dec", "g_decay"), ("gro", "growth"), ("g_gro", "g_growth"),
                        ("nb", "area"), ("g_nb", "g_area"), ("smo", "smooth"), ("g_smo", "g_smooth"),
                        ("dl", "learned"), ("g_dl", "g_learned"))}
    # kept for older pages
    res["advection"], res["persistence"] = res["csi"]["advection"], res["csi"]["persistence"]
    return res


# ---------------- accumulated stats (stats branch) ----------------
def load_land(d):
    """Land-only record: (live days, backfilled days, state). The backfill ends where the live record began, so the day
    between them is in both and the counts add up (merge_days)."""
    out = []
    for sub in ("land", os.path.join("land", "backfill")):
        days = {}
        for p in sorted(glob.glob(os.path.join(d, sub, "????-??.json"))):
            with open(p) as fh:
                days.update(json.load(fh)["days"])
        out.append(days)
    p = os.path.join(d, "land", "state.json")
    return out[0], out[1], (json.load(open(p)) if os.path.exists(p) else {})


def merge_days(a, b):
    res = dict(a)
    for day, v in b.items():
        if day not in res:
            res[day] = v
            continue
        e = {k: res[day].get(k, 0) + v.get(k, 0) for k in ("forecasts", "nwp_forecasts")}
        for k in KEYS:
            both = [x[k] for x in (res[day], v) if k in x]
            if both:
                e[k] = np.sum(both, axis=0).tolist()
        res[day] = e
    return res


def load_stats(d):
    days = {}
    for p in sorted(glob.glob(os.path.join(d, "????-??.json"))):
        with open(p) as fh:
            days.update(json.load(fh)["days"])
    # days scored afterwards from the IMS data site's raw files (backfill.py). For the days before
    # REPLAY_BEFORE the replay replaces the live record, so the whole record is on the radar source, the angles and
    # the rain limit the site uses now.
    for p in sorted(glob.glob(os.path.join(d, "backfill", "????-??.json")) +
                    glob.glob(os.path.join(d, "backfill", "overlap-????-??.json"))):
        with open(p) as fh:
            for day, v in json.load(fh)["days"].items():
                if day < REPLAY_BEFORE:
                    days[day] = v
                else:
                    days.setdefault(day, v)
    state_p = os.path.join(d, "state.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}
    return days, state


