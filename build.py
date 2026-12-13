"""Build the static site: latest radar frames, the per-region motion field, and how right the forecast was.

Usage: python3 build.py OUT_DIR [STATS_DIR]

OUT_DIR    gets a copy of web/ plus data/ (frames, nowcast.json, stats.json).
STATS_DIR  (optional) a checkout of the `stats` branch. Verification results of forecasts whose whole
           60 minutes can be checked are added to STATS_DIR/YYYY-MM.json, at most every 15 minutes.
"""
import glob, json, os, shutil, sys
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
import numpy as np
from PIL import Image
import nowcast as n
import nowcast2 as m
import nwp
import decay
import declutter
import growth
import dl
import imsdata

IL = ZoneInfo("Asia/Jerusalem")
LEADS = list(range(5, 61, 5))
# adv/per: forecast and persistence on a dense grid of radar pixels where it rained lately.
# g_adv/g_per/g_nwp: the same plus ECMWF, on the 0.25° ECMWF grid, so the three are compared on the same points.
KEYS = ["adv", "per", "dec", "g_adv", "g_per", "g_nwp", "g_dec", "gro", "g_gro", "nb", "g_nb", "smo", "g_smo", "dl", "g_dl"]   # dec: experimental small-cell decay
zero = lambda: [[0, 0, 0] for _ in LEADS]
STATS_EVERY = timedelta(minutes=15)
TFMT = "%Y-%m-%dT%H:%M:00"

out = sys.argv[1] if len(sys.argv) > 1 else "_site"
stats_dir = sys.argv[2] if len(sys.argv) > 2 else None
here = os.path.dirname(os.path.abspath(__file__))
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(os.path.join(here, "web"), out)
# cache busting: GitHub Pages lets browsers keep files for 10 minutes, so a new index.html could run an old app.js
import hashlib
_ver = hashlib.sha1(open(os.path.join(out, "app.js"), "rb").read()).hexdigest()[:10]
_idx = os.path.join(out, "index.html")
_html = open(_idx).read().replace('src="app.js"', f'src="app.js?v={_ver}"')
with open(_idx, "w") as fh:
    fh.write(_html)
os.makedirs(os.path.join(out, "data"))
now_il = datetime.now(IL).replace(tzinfo=None)
built_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------- radar frames ----------------
# Preferred: the raw rain-rate files on the IMS data site (needs IMS_USER/IMS_PASS; ~10 minutes sooner and exact
# numbers instead of colours). Fallback: the radar image on ims.gov.il. Either way: [(local time, file key, loader)].
CACHE_DIR = os.environ.get("RADAR_CACHE")
KEEP_FRAMES = 24                                   # 2 hours: 90 minutes for the map + history for verification


def web_frames():
    listing = json.loads(n.get(n.BASE + "/he/radar_satellite"))["data"]
    items = sorted([f for f in listing.get("types", {}).get("IMSRadar", []) or [] if f["file_name"].endswith("_0.png")],
                   key=lambda f: f["forecast_time"])
    flag = str(listing.get("rain_radar_is_active", "1")) != "0"
    return flag, [(datetime.strptime(f["forecast_time"], "%Y-%m-%d %H:%M:%S"), os.path.basename(f["file_name"]),
                   (lambda fn=f["file_name"]: n.decode(cached_get(fn)))) for f in items]


def data_site_frames():
    lst = imsdata.listing()
    recent = sorted(t for t in lst if now_il - timedelta(hours=2, minutes=10) <= t <= now_il + timedelta(minutes=5))
    return True, [(t, lst[t], (lambda name=lst[t]: n.quantize(imsdata.decode(imsdata.fetch(name, CACHE_DIR)))))
                  for t in recent[-KEEP_FRAMES:]]


source, flag_on, sources = "ims.gov.il", True, []
if imsdata.configured():
    try:
        flag_on, sources = data_site_frames()
        source = "data site"
    except Exception as e:
        print("IMS data site failed, using ims.gov.il:", e)
if not sources:
    try:
        flag_on, sources = web_frames()
        source = "ims.gov.il"
    except Exception as e:
        if not imsdata.configured():
            raise
        print("ims.gov.il failed too:", e)
newest = sources[-1][0] if sources else None
# Off in summer: IMS says so, or there are no frames, or the newest one is hours old
radar_active = flag_on and newest is not None and now_il - newest < timedelta(hours=3)
print(f"radar source: {source}, {len(sources)} frames, newest {newest}")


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
    return res


# area method: rain if the share of wet pixels within NB_R(lead) of the trajectory origin passes NB_T(lead)
NB_R = {5: 2, 10: 4, 15: 6, 20: 6, 25: 8, 30: 10, 35: 10, 40: 13, 45: 16, 50: 20, 55: 25, 60: 30}
NB_T = lambda lead: 0.4 if lead <= 15 else 0.3 if lead <= 35 else 0.2
ARCHIVE_WET_FRAC = 0.001                    # the rule train_dl.py uses to skip dry origins
SMOOTH_FRAMES, SMOOTH_PASSES = 13, 3       # smoothed motion: the last hour, smoothed more in space


DL = dl.Model()


def verify_each(allf, snaps):
    """For every frame that has 30 minutes of history, forecast up to 60 minutes ahead and compare with
    what the radar then showed. Returns {origin_time: {"adv": [[hit, miss, false_alarm] per lead],
    "per": [...], "complete": bool}}. "adv" is the forecast, "per" is persistence ("what was, will be").
    Points: a grid over the area where the radar saw rain lately; dry-dry points don't enter the score."""
    cover = np.max([f for _, f in allf], 0) >= m.RAIN_MM
    gy, gx = np.mgrid[100:840:6, 100:840:6]
    sel = cover[gy, gx]
    xs0, ys0 = gx[sel].astype(float), gy[sel].astype(float)
    times = [t for t, _ in allf]
    h, w = allf[-1][1].shape
    gpx = np.array([n.to_px(la, lo, w, h) for la, lo in nwp.POINTS])
    gx0, gy0 = gpx[:, 0], gpx[:, 1]
    res = {}
    dc = decay.Decay(sample_many, m.RAIN_MM)
    gr = growth.Growth(sample_many, m.RAIN_MM)
    for i in range(6, len(allf) - 1):
        t0, f0 = allf[i]
        past = allf[i - 6:i + 1]
        U, V, _, (cy, cx) = m.motion_field(past)
        dc.prepare(past, U, V, cy, cx)
        gr.prepare(allf[max(0, i - 12):i + 1], U, V, cy, cx)        # growth/decay places from the last hour
        acc, gacc = np.zeros_like(xs0), np.zeros_like(gx0)
        Us, Vs, _, _ = m.motion_field(allf[max(0, i - SMOOTH_FRAMES + 1):i + 1], passes=SMOOTH_PASSES)
        sx, sy, sgx, sgy = xs0.copy(), ys0.copy(), gx0.copy(), gy0.copy()
        wet0 = (f0 >= m.RAIN_MM).astype(float)
        # learned model (experimental): probability maps on the coarse grid for every lead, from t0, t0-5, t0-10
        dlp = {}
        if DL.ok and i >= 2:
            feats = dl.features({lag: allf[i - lag // 5][1] for lag in dl.LAGS}, U, V, cy, cx, sample_many)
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
            acc += gr.rate(xs, ys); gacc += gr.rate(gx, gy)            # growth met along the way
            vx, vy = sample_many(U, V, cy, cx, xs, ys)
            xs, ys = xs - vx, ys - vy
            vx, vy = sample_many(U, V, cy, cx, gx, gy)
            gx, gy = gx - vx, gy - vy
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
            dfield, dthr = dc.field(minute)
            as_rain = lambda v: np.where(np.isnan(v), np.nan, (v >= dthr).astype(float) * 1e3)   # >= RAIN_MM when wet
            add("dec", obs, as_rain(box_mean(dfield, xs, ys)))
            add("gro", obs, gr.wet(box_mean(f0, xs, ys), acc))
            add("nb", obs, nb_fc(xs, ys, minute))
            add("smo", obs, box_mean(f0, sx, sy))
            add("dl", obs, dl_fc(xs0, ys0, minute))
            ecm, model = nwp.rain_at(snaps, t0, target, m.RAIN_MM)
            if ecm is not None:
                has_nwp = True
                gobs = box_mean(fobs, gx0, gy0)
                gok = np.array([v is not None for v in ecm])
                gobs = np.where(gok, gobs, np.nan)          # the same points for all three
                add("g_adv", gobs, box_mean(f0, gx, gy))
                add("g_per", gobs, box_mean(f0, gx0, gy0))
                add("g_nwp", gobs, ecm, is_bool=True)
                add("g_dec", gobs, as_rain(box_mean(dfield, gx, gy)))
                add("g_gro", gobs, gr.wet(box_mean(f0, gx, gy), gacc))
                add("g_nb", gobs, nb_fc(gx, gy, minute))
                add("g_smo", gobs, box_mean(f0, sgx, sgy))
                add("g_dl", gobs, dl_fc(gx0, gy0, minute))
                counts["model"] = model
        counts["complete"] = complete
        counts["has_nwp"] = has_nwp
        res[t0] = counts
    return res


def summarise(groups, label_from, label_to, n_forecasts):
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
def load_stats(d):
    days = {}
    for p in sorted(glob.glob(os.path.join(d, "????-??.json"))):
        with open(p) as fh:
            days.update(json.load(fh)["days"])
    state_p = os.path.join(d, "state.json")
    state = json.load(open(state_p)) if os.path.exists(state_p) else {}
    return days, state


def record_stats(d, per_origin, days, state):
    """Add complete, not yet recorded forecasts. Returns True if files changed."""
    last = datetime.strptime(state["last_origin"], TFMT) if state.get("last_origin") else None
    if state.get("updated_il") and now_il - datetime.strptime(state["updated_il"], TFMT) < STATS_EVERY:
        return False
    new = sorted(t for t, c in per_origin.items() if c["complete"] and (last is None or t > last))
    if not new:
        return False
    touched = set()
    for t in new:
        day = t.strftime("%Y-%m-%d")
        e = days.setdefault(day, {"forecasts": 0})
        e["forecasts"] += 1
        if per_origin[t].get("has_nwp"):
            e["nwp_forecasts"] = e.get("nwp_forecasts", 0) + 1
        for key in KEYS:
            e.setdefault(key, zero())
            for k in range(len(LEADS)):
                for j in range(3):
                    e[key][k][j] += per_origin[t][key][k][j]
        touched.add(day[:7])
    for month in touched:
        with open(os.path.join(d, month + ".json"), "w") as fh:
            json.dump({"leads": LEADS, "days": {k: v for k, v in sorted(days.items()) if k.startswith(month)}},
                      fh, separators=(",", ":"))
            fh.write("\n")
    state.update(last_origin=new[-1].strftime(TFMT), updated_il=now_il.strftime(TFMT))
    with open(os.path.join(d, "state.json"), "w") as fh:
        json.dump(state, fh, indent=1); fh.write("\n")
    if not os.path.exists(os.path.join(d, "README.md")):
        with open(os.path.join(d, "README.md"), "w") as fh:
            fh.write("# stats\n\nWritten by the site build (build.py). Per day, per lead time (5..60 min): "
                     "[hits, misses, false alarms] for the forecast (adv) and for persistence (per).\n")
    return True


def period_stats(days):
    today = now_il.strftime("%Y-%m-%d")
    week_from = (now_il - timedelta(days=6)).strftime("%Y-%m-%d")
    pick = lambda pred: [v for k, v in days.items() if pred(k)]
    first = min(days) if days else None
    res = {}
    for key, pred, frm in (("today", lambda k: k == today, today), ("week", lambda k: k >= week_from, week_from),
                           ("all", lambda k: True, first)):
        g = pick(pred)
        res[key] = summarise(g, frm, today, sum(x["forecasts"] for x in g)) if g else None
    return res


# ---------------- radar image cache (kept between runs by actions/cache) ----------------
def cached_get(file_name):
    """Radar images never change once published, so download each one only once."""
    if not CACHE_DIR:
        return n.get(n.BASE + file_name)
    os.makedirs(CACHE_DIR, exist_ok=True)
    p = os.path.join(CACHE_DIR, os.path.basename(file_name))
    if os.path.exists(p) and os.path.getsize(p) > 0:
        return open(p, "rb").read()
    data = n.get(n.BASE + file_name)
    with open(p, "wb") as fh:
        fh.write(data)
    return data


def prune_cache(keep):
    if CACHE_DIR and os.path.isdir(CACHE_DIR):
        for f in os.listdir(CACHE_DIR):
            if f not in keep:
                os.remove(os.path.join(CACHE_DIR, f))


# ---------------- build ----------------
days, state = load_stats(stats_dir) if stats_dir else ({}, {})
meta = {"built_utc": built_utc, "radar_active": radar_active, "radar_source": source}

if radar_active:
    allf = []
    for t, key, load in sources:
        try:
            allf.append((t, load()))
        except Exception as e:                    # one missing file should not take the site down
            print(f"skipping frame {t}: {e}")
    if len(allf) < 7 and source == "data site":   # the data site answered the listing but not the files
        print("too few frames from the data site, using ims.gov.il")
        flag_on, sources = web_frames(); source = meta["radar_source"] = "ims.gov.il"
        allf = [(t, load()) for t, key, load in sources]
    mm_levels = sorted(n.CB_MM)                       # 0.1 .. 200

    def levels(f):
        lv = np.zeros(f.shape, np.uint8)
        for i, v in enumerate(mm_levels, start=1):
            lv[f >= v - 1e-6] = i
        return lv

    # clean ground/sea clutter and streaks; learn fixed clutter from dry frames (saved hourly-ish, in the stats branch)
    clutter = declutter.Clutter(stats_dir, allf[-1][1].shape)
    for t, f in allf:
        clutter.learn(t.strftime(TFMT), f)
    if getattr(clutter, "learned", 0) and (now_il.minute < 5 or clutter.n < 2):   # save about once an hour
        clutter.save()
    print(f"clutter: {clutter.n:.0f} dry frames (fading), {getattr(clutter, 'learned', 0)} new, {int(clutter.mask().sum())} px masked")
    raw = allf
    allf = [(t, clutter.clean(f)) for t, f in allf]
    # archive raw frames (colour-level PNG, ~1-10 KB) for training the learned model, but only around rain:
    # a frame is kept when any frame of the current listing (~1h45) has rain after cleaning, so every rainy
    # spell is saved with the hour or so of radar before and after it. Dry days add nothing.
    arch = os.environ.get("ARCHIVE_DIR")
    if arch:
        wet = any((f >= m.RAIN_MM).mean() > ARCHIVE_WET_FRAC for _, f in allf)
        added = 0
        for t, f in (raw if wet else []):
            fp = os.path.join(arch, f"{t:%Y/%m/%d}", f"{t:%H%M}.png")
            if not os.path.exists(fp):
                os.makedirs(os.path.dirname(fp), exist_ok=True)
                Image.fromarray(levels(f), "L").save(fp, optimize=True); added += 1
        print(f"archive: {added} new frames" + ("" if wet else " (no rain in the listing)"))
    prune_cache({key for _, key, _ in sources})
    fields = allf[-7:]       # the last 30 minutes, for the motion field
    U, V, ok, (cy, cx) = m.motion_field(fields)


    frames = []
    for t, f in allf[-19:]:          # 90 minutes of radar for the map (each frame ~9 KB)
        name = f"rain_{t:%Y%m%d%H%M}.png"
        Image.fromarray(levels(f), "L").save(os.path.join(out, "data", name), optimize=True)
        frames.append({"time": t.strftime(TFMT), "file": "data/" + name})   # Israel local time

    snaps = nwp.update(stats_dir, now_il)
    per_origin = verify_each(allf, snaps)
    origins = sorted(per_origin)
    meta["verification"] = summarise([per_origin[t] for t in origins],
                                     origins[0].strftime(TFMT) if origins else None,
                                     allf[-1][0].strftime(TFMT), len(origins)) if origins else None
    if stats_dir:
        changed = record_stats(stats_dir, per_origin, days, state)
        print("stats:", "updated" if changed else "unchanged", state.get("last_origin"))

    h, w = fields[-1][1].shape
    meta.update({
        "frames": frames,
        "bounds": {"N": n.N, "S": n.S, "E": n.E, "W": n.W},
        "size": [w, h],
        "levels_mm": mm_levels,
        "colors": {str(mm): c for mm, c in n.CBAR},
        "rain_mm": m.RAIN_MM,
        "learned_model": json.loads(DL.info) if DL.ok and DL.info else None,
        "motion": {
            "tile": m.TILE, "stride": m.STRIDE,
            "cy": [float(v) for v in cy], "cx": [float(v) for v in cx],
            "u": np.round(U, 4).tolist(), "v": np.round(V, 4).tolist(),   # px per minute
            "measured": ok.astype(int).tolist(),
        },
    })
    print(f"built {out}: {len(frames)} frames, last {frames[-1]['time']}, motion tiles measured {int(ok.sum())}/{ok.size}")
else:
    meta["radar_last"] = newest.strftime(TFMT) if newest else None
    print(f"built {out}: radar is off (flag={flag_on}, newest frame={newest})")

meta["stats"] = period_stats(days)
with open(os.path.join(out, "data", "nowcast.json"), "w") as fh:
    json.dump(meta, fh, separators=(",", ":"))
