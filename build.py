"""Build the static site: latest radar frames, the per-region motion field, and how right the forecast was.

Usage: python3 build.py OUT_DIR [STATS_DIR]

OUT_DIR    gets a copy of web/ plus data/ (frames, nowcast.json, stats.json).
STATS_DIR  (optional) a checkout of the `stats` branch. Verification results of forecasts whose whole
           60 minutes can be checked are added to STATS_DIR/YYYY-MM.json, at most every 15 minutes.

PHASE      (environment) the live site publishes a new scan first and does the slow work after it:
           fast   what the visitor needs now; the success rates and the higher radar angles are the ones that the
                  "after" build of the previous run left in the radar cache.
           after  not published: reads the new volume file, scores the forecasts, saves stats and radar frames.
           unset  everything in one build.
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
import rainfix
import hybrid

IL = ZoneInfo("Asia/Jerusalem")
STATS_EVERY = timedelta(minutes=15)
TFMT = "%Y-%m-%dT%H:%M:00"

PHASE = os.environ.get("PHASE", "")
_t0 = __import__("time").time()
def step(what):
    print(f"[{__import__('time').time() - _t0:5.1f}s] {what}", flush=True)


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
VERIFIED = os.path.join(CACHE_DIR, "after", "verification.json") if CACHE_DIR else None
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


# ---------------- verification (verify.py) ----------------
AMOUNTS = dl.Model(dl.AMOUNT_PATH)
from verify import LEADS, KEYS, zero, sample_many, box_mean, verify_each, summarise, load_stats, load_land, merge_days, DL
ARCHIVE_WET_FRAC = 0.001                    # the rule train_dl.py uses to skip dry origins
from verify import SMOOTH_FRAMES, SMOOTH_PASSES


# ---------------- accumulated stats (stats branch) ----------------
def record_stats(d, per_origin, days, state):
    """Add complete, not yet recorded forecasts. Returns True if files changed."""
    last = datetime.strptime(state["last_origin"], TFMT) if state.get("last_origin") else None
    if state.get("updated_il") and now_il - datetime.strptime(state["updated_il"], TFMT) < STATS_EVERY:
        return False
    new = sorted(t for t, c in per_origin.items() if c["complete"] and (last is None or t > last))
    if not new:
        return False
    d = os.path.join(d, "land"); os.makedirs(d, exist_ok=True)
    state.setdefault("first_origin", new[0].strftime(TFMT))      # the backfill scores what came before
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
            fh.write("# Success rates on land\n\nWritten by the site build (build.py). Per day, per lead time (5..60 min): "
                     "[hits, misses, false alarms] for the forecast (adv) and for persistence (per).\n")
    return True


def period_stats(days, land=True):
    today = now_il.strftime("%Y-%m-%d")
    week_from = (now_il - timedelta(days=6)).strftime("%Y-%m-%d")
    pick = lambda pred: [v for k, v in days.items() if pred(k)]
    first = min(days) if days else None
    res = {}
    for key, pred, frm in (("today", lambda k: k == today, today), ("week", lambda k: k >= week_from, week_from),
                           ("all", lambda k: True, first)):
        g = pick(pred)
        res[key] = summarise(g, frm, today, sum(x["forecasts"] for x in g), land) if g else None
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
            if f not in keep and os.path.isfile(os.path.join(CACHE_DIR, f)):
                os.remove(os.path.join(CACHE_DIR, f))


# ---------------- build ----------------
live_days, old_days, state = load_land(stats_dir) if stats_dir else ({}, {}, {})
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
    step("frames read")
    if PHASE == "fast":
        hybrid.MAX_READS = 0

    # places where the base scan is blocked (Jerusalem, Judea and Samaria...): rain from a higher elevation
    if source == "data site" and CACHE_DIR and imsdata.LAST_HTML:
        try:
            allf, meta["hybrid"] = hybrid.Hybrid(os.path.join(CACHE_DIR, "pvol")).merge(allf, imsdata.LAST_HTML, now_il)
        except Exception as e:
            print("hybrid: not used:", e)

    step("higher angles")

    def levels(f):
        lv = np.zeros(f.shape, np.uint8)
        for i, v in enumerate(mm_levels, start=1):
            lv[f >= v - 1e-6] = i
        return lv

    # clean ground/sea clutter and streaks; learn fixed clutter from dry frames (saved hourly-ish, in the stats branch)
    clutter = declutter.Clutter(stats_dir, allf[-1][1].shape)
    for t, f in allf:
        clutter.learn(t.strftime(TFMT), f)
    if PHASE != "fast" and getattr(clutter, "learned", 0) and (now_il.minute < 5 or clutter.n < 2):   # save about once an hour
        clutter.save()
    print(f"clutter: {clutter.n:.0f} dry frames (fading), {getattr(clutter, 'learned', 0)} new, {int(clutter.mask().sum())} px masked")
    raw = allf
    allf = [(t, clutter.clean(f)) for t, f in allf]
    # archive raw frames (colour-level PNG, ~1-10 KB) for training the learned model, but only around rain:
    # a frame is kept when any frame of the current listing (~1h45) has rain after cleaning, so every rainy
    # spell is saved with the hour or so of radar before and after it. Dry days add nothing.
    arch = os.environ.get("ARCHIVE_DIR")
    if arch and PHASE != "fast":
        wet = any((f >= m.SOLID_MM).mean() > ARCHIVE_WET_FRAC for _, f in allf)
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


    # the learned forecast (most accurate from 10 minutes on, live Dec 2026): rain probability for each lead on the
    # coarse grid, for the map's forecast frames and the forecast at the pin. One grey PNG, the leads stacked.
    if DL.ok and len(allf) >= 3 and all((allf[-1][0] - allf[-1 - k][0]) == timedelta(minutes=5 * k) for k in (1, 2)):
        try:
            feats = dl.features({lag: allf[-1 - lag // 5][1] for lag in dl.LAGS}, U, V, cy, cx, sample_many,
                                use_terrain=DL.terrain)
            leads = sorted(feats)
            PK = {L: DL.probs(feats[L]) for L in leads}                 # (classes, h, w): rain, then intensity
            nk, mms, thr_k = len(DL.adv_thrs), DL.classes_mm, [[DL.thr_k[k][L] for L in leads] for k in range(len(DL.adv_thrs))]
            # how hard it rains: six levels by the amounts network, when the last half hour has no holes. Rain or dry
            # stays the site's own answer (the first class)
            if AMOUNTS.ok and DL.terrain and len(allf) >= 7 and all((allf[-1][0] - allf[-1 - l // 5][0]) == timedelta(minutes=l) for l in dl.AMOUNT_LAGS):
                try:
                    fa = dl.features({l: allf[-1 - l // 5][1] for l in dl.AMOUNT_LAGS}, U, V, cy, cx, sample_many, use_terrain=True, lags=dl.AMOUNT_LAGS)
                    # rounded a little, and tiny chances dropped: a third of the file size
                    tidy = lambda p: np.where(p < 0.03, 0, np.round(p * 255 / 3) * 3 / 255)
                    PK = {L: np.concatenate([PK[L][:1], tidy(dl.amount_probs(AMOUNTS, fa[L]))]) for L in leads}
                    nk, mms = len(AMOUNTS.classes_mm), AMOUNTS.classes_mm
                    thr_k = thr_k[:1] + [[AMOUNTS.thr[L] for L in leads]] * (nk - 1)
                except Exception as e:
                    print("six levels of rain: not made:", e)
            P = np.concatenate([PK[L][k] for k in range(nk) for L in leads], axis=0)   # class-major, then lead
            lname = f"learned_{allf[-1][0]:%Y%m%d%H%M}.png"
            Image.fromarray((np.clip(P, 0, 1) * 255).round().astype(np.uint8), "L").save(os.path.join(out, "data", lname), optimize=True)
            meta["learned"] = {"file": "data/" + lname, "leads": leads, "thr": [round(DL.thr[L], 4) for L in leads],
                               "ds": dl.DS, "w": int(P.shape[1]), "h": int(P.shape[0] // (len(leads) * nk)),
                               "classes": nk, "thr_k": [[round(v, 4) for v in row] for row in thr_k],
                               "classes_mm": mms}
        except Exception as e:
            print("learned forecast: not made:", e)

    step("motion and learned forecast")
    # rain amounts on the map: corrected with the IMS composite (radars + gauges), which shows several times
    # more rain than the raw scan. Only amounts change (dry stays dry), and only on the map: the motion,
    # the forecasts' rain/no-rain checks and the stats use the frames as they are.
    fix = None
    if source == "data site":
        try:
            fix, meta["rain_fix"] = rainfix.for_site(dict(allf), now_il)
        except Exception as e:
            print("rain amounts: not corrected:", e)

    # the learned intensity classes in the map's units (amounts corrected by the composite), and the strongest
    # rain on the map now: the forecast map keeps amounts inside the class and never above that
    if meta.get("learned") and meta["learned"].get("classes_mm"):
        L_ = meta["learned"]; f0 = allf[-1][1]
        shown0 = rainfix.apply(fix, f0, m.RAIN_MM) if fix else f0
        def corrected(v):
            if not fix:
                return float(v)
            c = rainfix.apply(fix, np.full(f0.shape, v, np.float32), m.RAIN_MM)
            return float(np.median(c[c > 0])) if (c > 0).any() else float(v)
        L_["classes_shown_mm"] = [round(float(v), 2) for v in np.maximum.accumulate([corrected(v) for v in L_["classes_mm"]])]
        wet0 = shown0[shown0 >= m.RAIN_MM]           # a high percentile, not the max: one clutter pixel is not rain
        L_["max_now_mm"] = round(float(np.percentile(wet0, 99.5)), 1) if wet0.size else 0.0

    step("rain amounts")
    frames = []
    for t, f in allf[-19:]:          # 90 minutes of radar for the map (each frame ~9 KB)
        name = f"rain_{t:%Y%m%d%H%M}.png"
        shown = rainfix.apply(fix, f, m.RAIN_MM) if fix else f
        Image.fromarray(levels(shown), "L").save(os.path.join(out, "data", name), optimize=True)
        frames.append({"time": t.strftime(TFMT), "file": "data/" + name})   # Israel local time

    done = None
    if PHASE == "fast" and VERIFIED and os.path.exists(VERIFIED):
        done = json.load(open(VERIFIED))
        if now_il - datetime.strptime(done["made_il"], TFMT) > timedelta(minutes=40):
            done = None
    snaps = nwp.update(stats_dir, now_il) if not done else None
    try:
        meta["outlook"] = nwp.outlook(stats_dir, now_il)     # the next rain by ECMWF, for when the radar is dry
    except Exception as e:                                   # an extra: never stops the build
        print("outlook failed:", e)
    per_origin = verify_each(allf, snaps) if not done else {}
    origins = sorted(per_origin)
    meta["verification"] = done["recent"] if done else summarise([per_origin[t] for t in origins],
                                     origins[0].strftime(TFMT) if origins else None,
                                     allf[-1][0].strftime(TFMT), len(origins)) if origins else None
    if VERIFIED and not done:
        os.makedirs(os.path.dirname(VERIFIED), exist_ok=True)
        with open(VERIFIED, "w") as fh:
            json.dump({"made_il": now_il.strftime(TFMT), "recent": meta["verification"]}, fh)
    step("success rates" + (" (from the previous run)" if done else ""))
    if stats_dir and not done:
        changed = record_stats(stats_dir, per_origin, live_days, state)
        print("stats:", "updated" if changed else "unchanged", state.get("last_origin"))

    h, w = fields[-1][1].shape
    meta.update({
        "frames": frames,
        "bounds": {"N": n.N, "S": n.S, "E": n.E, "W": n.W},
        "size": [w, h],
        "levels_mm": mm_levels,
        "colors": {str(mm): c for mm, c in n.CBAR},
        # the page's limit, in the map's units: corrected amounts are several times the raw ones, and 0.2 there does
        # as well against the gauges as 0.1 on the raw radar
        "rain_mm": 0.2 if fix else m.RAIN_MM,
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

# until the past days are scored on land too, the record of the whole map is shown
meta["stats"] = period_stats(merge_days(live_days, old_days)) if old_days else period_stats(load_stats(stats_dir)[0] if stats_dir else {}, False)
# the same file under 15 more names, one for each minute: GitHub's edge servers keep a copy of each name for 10 minutes
os.makedirs(os.path.join(out, "data", "now"), exist_ok=True)
for name in ["nowcast.json"] + [f"now/{k}.json" for k in range(15)]:
    with open(os.path.join(out, "data", name), "w") as fh:
        json.dump(meta, fh, separators=(",", ":"))
