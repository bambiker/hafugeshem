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

IL = ZoneInfo("Asia/Jerusalem")
LEADS = list(range(5, 61, 5))
STATS_EVERY = timedelta(minutes=15)
TFMT = "%Y-%m-%dT%H:%M:00"

out = sys.argv[1] if len(sys.argv) > 1 else "_site"
stats_dir = sys.argv[2] if len(sys.argv) > 2 else None
here = os.path.dirname(os.path.abspath(__file__))
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(os.path.join(here, "web"), out)
os.makedirs(os.path.join(out, "data"))
now_il = datetime.now(IL).replace(tzinfo=None)
built_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------- radar frames ----------------
listing = json.loads(n.get(n.BASE + "/he/radar_satellite"))["data"]
items = sorted([f for f in listing.get("types", {}).get("IMSRadar", []) or [] if f["file_name"].endswith("_0.png")],
               key=lambda f: f["forecast_time"])
flag_on = str(listing.get("rain_radar_is_active", "1")) != "0"
newest = datetime.strptime(items[-1]["forecast_time"], "%Y-%m-%d %H:%M:%S") if items else None
# Off in summer: IMS says so, or there are no frames, or the newest one is hours old
radar_active = flag_on and newest is not None and now_il - newest < timedelta(hours=3)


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


def verify_each(allf):
    """For every frame that has 30 minutes of history, forecast up to 60 minutes ahead and compare with
    what the radar then showed. Returns {origin_time: {"adv": [[hit, miss, false_alarm] per lead],
    "per": [...], "complete": bool}}. "adv" is the forecast, "per" is persistence ("what was, will be").
    Points: a grid over the area where the radar saw rain lately; dry-dry points don't enter the score."""
    cover = np.max([f for _, f in allf], 0) >= m.RAIN_MM
    gy, gx = np.mgrid[100:840:6, 100:840:6]
    sel = cover[gy, gx]
    xs0, ys0 = gx[sel].astype(float), gy[sel].astype(float)
    times = [t for t, _ in allf]
    res = {}
    for i in range(6, len(allf) - 1):
        t0, f0 = allf[i]
        past = allf[i - 6:i + 1]
        U, V, _, (cy, cx) = m.motion_field(past)
        counts = {"adv": [[0, 0, 0] for _ in LEADS], "per": [[0, 0, 0] for _ in LEADS]}
        xs, ys = xs0.copy(), ys0.copy()
        complete = True
        for minute in range(1, LEADS[-1] + 1):
            vx, vy = sample_many(U, V, cy, cx, xs, ys)
            xs, ys = xs - vx, ys - vy
            if minute not in LEADS:
                continue
            target = t0 + timedelta(minutes=minute)
            if target not in times:
                complete = False
                continue
            obs = box_mean(allf[times.index(target)][1], xs0, ys0)
            k = LEADS.index(minute)
            for key, fc in (("adv", box_mean(f0, xs, ys)), ("per", box_mean(f0, xs0, ys0))):
                ok_ = ~np.isnan(obs) & ~np.isnan(fc)
                o, f_ = obs[ok_] >= m.RAIN_MM, fc[ok_] >= m.RAIN_MM
                c = counts[key][k]
                c[0] += int((o & f_).sum()); c[1] += int((o & ~f_).sum()); c[2] += int((~o & f_).sum())
        counts["complete"] = complete
        res[t0] = counts
    return res


def summarise(groups, label_from, label_to, n_forecasts):
    """Sum [hit, miss, fa] lists and turn them into % success (CSI) per lead."""
    tot = {"adv": [[0, 0, 0] for _ in LEADS], "per": [[0, 0, 0] for _ in LEADS]}
    for g in groups:
        for key in ("adv", "per"):
            for k in range(len(LEADS)):
                for j in range(3):
                    tot[key][k][j] += g[key][k][j]
    pct = lambda c: round(100 * c[0] / sum(c), 1) if sum(c) else None
    pod = lambda c: round(100 * c[0] / (c[0] + c[1]), 1) if c[0] + c[1] else None     # rain that we caught
    far = lambda c: round(100 * c[2] / (c[0] + c[2]), 1) if c[0] + c[2] else None     # our "rain" that didn't come
    return {"leads": LEADS, "advection": [pct(c) for c in tot["adv"]], "persistence": [pct(c) for c in tot["per"]],
            "pod": {"advection": [pod(c) for c in tot["adv"]], "persistence": [pod(c) for c in tot["per"]]},
            "far": {"advection": [far(c) for c in tot["adv"]], "persistence": [far(c) for c in tot["per"]]},
            "cases": [sum(c) for c in tot["adv"]], "forecasts": n_forecasts, "from": label_from, "to": label_to}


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
        e = days.setdefault(day, {"forecasts": 0, "adv": [[0, 0, 0] for _ in LEADS], "per": [[0, 0, 0] for _ in LEADS]})
        e["forecasts"] += 1
        for key in ("adv", "per"):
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


# ---------------- build ----------------
days, state = load_stats(stats_dir) if stats_dir else ({}, {})
meta = {"built_utc": built_utc, "radar_active": radar_active}

if radar_active:
    allf = [(datetime.strptime(f["forecast_time"], "%Y-%m-%d %H:%M:%S"), n.decode(n.get(n.BASE + f["file_name"])))
            for f in items]
    fields = allf[-7:]       # the last 30 minutes, for the motion field
    U, V, ok, (cy, cx) = m.motion_field(fields)

    mm_levels = sorted(n.CB_MM)                       # 0.1 .. 200

    def levels(f):
        lv = np.zeros(f.shape, np.uint8)
        for i, v in enumerate(mm_levels, start=1):
            lv[f >= v - 1e-6] = i
        return lv

    frames = []
    for t, f in fields:
        name = f"rain_{t:%Y%m%d%H%M}.png"
        Image.fromarray(levels(f), "L").save(os.path.join(out, "data", name), optimize=True)
        frames.append({"time": t.strftime(TFMT), "file": "data/" + name})   # Israel local time

    per_origin = verify_each(allf)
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
