"""Check the radar and the forecasts against the IMS rain gauges (the ground truth), for the lab section.

For every 10 minutes and every IMS station with a rain gauge (API: api.ims.gov.il, key in IMS_API_TOKEN):
  now:       the raw radar (its two scans of those 10 minutes, as rainfix.window) and the IMS composite
             (radars + gauges; its image is exactly those 10 minutes), at the station;
  forecasts: from origins every ORIGIN_EVERY minutes, rain or dry at the station LEAD minutes ahead, by
             what was is what will be (persistence), the moved radar (advection), the learned model, and
             ECMWF on the same 10 minutes (rain if it forecast >= GAUGE_MM in the hour that holds them).
A station "has rain" in 10 minutes when its gauge measured >= GAUGE_MM (one tip of the bucket). The radar and
the forecasts say rain when either of the two 5-minute frames of those 10 minutes is >= RAIN_MM (the site's rule);
a forecast "LEAD minutes ahead" is for the 10 minutes ending then (frames at LEAD-10 and LEAD-5; the learned
model has no lead 0, so for 10 minutes ahead it is the radar now or its 5-minute answer).
  hourly:    ECMWF (Open-Meteo's archive of its forecasts, rain in the hour before each hour) at each station,
             with the raw radar, the composite and the gauge summed over the same hour (rain: >= GAUGE_MM).
Results: one JSON per Israel date in OUT/days, and OUT/gauges.json with the totals the page shows.

  python gauge_check.py --archive DIR [--archive DIR2 ...] --composites ZIPDIR --out DIR [--days 2 | --from YYYY-MM-DD]
"""
import argparse, glob, io, json, os, sys, time, zipfile
from datetime import datetime, timedelta, date
from zoneinfo import ZoneInfo
import numpy as np
import requests
from PIL import Image
from scipy import ndimage

import nowcast as n
import nowcast2 as m
import declutter, dl
import compare_composite as cc
from verify import sample_many

IL = ZoneInfo("Asia/Jerusalem")
API = "https://api.ims.gov.il/v1/envista"
GAUGE_MM = 0.1                 # mm in 10 minutes: one tip of the gauge
LEADS = (10, 20, 30, 40, 50, 60)
METHODS = ("persistence", "advection", "learned", "ecmwf")
ORIGIN_EVERY = 20              # minutes
MIN_ANSWERED = 0.7             # share of the stations that must answer, else nothing is saved
MAX_KM = 150                   # stations farther from the radar are left out (the beam is too high there)
MM = np.array([0.0] + sorted(n.CB_MM), np.float32)
five = timedelta(minutes=5)


def api_get(path, tok, tries=3):
    for k in range(tries):
        try:
            r = requests.get(API + path, headers={"Authorization": f"ApiToken {tok}"}, timeout=(15, 90))
            if r.status_code == 200:
                return r.json() if r.content else None
            if r.status_code == 204:
                return None
            print("api", path, r.status_code, flush=True)
        except Exception as e:
            print("api", path, e, flush=True)
        time.sleep(3 * (k + 1))
    return None


def stations(tok):
    out = []
    for s in api_get("/stations", tok) or []:
        loc = s.get("location") or {}
        if not s.get("active") or loc.get("latitude") is None:
            continue
        ch = [mo["channelId"] for mo in s.get("monitors", []) if mo.get("name") == "Rain" and mo.get("active", True)]
        if not ch:
            continue
        lat, lon = loc["latitude"], loc["longitude"]
        x, y = cc.aed(lat, lon)
        km = float(np.hypot(x, y)) / 1000
        if km > MAX_KM:
            continue
        px, py = n.to_px(lat, lon, cc.SIZE, cc.SIZE)
        col = int((x + cc.HALF) // cc.RES); row = int((cc.HALF - y) // cc.RES)
        out.append({"id": s["stationId"], "name": s["name"], "ch": ch[0], "lat": lat, "lon": lon, "km": round(km, 1),
                    "px": float(px), "py": float(py), "crow": row, "ccol": col})
    return out


def ecmwf_series(st, d0, d1, model="ecmwf_ifs025"):
    """{station id: {Israel time (end of the hour): mm in that hour}} from Open-Meteo's forecast archive."""
    import urllib.parse, urllib.request
    out = {}
    for k in range(0, len(st), 50):                       # a few calls of 50 places
        part = st[k:k + 50]
        q = {"latitude": ",".join(f"{s['lat']:.4f}" for s in part), "longitude": ",".join(f"{s['lon']:.4f}" for s in part),
             "hourly": "precipitation", "models": model, "timezone": "Asia/Jerusalem",
             "start_date": f"{d0:%Y-%m-%d}", "end_date": f"{d1 + timedelta(days=1):%Y-%m-%d}"}
        url = "https://historical-forecast-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q)
        for tr in range(4):
            try:
                data = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "hafugeshem-nowcast"}), timeout=180).read())
                break
            except Exception as e:
                print("open-meteo", e, flush=True); time.sleep(20 * (tr + 1)); data = None
        if data is None:
            continue
        data = data if isinstance(data, list) else [data]
        for s, loc in zip(part, data):
            h = loc.get("hourly") or {}
            out[s["id"]] = {datetime.fromisoformat(t): v for t, v in zip(h.get("time", []), h.get("precipitation", [])) if v is not None}
        time.sleep(2)
    return out


def gauge_series(st, tok, d0, d1):
    """{station id: {Israel time (end of 10 min): mm}} for dates d0..d1 (inclusive)."""
    from concurrent.futures import ThreadPoolExecutor
    url = lambda s: f"/stations/{s['id']}/data/{s['ch']}?from={d0:%Y/%m/%d}&to={d1 + timedelta(days=1):%Y/%m/%d}"
    with ThreadPoolExecutor(1) as ex:                   # one at a time: the API stops answering when asked in parallel
        replies = list(ex.map(lambda s: api_get(url(s), tok), st))
    for rnd in range(3):                                # the API answers on and off: ask the silent ones again later
        missing = [k for k, js in enumerate(replies) if js is None]
        if not missing:
            break
        print(f"  {len(missing)} stations did not answer; again in a minute (round {rnd + 1})", flush=True)
        time.sleep(60)
        for k in missing:
            replies[k] = api_get(url(st[k]), tok, tries=2)
    out = {}
    for k, (s, js) in enumerate(zip(st, replies)):
        ser = {}
        for rec in (js or {}).get("data", []):
            c = [c for c in rec.get("channels", []) if c.get("name") == "Rain"]
            if not c or not c[0].get("valid") or c[0].get("value") is None:
                continue
            t = datetime.fromisoformat(rec["datetime"]).astimezone(IL).replace(tzinfo=None)
            ser[t] = float(c[0]["value"])
        out[s["id"]] = ser
    print(f"  gauges: {sum(1 for v in out.values() if v)}/{len(st)} stations answered", flush=True)
    return out


class Frames:
    """Archive frames (Israel time, colour levels), cleaned as in training, read on demand and kept a while."""
    def __init__(self, dirs):
        self.path = {}
        for d in dirs:                                     # later archives win
            for p in glob.glob(os.path.join(d, "*", "*", "*", "*.png")):
                a = p.split(os.sep)[-4:]
                self.path[datetime.strptime("".join(a[:3]) + a[3][:4], "%Y%m%d%H%M")] = p
        self.cache = {}

    def __contains__(self, t):
        return t in self.path

    def __getitem__(self, t):
        if t not in self.cache:
            if len(self.cache) > 40:
                for k in sorted(self.cache)[:20]:
                    del self.cache[k]
            a = MM[np.asarray(Image.open(self.path[t]))]
            self.cache[t] = np.where(declutter.speckle_mask(a), a, 0.0).astype(np.float32)
        return self.cache[t]


def at(f, x, y):
    """3x3 mean around a site pixel (~1.8 km)."""
    xi, yi = int(round(x)), int(round(y))
    return round(float(f[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2].mean()), 4)


class Composites:
    def __init__(self, zipdir):
        self.zips = {}
        for zp in glob.glob(os.path.join(zipdir, "composite-*.zip")):
            try:
                z = zipfile.ZipFile(zp)
            except Exception:
                continue
            for name in z.namelist():
                if cc.COMP_RE.search(name):
                    self.zips[cc.comp_time(name)] = (z, name)
        self.cache = {}

    def __contains__(self, t):
        return t in self.zips

    def mm10(self, t, row, col):
        """mm in the 10 minutes ending at t (Israel time), 3x3 mean at a composite pixel."""
        if t not in self.cache:
            if len(self.cache) > 20:
                self.cache.clear()
            z, name = self.zips[t]
            self.cache[t] = cc.decode_comp(z.read(name)) / 6.0
        c = self.cache[t]
        return float(c[max(0, row - 1):row + 2, max(0, col - 1):col + 2].mean())


def cont(pred, obs):
    return np.array([pred and obs, (not pred) and obs, pred and not obs, (not pred) and not obs], int)


def day_check(day, st, G, F, C, mdl, E=None, log=print):
    t_first = datetime.combine(day, datetime.min.time()) + timedelta(minutes=10)
    ends = [t_first + timedelta(minutes=10 * k) for k in range(144)]
    now = {"raw": {"n": np.zeros(4, int), "sum_g": 0.0, "sum_x": 0.0},
           "composite": {"n": np.zeros(4, int), "sum_g": 0.0, "sum_x": 0.0}}
    per_station = {s["id"]: np.zeros(4, int) for s in st}
    used = 0
    for T in ends:
        a, b = T - 2 * five, T - five
        has_raw = a in F and b in F
        has_comp = T in C
        if not (has_raw or has_comp):
            continue
        for s in st:
            g = G.get(s["id"], {}).get(T)
            if g is None:
                continue
            used += 1
            wet = g >= GAUGE_MM
            if has_raw:
                ra, rb = at(F[a], s["px"], s["py"]), at(F[b], s["px"], s["py"])
                pr = max(ra, rb) >= m.RAIN_MM
                now["raw"]["n"] += cont(pr, wet); per_station[s["id"]] += cont(pr, wet)
                if wet or pr:
                    now["raw"]["sum_g"] += g; now["raw"]["sum_x"] += (ra + rb) / 2 / 6
            if has_comp:
                c10 = C.mm10(T, s["crow"], s["ccol"])
                pc = c10 >= cc.RAIN / 6
                now["composite"]["n"] += cont(pc, wet)
                if wet or pc:
                    now["composite"]["sum_g"] += g; now["composite"]["sum_x"] += c10
    # hourly: ECMWF, and the radars summed over the same hour, against the gauge's hour
    hourly = {k: {"n": np.zeros(4, int), "sum_g": 0.0, "sum_x": 0.0} for k in ("ecmwf", "raw", "composite")}
    for hh in range(1, 25):
        H = datetime.combine(day, datetime.min.time()) + timedelta(hours=hh)
        wins = [H - timedelta(minutes=10 * k) for k in range(6)]
        raw_ok = all(w - 2 * five in F and w - five in F for w in wins)
        comp_ok = all(w in C for w in wins)
        for s in st:
            gv = [G.get(s["id"], {}).get(w) for w in wins]
            if any(v is None for v in gv):
                continue
            g = sum(gv); wet = g >= GAUGE_MM
            src = {}
            e = (E or {}).get(s["id"], {}).get(H)
            if e is not None:
                src["ecmwf"] = e
            if raw_ok:
                src["raw"] = sum((at(F[w - 2 * five], s["px"], s["py"]) + at(F[w - five], s["px"], s["py"])) / 12 for w in wins)
            if comp_ok:
                src["composite"] = sum(C.mm10(w, s["crow"], s["ccol"]) for w in wins)
            for k, x in src.items():
                pr = x >= GAUGE_MM
                hourly[k]["n"] += cont(pr, wet)
                if wet or pr:
                    hourly[k]["sum_g"] += g; hourly[k]["sum_x"] += x
    # forecasts
    fc = {k: {L: np.zeros(4, int) for L in LEADS} for k in METHODS}
    origins = [t for t in (datetime.combine(day, datetime.min.time()) + timedelta(minutes=ORIGIN_EVERY * k)
                           for k in range(1440 // ORIGIN_EVERY)) if all(t - k * five in F for k in range(7))]
    xs = np.array([s["px"] for s in st]); ys = np.array([s["py"] for s in st])
    for t0 in origins:
        hist = [t0 - k * five for k in range(6, -1, -1)]
        U, V, _, (cy, cx) = m.motion_field([(h, F[h]) for h in hist])
        # station trajectories back in time, one minute per step (as the site's point forecast)
        pos, bx, by = {0: (xs.copy(), ys.copy())}, xs.copy(), ys.copy()
        for minute in range(1, max(LEADS) - 4):
            vx, vy = sample_many(U, V, cy, cx, bx, by); bx, by = bx - vx, by - vy
            pos[minute] = (bx.copy(), by.copy())
        P = None
        if mdl is not None and mdl.ok:
            feats = dl.features({lag: F[t0 - timedelta(minutes=lag)] for lag in dl.LAGS}, U, V, cy, cx, sample_many,
                                use_terrain=mdl.terrain)
            P = {L: mdl.probs(feats[L])[0] for L in feats}
        f0 = F[t0]
        for L in LEADS:
            T = t0 + timedelta(minutes=L)                # the 10 minutes ending L minutes ahead: scans at L-10 and L-5
            for i, s in enumerate(st):
                g = G.get(s["id"], {}).get(T)
                if g is None:
                    continue
                wet = g >= GAUGE_MM
                pers = at(f0, s["px"], s["py"]) >= m.RAIN_MM
                adv = max(at(f0, pos[L - 10][0][i], pos[L - 10][1][i]), at(f0, pos[L - 5][0][i], pos[L - 5][1][i])) >= m.RAIN_MM
                fc["persistence"][L] += cont(pers, wet)
                fc["advection"][L] += cont(adv, wet)
                # ECMWF on the same 10 minutes: rain if it forecast >= GAUGE_MM in the hour that holds them
                hour_end = T if T.minute == 0 else T.replace(minute=0) + timedelta(hours=1)
                e = (E or {}).get(s["id"], {}).get(hour_end)
                if e is not None:
                    fc["ecmwf"][L] += cont(e >= GAUGE_MM, wet)
                if P is not None:
                    cxp = min(max(s["px"] / dl.DS - 0.5, 0), P[L].shape[1] - 1.001)
                    cyp = min(max(s["py"] / dl.DS - 0.5, 0), P[L].shape[0] - 1.001)
                    pl = max(ndimage.map_coordinates(P[LL], [[cyp], [cxp]], order=1)[0] for LL in (L - 10, L - 5) if LL in P)
                    lr = pl >= mdl.thr[L - 5] or (L == 10 and pers)      # the first of the two scans is now: the radar itself, as on the site
                    fc["learned"][L] += cont(lr, wet)
    return {"date": f"{day:%Y-%m-%d}", "stations": len(st), "gauge_values": used, "origins": len(origins),
            "now": {k: {"n": v["n"].tolist(), "sum_g": round(v["sum_g"], 2), "sum_x": round(v["sum_x"], 2)} for k, v in now.items()},
            "hourly": {k: {"n": v["n"].tolist(), "sum_g": round(v["sum_g"], 2), "sum_x": round(v["sum_x"], 2)} for k, v in hourly.items()},
            "forecast": {k: {str(L): c.tolist() for L, c in v.items()} for k, v in fc.items()},
            "per_station": {str(k): v.tolist() for k, v in per_station.items() if v[:3].sum()},
            "model_to": (json.loads(mdl.info).get("to") if mdl is not None and mdl.ok and mdl.info else None)}


def summary(out_dir, st):
    days = sorted(glob.glob(os.path.join(out_dir, "days", "*.json")))
    D = [json.load(open(p)) for p in days]
    def tot(sel):
        S = {"days": len(sel), "from": sel[0]["date"] if sel else None, "to": sel[-1]["date"] if sel else None,
             "now": {}, "forecast": {}, "learned_in_training_days": sum(1 for d in sel if d.get("model_to") and d["date"] <= d["model_to"][:10])}
        for k in ("raw", "composite"):
            n_ = np.sum([d["now"][k]["n"] for d in sel], axis=0) if sel else np.zeros(4, int)
            S["now"][k] = {"n": [int(v) for v in n_], "sum_g": round(sum(d["now"][k]["sum_g"] for d in sel), 1),
                           "sum_x": round(sum(d["now"][k]["sum_x"] for d in sel), 1)}
        S["hourly"] = {}
        for k in ("ecmwf", "raw", "composite"):
            hs = [d["hourly"][k] for d in sel if "hourly" in d]
            S["hourly"][k] = {"n": [int(v) for v in (np.sum([h["n"] for h in hs], axis=0) if hs else np.zeros(4, int))],
                              "sum_g": round(sum(h["sum_g"] for h in hs), 1), "sum_x": round(sum(h["sum_x"] for h in hs), 1)}
        for k in METHODS:
            S["forecast"][k] = {str(L): [int(v) for v in np.sum([d["forecast"].get(k, {}).get(str(L), [0] * 4) for d in sel], axis=0)] if sel else [0] * 4
                                for L in LEADS}
        return S
    wet_days = [d for d in D if sum(d["now"]["raw"]["n"][:2]) + sum(d["now"]["composite"]["n"][:2]) > 0]
    res = {"made": datetime.now(IL).strftime("%Y-%m-%d %H:%M"), "gauge_mm": GAUGE_MM, "leads": list(LEADS),
           "stations": len(st), "max_km": MAX_KM, "all": tot(wet_days), "week": tot([d for d in wet_days if d["date"] >= f"{date.today() - timedelta(days=7)}"])}
    json.dump(res, open(os.path.join(out_dir, "gauges.json"), "w"), ensure_ascii=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", action="append", default=[]); ap.add_argument("--composites", default="zips")
    ap.add_argument("--out", required=True); ap.add_argument("--days", type=int, default=2)
    ap.add_argument("--from", dest="d_from"); ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    tok = os.environ["IMS_API_TOKEN"].strip()
    os.makedirs(os.path.join(a.out, "days"), exist_ok=True)
    today = datetime.now(IL).date()
    d0 = date.fromisoformat(a.d_from) if a.d_from else today - timedelta(days=a.days)
    want = [d0 + timedelta(days=k) for k in range((today - d0).days)]          # full days only
    if not a.force:
        want = [d for d in want if not os.path.exists(os.path.join(a.out, "days", f"{d:%Y-%m-%d}.json"))]
    st = stations(tok)
    print(f"{len(st)} stations within {MAX_KM} km; days to check: {len(want)}", flush=True)
    if want:
        G = gauge_series(st, tok, want[0], want[-1])
        answered = sum(1 for v in G.values() if v)
        if answered < MIN_ANSWERED * len(st):              # keep the results we have rather than thinner ones
            raise SystemExit(f"only {answered}/{len(st)} stations answered: nothing saved, try again later")
        E = ecmwf_series(st, want[0], want[-1])
        print(f"ECMWF: {sum(len(v) for v in E.values())} station-hours", flush=True)
        F = Frames(a.archive); C = Composites(a.composites)
        print(f"radar frames {len(F.path)}, composites {len(C.zips)}", flush=True)
        mdl = dl.Model()
        for d in want:
            t1 = time.time()
            r = day_check(d, st, G, F, C, mdl, E)
            json.dump(r, open(os.path.join(a.out, "days", f"{d:%Y-%m-%d}.json"), "w"))
            print(f"{d}: {r['gauge_values']} gauge values, {r['origins']} origins, raw {r['now']['raw']['n']}, "
                  f"composite {r['now']['composite']['n']} ({time.time() - t1:.0f}s)", flush=True)
    s = summary(a.out, st)
    print("summary:", json.dumps(s["all"]["now"]), flush=True)


if __name__ == "__main__":
    main()
