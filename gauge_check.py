"""Check the radar and the forecasts against the IMS rain gauges (the ground truth), for the accuracy box.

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
  heavy:     the same for heavy rain only (gauge >= HEAVY_MM in 10 minutes). Every source has its own scale (the raw
             radar shows about a fifth of the rain), so each one's limit is set where it says "heavy" as often as the
             gauges do; the day files keep histograms of its values, and summary() sets the limits over all the days.
Days the site's network was trained on are forecast by a network that was not (model/folds), so the learned score is
of days it had not seen.
Results: one JSON per Israel date in OUT/days, and OUT/gauges.json with the totals the page shows.

  python gauge_check.py --archive DIR [--archive DIR2 ...] --composites ZIPDIR --out DIR [--days 2 | --from YYYY-MM-DD]
"""
import argparse, glob, io, json, os, re, sys, time, zipfile
from datetime import datetime, timedelta, date
from multiprocessing import Pool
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
HEAVY_MM = 0.5                 # mm in 10 minutes = 3 mm/h
MM_EDGES = np.geomspace(.02, 60, 49)            # bins of the heavy-rain histograms: amounts, and chances (learned)
P_EDGES = np.linspace(.01, .97, 49)
SCALES = np.geomspace(.1, 10, 61)               # the amounts are also scored after scaling to the gauges' total (amt_score)
METHODS = ("persistence", "advection", "learned", "ecmwf")
MAX_WAIT_MIN = 60              # give up on the gauge API after this
MIN_STATIONS = 50              # about 79 are expected
ORIGIN_EVERY = 20              # minutes
MIN_ANSWERED = 0.7             # share of the stations that must answer, else nothing is saved
MAX_KM = 150                   # stations farther from the radar are left out (the beam is too high there)
MM = np.array([0.0] + sorted(n.CB_MM), np.float32)
five = timedelta(minutes=5)


SESSION = requests.Session()          # one connection kept open: new ones to the API often hang


def api_get(path, tok, tries=3):
    for k in range(tries):
        try:
            r = SESSION.get(API + path, headers={"Authorization": f"ApiToken {tok}"}, timeout=(8, 60))
            if r.status_code == 204:
                return None
            if r.status_code == 200:
                if not r.content:
                    return None
                try:
                    return r.json()
                except ValueError:                         # a page instead of data: say which, without the data itself
                    text = " ".join(re.sub(r"<[^>]*>", " ", r.text[:3000]).split())
                    print("api", path.split("?")[0], f"200 but not JSON, {r.headers.get('content-type')}, "
                          f"{len(r.content)} bytes: {text[:120]}", flush=True)
            else:
                print("api", path.split("?")[0], r.status_code, flush=True)
        except Exception as e:
            print("api", path.split("?")[0], type(e).__name__, flush=True)
        time.sleep(3 * (k + 1))
    return None


def stations(tok):
    out, reply, t_end = [], None, time.time() + 60 * MAX_WAIT_MIN
    while not (reply := api_get("/stations", tok)):
        if time.time() > t_end:
            break
        print("  no station list; again in 3 minutes", flush=True)
        time.sleep(180)
    for s in reply or []:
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
    if len(out) < MIN_STATIONS:              # an empty list must never count as "all of them answered"
        raise SystemExit(f"only {len(out)} stations in the list: nothing saved, try again later")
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
    url = lambda s: f"/stations/{s['id']}/data/{s['ch']}?from={d0:%Y/%m/%d}&to={d1 + timedelta(days=1):%Y/%m/%d}"
    replies, t_end, silent = [None] * len(st), time.time() + 60 * MAX_WAIT_MIN, 0
    for rnd in range(6):                                # the API answers on and off: ask the silent ones again later
        missing = [k for k, js in enumerate(replies) if js is None]
        if not missing or time.time() > t_end:
            break
        if rnd:
            print(f"  {len(missing)} stations did not answer; again in a minute (round {rnd})", flush=True)
            time.sleep(60)
        for k in missing:                               # one at a time: it stops answering when asked in parallel
            if time.time() > t_end:
                break
            replies[k] = api_get(url(st[k]), tok, tries=2)
            silent = 0 if replies[k] is not None else silent + 1
            if silent >= 4:                             # it stopped answering: leave it alone for a while
                print("  not answering; waiting 4 minutes", flush=True)
                time.sleep(240); silent = 0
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


class Networks:
    """The site's network, and for the days it was trained on the validation network that was not."""
    def __init__(self, folder="model"):
        def folds(name):
            for p in sorted(glob.glob(os.path.join(folder, "folds", name))):
                x = dl.Model(p)
                yield np.array([datetime.strptime(v, "%Y-%m-%d %H:%M") for v in json.loads(x.info)["held_out"]]), x
        self.live, self.folds = dl.Model(), list(folds("fold*.npz"))
        self.amounts, self.amount_folds = dl.Model(dl.AMOUNT_PATH), list(folds("amounts_fold*.npz"))
        self.unseen_to = max((h.max() for h, _ in self.folds), default=datetime.min)

    def at(self, t):
        return min(self.folds, key=lambda f: abs(f[0] - t).min())[1] if t <= self.unseen_to else self.live

    def amounts_at(self, t):
        if self.amount_folds and t <= max(h.max() for h, _ in self.amount_folds):
            return min(self.amount_folds, key=lambda f: abs(f[0] - t).min())[1]
        return self.amounts


class Corrections:
    """The site's correction of the amounts (rainfix) as it was at each moment: learned only from the composites already
    published by then (in the live builds the newest one was 15-20 minutes old: 20 here, so the score is never too kind)."""
    LATE = timedelta(minutes=20)

    def __init__(self, F, C):
        import rainfix
        self.fix, self.F, self.C, self.comp, self.models = rainfix, F, C, {}, {}
        self.idx = cc.site_to_comp_index(); sh = rainfix.SHIFT; ok = self.idx[2]
        ok = ok & np.roll(np.roll(ok, sh[0], 0), sh[1], 1); h, w = ok.shape
        yy, xx = np.mgrid[0:h, 0:w]; rx, ry = cc.n.to_px(cc.LAT0, cc.LON0, w, h)
        self.inside = ok & (np.hypot(xx + 0.5 - rx, yy + 0.5 - ry) * rainfix.PX_KM <= 150)

    def on_site(self, c):
        if c not in self.comp:
            for k in [k for k in self.comp if abs(k - c) > timedelta(hours=3)]:
                del self.comp[k]
            z, name = self.C.zips[c]; self.comp[c] = self.fix.comp_on_site(z.read(name), self.idx)
        return self.comp[c]

    def at(self, t):
        """The model the site had at t (t on a round 10 minutes), or None: then it shows the raw amounts."""
        if t not in self.models:
            for k in [k for k in self.models if abs(k - t) > timedelta(hours=2)]:
                del self.models[k]
            use = [c for c in (t - self.LATE - 2 * j * five for j in range(self.fix.HISTORY))
                   if c in self.C and all(x in self.F for x in self.fix.window(c))]
            pairs = [((self.F[self.fix.window(c)[0]] + self.F[self.fix.window(c)[1]]) / 2, c) for c in use]
            pairs = [(r, self.on_site(c)) for r, c in pairs] if sum(float(r.sum()) for r, _ in pairs) >= self.fix.MIN_SUM else []
            self.models[t] = self.fix.learn_qm(pairs, self.inside) if pairs else None
        return self.models[t]

    def frame(self, model, f):
        return self.fix.apply(model, f, m.RAIN_MM)

    def classes(self, model, f0, B):
        """The classes' limits in corrected amounts, and the strongest rain on the map now (as build.py)."""
        shown = self.frame(model, f0); wet = shown[shown >= m.RAIN_MM]
        if model is not None:
            B = [float(np.median(self.frame(model, np.full(f0.shape, v, np.float32)))) for v in B]
        return np.maximum.accumulate(B).tolist(), float(np.percentile(wet, 99.5)) if wet.size else 0.0


def shown_mm(moved, chances, limits, B, top=30.0):
    """mm/h as the page shows it (classAmount in app.js): the moved radar's amount kept inside the strongest class that
    passes its limit, with all the classes below it."""
    c = 0
    while c < len(limits) and chances[c] >= limits[c]:
        c += 1
    if not c:
        return 0.0
    lo, hi = B[c - 1], B[c] if c < len(B) else max(top, B[-1])
    return min(max(moved, lo), max(lo, hi * .999)) if moved >= m.RAIN_MM else float(np.sqrt(lo * hi)) if c < len(B) else lo


def amt():
    """mm in 10 minutes: gauge total, the source's total, and the common part (the smaller of the two) for each scale"""
    return np.zeros(2 + len(SCALES))


def add_amt(a, x, g):
    if x > 0 or g > 0:
        a[0] += g; a[1] += x; a[2:] += np.minimum(SCALES * x, g)


def amt_scale(a):
    return float(np.clip(a[0] / a[1], SCALES[0], SCALES[-1])) if a[1] > 0 and a[0] > 0 else 1.0


def amt_score(a, scale):
    """[overlap % of the amounts after scaling, the source's total / the gauges' total before it]. Overlap: the common
    part / the larger of the two, summed over the stations and times. The scale is one number for each source."""
    if a[0] <= 0:
        return None
    both = float(np.interp(scale, SCALES, a[2:]))
    return [round(100 * both / (a[0] + scale * a[1] - both), 1), round(a[1] / a[0], 2)]


def add_heavy(h, v, g, edges):
    h[0 if g >= HEAVY_MM - 1e-6 else 1][np.searchsorted(edges, v, side="right")] += 1


def here1(P, y, x):
    j, i = int(y), int(x); a, b = y - j, x - i
    return (P[j, i] * (1 - b) + P[j, i + 1] * b) * (1 - a) + (P[j + 1, i] * (1 - b) + P[j + 1, i + 1] * b) * a


def day_check(day, st, G, F, C, nets, E=None, log=print):
    hv = lambda: np.zeros((2, 50), int)          # [heavy at the gauge, not heavy] x bins of the source's value
    heavy = {"now": {k: hv() for k in ("raw", "composite")}, "forecast": {k: {L: hv() for L in LEADS} for k in METHODS}}
    am = {"now": {k: amt() for k in ("raw", "composite")}, "forecast": {k: {L: amt() for L in LEADS} for k in METHODS}}; af = am["forecast"]
    # what the site shows (after its correction of the amounts): against the gauges, and against the radar as it came out
    # later, corrected too, at the same stations and times
    site = {r: {k: {L: amt() for L in LEADS} for k in METHODS} for r in ("gauges", "radar")}; site_now = amt(); later = {}
    fixes = Corrections(F, C) if len(getattr(C, "zips", {})) else None

    def radar_later(T):
        """mm in the 10 minutes ending at T by the radar's own two scans, corrected, at every station"""
        if T not in later:
            a, b = T - 2 * five, T - five; later[T] = None
            if a in F and b in F:
                q = fixes.at(T) if fixes else None; v = np.zeros(len(st))
                if F[a].any() or F[b].any():
                    for f in ((fixes.frame(q, F[t]) if fixes else F[t]) for t in (a, b)):
                        v += [x if (x := at(f, s["px"], s["py"])) >= m.RAIN_MM else 0 for s in st]
                later[T] = v / 12
        return later[T]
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
        rl = radar_later(T) if has_raw else None
        for i, s in enumerate(st):
            g = G.get(s["id"], {}).get(T)
            if g is None:
                continue
            if rl is not None:
                add_amt(site_now, rl[i], g)
            used += 1
            wet = g >= GAUGE_MM
            if has_raw:
                ra, rb = at(F[a], s["px"], s["py"]), at(F[b], s["px"], s["py"])
                pr = max(ra, rb) >= m.RAIN_MM; add_heavy(heavy["now"]["raw"], (ra + rb) / 2, g, MM_EDGES)
                add_amt(am["now"]["raw"], (ra + rb) / 12 if pr else 0, g)
                now["raw"]["n"] += cont(pr, wet); per_station[s["id"]] += cont(pr, wet)
                if wet or pr:
                    now["raw"]["sum_g"] += g; now["raw"]["sum_x"] += (ra + rb) / 2 / 6
            if has_comp:
                c10 = C.mm10(T, s["crow"], s["ccol"])
                pc = c10 >= cc.RAIN / 6; add_heavy(heavy["now"]["composite"], c10 * 6, g, MM_EDGES)
                add_amt(am["now"]["composite"], c10 if pc else 0, g)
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
        P = P2 = P6 = None; mdl = nets.at(t0); hf = heavy["forecast"]
        if mdl is not None and mdl.ok:
            six = nets.amounts_at(t0) if mdl.terrain else None
            if six is not None and six.ok:
                fa = dl.features({lag: F[t0 - timedelta(minutes=lag)] for lag in dl.AMOUNT_LAGS}, U, V, cy, cx, sample_many,
                                 use_terrain=True, lags=dl.AMOUNT_LAGS)
                feats = {L: x[[0, 1, 2, 5, 6, 7, 8, 9, 10]] for L, x in fa.items()}      # the same, with the site's three lags
                P6 = {L: dl.amount_probs(six, x) for L, x in fa.items()}
            else:
                feats = dl.features({lag: F[t0 - timedelta(minutes=lag)] for lag in dl.LAGS}, U, V, cy, cx, sample_many,
                                    use_terrain=mdl.terrain)
            pr_ = {L: mdl.probs(feats[L]) for L in feats}
            P, P2 = {L: v[0] for L, v in pr_.items()}, {L: v[1] for L, v in pr_.items()}
        f0 = F[t0]
        q0 = fixes.at(t0) if fixes else None; s0 = fixes.frame(q0, f0) if fixes else f0
        B0, top0 = fixes.classes(q0, f0, nets.amounts.classes_mm) if fixes and P6 is not None else (nets.amounts.classes_mm if P6 is not None else None, 30.0)
        for L in LEADS:
            T = t0 + timedelta(minutes=L)                # the 10 minutes ending L minutes ahead: scans at L-10 and L-5
            rl = radar_later(T)

            def add_site(k, x):
                add_amt(site["gauges"][k][L], x, g)
                if rl is not None:
                    add_amt(site["radar"][k][L], x, rl[i])
            for i, s in enumerate(st):
                g = G.get(s["id"], {}).get(T)
                if g is None:
                    continue
                wet = g >= GAUGE_MM
                pers = at(f0, s["px"], s["py"]) >= m.RAIN_MM
                a1, a2 = at(f0, pos[L - 10][0][i], pos[L - 10][1][i]), at(f0, pos[L - 5][0][i], pos[L - 5][1][i])
                adv = max(a1, a2) >= m.RAIN_MM
                add_heavy(hf["persistence"][L], at(f0, s["px"], s["py"]), g, MM_EDGES)
                add_heavy(hf["advection"][L], (a1 + a2) / 2, g, MM_EDGES)
                r0 = at(f0, s["px"], s["py"]); rains = lambda v: v if v >= m.RAIN_MM else 0
                add_amt(af["persistence"][L], rains(r0) / 6, g); add_amt(af["advection"][L], (rains(a1) + rains(a2)) / 12, g)
                c0, c1, c2 = at(s0, s["px"], s["py"]), at(s0, pos[L - 10][0][i], pos[L - 10][1][i]), at(s0, pos[L - 5][0][i], pos[L - 5][1][i])
                add_site("persistence", rains(c0) / 6); add_site("advection", (rains(c1) + rains(c2)) / 12)
                fc["persistence"][L] += cont(pers, wet)
                fc["advection"][L] += cont(adv, wet)
                # ECMWF on the same 10 minutes: rain if it forecast >= GAUGE_MM in the hour that holds them
                hour_end = T if T.minute == 0 else T.replace(minute=0) + timedelta(hours=1)
                e = (E or {}).get(s["id"], {}).get(hour_end)
                if e is not None:
                    fc["ecmwf"][L] += cont(e >= GAUGE_MM, wet); add_heavy(hf["ecmwf"][L], e, g, MM_EDGES)
                    add_amt(af["ecmwf"][L], e / 6, g); add_site("ecmwf", e / 6)
                if P is not None:
                    cxp = min(max(s["px"] / dl.DS - 0.5, 0), P[L].shape[1] - 1.001)
                    cyp = min(max(s["py"] / dl.DS - 0.5, 0), P[L].shape[0] - 1.001)
                    here = lambda Q: [ndimage.map_coordinates(Q[LL], [[cyp], [cxp]], order=1)[0] for LL in (L - 10, L - 5) if LL in Q]
                    pl = max(here(P)); add_heavy(hf["learned"][L], np.mean(here(P2)), g, P_EDGES)
                    lr = pl >= mdl.thr[L - 5] or (L == 10 and pers)      # the first of the two scans is now: the radar itself, as on the site
                    fc["learned"][L] += cont(lr, wet)
                    if P6 is not None:                   # each scan as the page shows it; "now" is the radar itself
                        ch = {LL: [here1(P[LL], cyp, cxp)] + [here1(q, cyp, cxp) for q in P6[LL]] for LL in (L - 10, L - 5) if LL}
                        lim = lambda LL: [mdl.thr[LL]] + [six.thr[LL]] * len(P6[LL])
                        one = lambda LL, mv, B=six.classes_mm, top=30.0: rains(mv) if LL == 0 else shown_mm(mv, ch[LL], lim(LL), B, top)
                        add_site("learned", (one(L - 10, c1, B0, top0) + one(L - 5, c2, B0, top0)) / 12)
                        add_amt(af["learned"][L], (one(L - 10, a1) + one(L - 5, a2)) / 12, g)
    return {"date": f"{day:%Y-%m-%d}", "stations": len(st), "gauge_values": used, "origins": len(origins),
            "now": {k: {"n": v["n"].tolist(), "sum_g": round(v["sum_g"], 2), "sum_x": round(v["sum_x"], 2)} for k, v in now.items()},
            "hourly": {k: {"n": v["n"].tolist(), "sum_g": round(v["sum_g"], 2), "sum_x": round(v["sum_x"], 2)} for k, v in hourly.items()},
            "forecast": {k: {str(L): c.tolist() for L, c in v.items()} for k, v in fc.items()},
            "per_station": {str(k): v.tolist() for k, v in per_station.items() if v[:3].sum()},
            "amounts": {"now": {k: np.round(v, 3).tolist() for k, v in am["now"].items()},
                        "forecast": {k: {str(L): np.round(v, 3).tolist() for L, v in x.items()} for k, x in af.items()}},
            "shown": {"now": np.round(site_now, 3).tolist(),
                      **{r: {k: {str(L): np.round(v, 3).tolist() for L, v in x.items()} for k, x in y.items()} for r, y in site.items()}},
            "heavy": {"now": {k: v.tolist() for k, v in heavy["now"].items()},
                      "forecast": {k: {str(L): c.tolist() for L, c in v.items()} for k, v in heavy["forecast"].items()}},
            "model_to": (json.loads(nets.live.info).get("to") if day > nets.unseen_to.date() and nets.live.ok and nets.live.info else None)}


def heavy_sum(days, get):
    return np.sum([get(d["heavy"]) for d in days if "heavy" in d] or [np.zeros((2, 50), int)], axis=0)


def heavy_cut(h):
    """Where heavy starts, in bins and parts of a bin: the source then says it exactly as often as the gauges."""
    said, want = np.cumsum(h.sum(0)[::-1])[::-1].astype(float), h[0].sum()      # said[k]: values in bin k and up
    k = max(1, int(np.sum(said >= want)) - 1)               # the last bin edge that still says it often enough
    nxt = said[k + 1] if k + 1 < len(said) else 0.0
    return k + float(np.clip((said[k] - want) / max(1.0, said[k] - nxt), 0, 1))


def heavy_n(h, cut):
    k, part = int(cut), 1 - (cut - int(cut))                # the bin that holds the limit counts in part
    a, b = (int(round(float(r[k + 1:].sum() + part * r[k:k + 1].sum()))) for r in h)
    return [a, int(h[0].sum()) - a, b, int(h[1].sum()) - b]


def summary(out_dir, st):
    days = sorted(glob.glob(os.path.join(out_dir, "days", "*.json")))
    D = [json.load(open(p)) for p in days]
    def tot(sel):
        def hv(get):
            return heavy_n(heavy_sum(sel, get), heavy_cut(heavy_sum(D, get)))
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
        S["heavy"] = {"now": {k: hv(lambda h: h["now"][k]) for k in ("raw", "composite")},
                      "forecast": {k: {str(L): hv(lambda h: h["forecast"][k][str(L)]) for L in LEADS} for k in METHODS}} \
            if sel and all("heavy" in d for d in sel) else None
        def am(get):                                       # one scale for each source, from all the days
            s_ = lambda ds: np.sum([get(d["amounts"]) for d in ds if "amounts" in d], axis=0)
            return amt_score(s_(sel), amt_scale(s_(D)))
        S["amounts"] = {"now": {k: am(lambda a: a["now"][k]) for k in ("raw", "composite")},
                        "forecast": {k: {str(L): am(lambda a: a["forecast"][k][str(L)]) for L in LEADS} for k in METHODS}} \
            if sel and all("amounts" in d for d in sel) else None
        def sh(get, key="shown"):                          # as shown on the site: no scaling
            return amt_score(np.sum([get(d[key]) for d in sel], axis=0), 1.0)
        S["shown"] = {"now": {"raw": sh(lambda a: a["now"]["raw"], "amounts"), "corrected": sh(lambda a: a["now"]),
                              "composite": sh(lambda a: a["now"]["composite"], "amounts")},
                      **{r: {k: {str(L): sh(lambda a: a[r][k][str(L)]) for L in LEADS} for k in METHODS} for r in ("gauges", "radar")}} \
            if sel and all("shown" in d for d in sel) else None
        return S
    wet_days = [d for d in D if sum(d["now"]["raw"]["n"][:2]) + sum(d["now"]["composite"]["n"][:2]) > 0]
    res = {"made": datetime.now(IL).strftime("%Y-%m-%d %H:%M"), "gauge_mm": GAUGE_MM, "heavy_mm": HEAVY_MM, "leads": list(LEADS),
           "stations": len(st), "max_km": MAX_KM, "all": tot(wet_days), "week": tot([d for d in wet_days if d["date"] >= f"{date.today() - timedelta(days=7)}"])}
    json.dump(res, open(os.path.join(out_dir, "gauges.json"), "w"), ensure_ascii=False)
    return res


def work_init(archive, composites):
    global W
    W = (Frames(archive), Composites(composites), Networks())      # opened in each process: zip files can't be shared


def work(job):
    d, st, G, E = job; t1 = time.time()
    return d, day_check(d, st, G, *W, E), time.time() - t1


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
    want = [d0 + timedelta(days=k) for k in range((today - d0).days)]
    def done(d):                                           # a day checked before it ended, or before its composites came, is checked again
        p = os.path.join(a.out, "days", f"{d:%Y-%m-%d}.json")
        return os.path.exists(p) and not json.load(open(p)).get("partial")
    if not a.force:
        want = [d for d in want if not done(d)]
    if any(glob.glob(os.path.join(x, f"{today:%Y}", f"{today:%m}", f"{today:%d}", "*.png")) for x in a.archive):
        want.append(today)                                 # today so far, when the radar kept rain pictures
    st = stations(tok)
    print(f"{len(st)} stations within {MAX_KM} km; days to check: {len(want)}", flush=True)
    if want:
        G = gauge_series(st, tok, want[0], want[-1])
        answered = sum(1 for v in G.values() if v)
        if answered < MIN_ANSWERED * len(st):              # keep the results we have rather than thinner ones
            raise SystemExit(f"only {answered}/{len(st)} stations answered: nothing saved, try again later")
        E = ecmwf_series(st, want[0], want[-1])
        print(f"ECMWF: {sum(len(v) for v in E.values())} station-hours", flush=True)
        def jobs():                                        # each day gets only its own hours
            for d in want:
                t0 = datetime.combine(d, datetime.min.time()); t2 = t0 + timedelta(hours=27)
                cut = lambda X: {i: {t: v for t, v in x.items() if t0 <= t <= t2} for i, x in X.items()}
                yield d, st, cut(G), cut(E)
        with Pool(min(4, os.cpu_count() or 1), work_init, (a.archive, a.composites)) as pool:
            for d, r, sec in pool.imap_unordered(work, jobs()):
                r["partial"] = d == today or not glob.glob(os.path.join(a.composites, f"composite-{d:%Y-%m-%d}.zip"))
                json.dump(r, open(os.path.join(a.out, "days", f"{d:%Y-%m-%d}.json"), "w"))
                print(f"{d}: {r['gauge_values']} gauge values, {r['origins']} origins, raw {r['now']['raw']['n']}, "
                      f"composite {r['now']['composite']['n']} ({sec:.0f}s)", flush=True)
    s = summary(a.out, st)
    print("summary:", json.dumps(s["all"]["now"]), flush=True)


if __name__ == "__main__":
    main()
