"""ECMWF precipitation forecast from Open-Meteo, on a 0.25° grid over the radar area.

Snapshots are kept in STATS_DIR/nwp.json (on the stats branch), so that a radar forecast made at time T
is compared with the ECMWF forecast that was already available at T. A new snapshot is fetched at most
once an hour: Open-Meteo's free API allows ~10,000 location-calls a day, and this grid is ~100 points.
"""
import json, os, urllib.parse, urllib.request
from datetime import datetime, timedelta

MODELS = ["ecmwf_ifs", "ecmwf_ifs025"]          # 9 km HRES if offered, else the 0.25° open data
LATS = [29.75 + 0.25 * i for i in range(15)]     # 29.75 .. 33.25
LONS = [34.25 + 0.25 * j for j in range(7)]      # 34.25 .. 35.75
POINTS = [(la, lo) for la in LATS for lo in LONS]
EVERY = timedelta(minutes=55)
KEEP = 4                                          # snapshots to keep (~4 hours)
TFMT = "%Y-%m-%dT%H:%M:00"


def history(start_date, end_date, model="ecmwf_ifs025"):
    """ECMWF hourly precipitation for past days from Open-Meteo's historical forecast archive, as one snapshot
    that rain_at() can use for any origin. The archive is stitched from the first hours of each model run, so
    it is somewhat fresher than what the live build had at the time (the run then available, ~6-12 h old):
    for ECMWF this is, if anything, a little optimistic."""
    q = {"latitude": ",".join(f"{la:.2f}" for la, _ in POINTS),
         "longitude": ",".join(f"{lo:.2f}" for _, lo in POINTS),
         "hourly": "precipitation", "models": model, "timezone": "Asia/Jerusalem",
         "start_date": start_date, "end_date": end_date}
    url = "https://historical-forecast-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": "hafugeshem-nowcast"})
    data = json.loads(urllib.request.urlopen(req, timeout=120).read())
    if isinstance(data, dict):
        if data.get("error"):
            raise RuntimeError(data.get("reason"))
        data = [data]
    precip = [loc["hourly"]["precipitation"] for loc in data]
    if all(v is None for row in precip for v in row):
        raise RuntimeError("no precipitation values")
    return {"model": model + " (archive)", "times": data[0]["hourly"]["time"], "precip": precip,
            "fetched_il": "2000-01-01T00:00:00"}


def _fetch(model, period=None):
    q = {"latitude": ",".join(f"{la:.2f}" for la, _ in POINTS),
         "longitude": ",".join(f"{lo:.2f}" for _, lo in POINTS),
         "hourly": "precipitation", "models": model, "timezone": "Asia/Jerusalem",
         **(period or {"past_hours": 3, "forecast_hours": 4})}
    url = "https://api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q)
    req = urllib.request.Request(url, headers={"User-Agent": "hafugeshem-nowcast"})
    data = json.loads(urllib.request.urlopen(req, timeout=40).read())
    if isinstance(data, dict):
        if data.get("error"):
            raise RuntimeError(data.get("reason"))
        data = [data]
    times = data[0]["hourly"]["time"]
    precip = [loc["hourly"]["precipitation"] for loc in data]
    if all(v is None for row in precip for v in row):
        raise RuntimeError("no precipitation values")
    return {"model": model, "times": times, "precip": precip}


def update(stats_dir, now_il):
    """Fetch a snapshot if the newest is older than EVERY. Returns the list of snapshots (oldest first)."""
    path = os.path.join(stats_dir, "nwp.json") if stats_dir else None
    snaps = json.load(open(path))["snapshots"] if path and os.path.exists(path) else []
    if snaps and now_il - datetime.strptime(snaps[-1]["fetched_il"], TFMT) < EVERY:
        return snaps
    err = None
    for model in MODELS:
        try:
            s = _fetch(model)
            s["fetched_il"] = now_il.strftime(TFMT)
            snaps = (snaps + [s])[-KEEP:]
            if path:
                with open(path, "w") as fh:
                    json.dump({"points": POINTS, "snapshots": snaps}, fh, separators=(",", ":"))
            print(f"nwp: fetched {model}, {len(POINTS)} points")
            return snaps
        except Exception as e:      # model not offered, rate limit, network: try the next / skip
            err = e
    print("nwp: fetch failed:", err)
    return snaps


OUTLOOK_EVERY = timedelta(hours=3)                # ECMWF has four runs a day
OUTLOOK_MAX_AGE = timedelta(hours=24)             # an older one is not shown
OUTLOOK_DAYS = 7
RAIN_H, RAIN_6H = 0.1, 0.5                        # rain starts: an hour with 0.1 mm and 0.5 mm within 6 hours.
#   17/11-18/12/2026 against the radar: 83% of such starts had radar rain within 6 hours, about on time (median 1 h
#   early); without the 6-hour rule 80%; with 0.3 mm/h 92%, but it named the start about 4 hours late


def outlook(stats_dir, now_il):
    """For the page, when the radar has no rain coming: ECMWF rain of the next days per grid point, as the hours
    (from `t0`) in which rain starts: [rain, or null; any drizzle, or null], after the radar forecast's end."""
    path = os.path.join(stats_dir, "outlook.json") if stats_dir else None
    try:
        o = json.load(open(path)) if path and os.path.exists(path) else None
    except ValueError:
        o = None
    age = lambda: now_il - datetime.strptime(o["fetched_il"], TFMT)
    if not o or age() >= OUTLOOK_EVERY:
        for model in MODELS:
            try:
                s = _fetch(model, {"forecast_days": OUTLOOK_DAYS})
                o = {"fetched_il": now_il.strftime(TFMT), **s}
                if path:
                    with open(path, "w") as fh:
                        json.dump(o, fh, separators=(",", ":"))
                print(f"outlook: fetched {model}")
                break
            except Exception as e:
                print(f"outlook: {model} failed:", e)
    if not o or age() > OUTLOOK_MAX_AGE:
        return None
    # the amount at time T fell in the hour before it
    starts = [datetime.strptime(t, "%Y-%m-%dT%H:%M") - timedelta(hours=1) for t in o["times"]]
    first = next((i for i, t in enumerate(starts) if t + timedelta(hours=1) > now_il + timedelta(minutes=90)), None)
    if first is None or len(starts) - first < 48:
        return None
    hours = []
    for row in o["precip"]:
        if any(v is None for v in row[first:first + 48]):
            hours.append(None)                                # no answer for this point
            continue
        p = [v or 0 for v in row]
        wet = [i for i in range(first, len(p)) if p[i] >= RAIN_H - 1e-6]
        rain = next((i for i in wet if sum(p[i:i + 6]) >= RAIN_6H - 1e-6), None)
        hours.append([None if rain is None else rain - first, wet[0] - first if wet else None])
    return {"t0": starts[first].strftime(TFMT), "until": starts[-1].strftime(TFMT), "lats": LATS, "lons": LONS,
            "hours": hours}


def rain_at(snaps, origin, target, thr):
    """ECMWF says rain at `target` (per point, list of bool/None), using the newest snapshot fetched
    no later than `origin`. Hourly totals: precipitation of the hour that ends at the next full hour."""
    usable = [s for s in snaps if datetime.strptime(s["fetched_il"], TFMT) <= origin]
    if not usable:
        return None, None
    s = usable[-1]
    hour_end = (target + timedelta(minutes=59)).replace(minute=0, second=0, microsecond=0)
    key = hour_end.strftime("%Y-%m-%dT%H:%M")
    if key not in s["times"]:
        return None, s["model"]
    k = s["times"].index(key)
    return [None if row[k] is None else row[k] >= thr for row in s["precip"]], s["model"]
