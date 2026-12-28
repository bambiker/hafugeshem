"""Why is the success against the rain gauges higher than against the radar? One day, the same forecast times, in steps:
A the site's own score: the whole map, against the radar picture of that moment
B the same, only at the gauge stations
C at the stations, against the radar, rain at any time in the 10 minutes (as a gauge counts it)
D at the stations, against the gauges (from the gauges branch)
Only the list of stations is asked from the gauge API. Prints totals only.
  python gauge_vs_radar.py --archive DIR --gauges DIR --day 2026-12-28"""
import argparse, json, os
from datetime import date, datetime, timedelta
from multiprocessing import Pool
import numpy as np
import gauge_check as gc, verify

LEADS, five = gc.LEADS, timedelta(minutes=5)
KEY = {"persistence": "per", "advection": "adv", "learned": "dl"}
F = ST = None


def part(t0s):
    """A and B for some forecast times."""
    out = {k: {m: np.zeros((6, 3), int) for m in KEY} for k in "AB"}
    for t0 in t0s:
        times = [t for t in (t0 + k * five for k in range(-12, 13)) if t in F]
        fr = [(t, F[t]) for t in times]
        # the site scores a map point when it rained there in the last two hours: here in the frames around t0
        for k, pts in (("A", None), ("B", ([s["px"] for s in ST], [s["py"] for s in ST]))):
            r = verify.verify_each(fr, {}, only={t0}, points=pts).get(t0)
            for m, key in KEY.items() if r else ():
                out[k][m] += np.array([r[key][verify.LEADS.index(L)] for L in LEADS])
    return out


def main():
    global F, ST
    ap = argparse.ArgumentParser(); ap.add_argument("--archive", action="append"); ap.add_argument("--gauges"); ap.add_argument("--day")
    ap.add_argument("--fake", action="store_true", help="made-up stations, without the API"); a = ap.parse_args()
    d = date.fromisoformat(a.day); F = gc.Frames(a.archive); saved = json.load(open(os.path.join(a.gauges, "days", f"{d}.json")))
    rg = np.random.default_rng(0)
    ST = [{"id": i, "px": rg.uniform(420, 560), "py": rg.uniform(300, 640), "crow": 0, "ccol": 0, "km": 50} for i in range(76)] if a.fake \
        else gc.stations(os.environ["IMS_API_TOKEN"].strip())
    start = datetime.combine(d, datetime.min.time())
    orig = [t for t in (start + timedelta(minutes=gc.ORIGIN_EVERY * k) for k in range(1440 // gc.ORIGIN_EVERY))
            if all(t - k * five in F for k in range(7))][:saved["origins"]]
    print(f"{d}: {len(orig)} forecast times ({orig[0]:%H:%M}-{orig[-1]:%H:%M}), {len(ST)} stations", flush=True)
    with Pool(4) as p: parts = p.map(part, [orig[k::8] for k in range(8)], chunksize=1)
    res = {k: {m: sum(x[k][m] for x in parts) for m in KEY} for k in "AB"}
    last = orig[-1] + timedelta(minutes=60)
    G = {s["id"]: {} for s in ST}
    for k in range(1, 145):
        T = start + timedelta(minutes=10 * k)
        if T > last or not (T - five in F and T - 2 * five in F): continue
        for s in ST: G[s["id"]][T] = .1 if max(gc.at(F[T - five], s["px"], s["py"]), gc.at(F[T - 2 * five], s["px"], s["py"])) >= gc.m.RAIN_MM else 0.
    r = gc.day_check(d, ST, G, F, gc.Composites("none"), gc.Networks())
    for k, src in (("C", r), ("D", saved)):
        res[k] = {m: np.array([src["forecast"][m][str(L)][:3] for L in LEADS]) for m in KEY}
    for k, t in zip("ABCD", ("whole map, radar at that moment", "stations, radar at that moment", "stations, radar within 10 minutes", "stations, gauges")):
        for m, v in res[k].items():
            print(f"{k} {t:34s} {m:12s}", " ".join(f"{100 * x[0] / max(1, x.sum()):5.1f}" for x in v), "  cases", int(v[2].sum()), flush=True)


if __name__ == "__main__":
    main()
