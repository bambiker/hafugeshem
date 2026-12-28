"""Fill the archive and the accuracy record from the month of raw radar files kept on the IMS data site.

usage: python backfill.py --files DIR [--archive DIR] [--stats DIR] [--archive-in DIR]
  --files       downloaded PPI files (iltlv.YYYYmmddHHMMSS.PPI.NNNN.h5)
  --archive-in  or read frames from an archive checkout instead (YYYY/MM/DD/HHMM.png), for testing
  --archive     archive checkout: raw frames around rain are added (YYYY/MM/DD/HHMM.png), as the live build does
  --stats       stats checkout: every rainy origin is scored as the live build would have; days before the live
                record go to backfill/YYYY-MM.json (read by the site; the live record wins, see verify.load_stats),
                days of the live record to backfill/overlap-YYYY-MM.json (only to compare with the live numbers)

Frames are read lazily (a month of 940x940 frames does not fit in memory). With no ECMWF snapshots for the
past, ECMWF comes from Open-Meteo's historical forecast archive (see nwp.history). The learned model is left
out: it is trained on these same days.
"""
import argparse, bisect, glob, json, os, pickle, sys, time
from datetime import datetime, timedelta
import numpy as np
from PIL import Image
import nowcast as n
import nowcast2 as m
import declutter
import imsdata
import verify
import nwp

FIVE = timedelta(minutes=5)
WET_FRAC = 0.001          # as build.ARCHIVE_WET_FRAC / train_dl.py
NEAR = timedelta(minutes=105)  # live build archives a frame when its ~1h45 listing had rain
WINDOW = 24                    # frames the live build works with (2 hours)
LEVELS = sorted(n.CB_MM)


def levels(f):
    lv = np.zeros(f.shape, np.uint8)
    for i, v in enumerate(LEVELS, start=1):
        lv[f >= v] = i
    return lv


def sources(args):
    """{local time: loader returning mm/h (colour-scale steps)}."""
    out = {}
    if args.files:
        for p in glob.glob(os.path.join(args.files, "*.PPI.*.h5")):
            out[imsdata.scan_time(os.path.basename(p))] = (lambda p=p: n.quantize(imsdata.decode(open(p, "rb").read())))
    if args.archive_in:
        mm = np.array([0.0] + LEVELS)
        for p in glob.glob(os.path.join(args.archive_in, "*", "*", "*", "*.png")):
            t = datetime.strptime("".join(p.split(os.sep)[-4:])[:-4], "%Y%m%d%H%M")
            out.setdefault(t, lambda p=p: mm[np.array(Image.open(p))])
    return out


class Frames:
    """Lazy frames with a small cache: raw (for the archive) and cleaned (for scoring)."""
    def __init__(self, src, clutter):
        self.src, self.clutter, self.cache = src, clutter, {}

    def get(self, t):
        if t not in self.cache:
            if len(self.cache) > 80:
                for k in sorted(self.cache)[:40]:
                    del self.cache[k]
            raw = self.src[t]().astype(np.float32)
            self.cache[t] = (raw, self.clutter.clean(raw))
        return self.cache[t]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files"); ap.add_argument("--archive-in"); ap.add_argument("--archive"); ap.add_argument("--stats")
    ap.add_argument("--before", help="score only days before this one (default: first day of the live record)")
    ap.add_argument("--no-ecmwf", action="store_true", help="skip the ECMWF comparison (Open-Meteo archive)")
    ap.add_argument("--fold-models", help="folder of train_dl.py --save-folds: score the learned forecast too, each moment "
                                          "with the network that was not trained on it")
    ap.add_argument("--learned-from", default="2026-12-14", help="with --fold-models: first day to score it")
    ap.add_argument("--snapshots", help="pickled list of ECMWF snapshots to use instead of asking Open-Meteo")
    ap.add_argument("--until", help="score only origins before this time (the live record's first_origin), YYYY-MM-DDTHH:MM:SS")
    ap.add_argument("--days", help="score only these days (comma separated); other days in the files are kept")
    args = ap.parse_args()
    src = sources(args)
    times = sorted(src)
    if not times:
        sys.exit("no frames")
    print(f"{len(times)} frames, {times[0]} .. {times[-1]}")
    clutter = declutter.Clutter(args.stats, (940, 940))
    F = Frames(src, clutter)

    # pass 1: which frames have rain (after cleaning)
    t1 = time.time()
    wet = {}
    for k, t in enumerate(times):
        try:
            wet[t] = (F.get(t)[1] >= m.SOLID_MM).mean() > WET_FRAC
        except Exception as e:
            print("unreadable", t, e); src.pop(t)
        if k % 500 == 0:
            print(f"  scanned {k}/{len(times)} ({time.time() - t1:.0f}s)", flush=True)
    times = sorted(src)
    wet_t = [t for t in times if wet.get(t)]
    print(f"{len(wet_t)} frames with rain")
    def near(t, d):                                          # a rainy frame within d of t
        i = bisect.bisect_left(wet_t, t - d)
        return i < len(wet_t) and wet_t[i] <= t + d

    # archive: raw frames near rain
    if args.archive:
        added = 0
        for t in times:
            fp = os.path.join(args.archive, f"{t:%Y/%m/%d}", f"{t:%H%M}.png")
            if os.path.exists(fp) or not near(t, NEAR):
                continue
            os.makedirs(os.path.dirname(fp), exist_ok=True)
            Image.fromarray(levels(F.get(t)[0]), "L").save(fp, optimize=True); added += 1
        print(f"archive: {added} frames added")

    if not args.stats:
        return
    live_days = [d for p in glob.glob(os.path.join(args.stats, "????-??.json")) for d in json.load(open(p))["days"]]
    first_live = args.before or min(live_days or ["9999"])
    print("scoring days before", first_live)
    verify.DL.ok = False                                     # trained on these days: no fair score
    LIVE = verify.dl.Model()
    live_to = datetime.strptime(json.loads(LIVE.info)["to"], "%Y-%m-%d %H:%M") if LIVE.ok and LIVE.info else datetime.max
    folds = []                                               # [(sorted held-out times, network)]
    for p in sorted(glob.glob(os.path.join(args.fold_models, "fold*.npz"))) if args.fold_models else []:
        mdl = verify.dl.Model(p)
        folds.append(([datetime.strptime(s, "%Y-%m-%d %H:%M") for s in json.loads(mdl.info)["held_out"]], mdl))
    def unseen(t):
        """The network trained without the rainy period around t (its held-out moments are the nearest), or none."""
        gap, _, mdl = min((min(abs(t - h) for h in held), i, mdl) for i, (held, mdl) in enumerate(folds))
        if gap <= timedelta(hours=2):
            return mdl
        return LIVE if LIVE.ok and t > live_to else None      # days after the live model's training: unseen by it too
    # origins: frames before the live record whose next hour or last half hour has rain, in runs of 18
    # days of the live record are scored too, into overlap-YYYY-MM.json (not read by the site), to check that
    # the replay gives the same numbers as the live build did
    only_days = set(args.days.split(",")) if args.days else None
    origins = [t for t in times if near(t, timedelta(minutes=60)) and (not only_days or t.strftime("%Y-%m-%d") in only_days)]
    if args.until:
        origins = [t for t in origins if t < datetime.fromisoformat(args.until)]
    snaps = []
    if args.snapshots:
        snaps = pickle.load(open(args.snapshots, "rb"))
    elif not args.no_ecmwf:
        try:
            snaps = [nwp.history(min(times).strftime("%Y-%m-%d"), max(times).strftime("%Y-%m-%d"))]
            print("ECMWF archive:", len(snaps[0]["times"]), "hours")
        except Exception as e:
            print("ECMWF archive failed, scoring without it:", e)
    days, done, t1 = {}, 0, time.time()
    # replay the live build: every 15 minutes it scores the origins that just got their full hour, using the
    # 2 hours of frames it has (the scoring area depends on that window, so use the same one)
    groups = []
    for t in origins:
        if groups and t - groups[-1][0] < timedelta(minutes=15) and t.date() == groups[-1][0].date():
            groups[-1].append(t)
        else:
            groups.append([t])
    for g, group in enumerate(groups):
        end = group[-1] + timedelta(minutes=60)
        span = [end - (WINDOW - 1 - j) * FIVE for j in range(WINDOW)]
        allf = [(t, F.get(t)[1]) for t in span if t in src]
        if len(allf) < 8:
            continue
        learned = unseen(group[0]) if folds and group[0].strftime("%Y-%m-%d") >= args.learned_from else None
        if folds:
            verify.DL = learned or type("Off", (), {"ok": False})()
        res = verify.verify_each(allf, snaps, only=set(group), lean=True)
        for t0, c in res.items():
            if not c["complete"]:
                continue
            e = days.setdefault(t0.strftime("%Y-%m-%d"), {"forecasts": 0})
            e["forecasts"] += 1
            if c.get("has_nwp"):
                e["nwp_forecasts"] = e.get("nwp_forecasts", 0) + 1
            for key in verify.KEYS:
                if key not in c or (key in ("dl", "g_dl") and learned is None):
                    continue
                e.setdefault(key, verify.zero())
                for i in range(len(verify.LEADS)):
                    for j in range(3):
                        e[key][i][j] += c[key][i][j]
            done += 1
        if g % 20 == 0:
            print(f"  scored {done}/{len(origins)} origins ({time.time() - t1:.0f}s)", flush=True)
    os.makedirs(os.path.join(args.stats, "backfill"), exist_ok=True)
    for month in sorted({d[:7] for d in days}):
        for prefix, pick in (("", lambda d: d < first_live), ("overlap-", lambda d: d >= first_live)):
            sel = {d: v for d, v in sorted(days.items()) if d.startswith(month) and pick(d)}
            if not sel:
                continue
            path = os.path.join(args.stats, "backfill", prefix + month + ".json")
            old = json.load(open(path))["days"] if only_days and os.path.exists(path) else {}
            old.update(sel)                                  # with --days, the other days already there stay
            with open(path, "w") as fh:
                json.dump({"leads": verify.LEADS, "source": "IMS data site raw files, scored afterwards (backfill.py)",
                           "days": dict(sorted(old.items()))}, fh, separators=(",", ":"))
                fh.write("\n")
    print("days scored:", ", ".join(f"{d}:{v['forecasts']}" for d, v in sorted(days.items())))


if __name__ == "__main__":
    main()
