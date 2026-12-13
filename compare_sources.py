"""Same times, same scoring, two sources: the ims.gov.il image (as archived by the live build) and the raw PPI file
from the IMS data site. Tells whether the source changes the accuracy numbers, and how the frames differ.

usage: python compare_sources.py --files DIR --archive-in DIR --days 2026-12-10,2026-12-11
"""
import argparse, glob, os
from datetime import datetime, timedelta
import numpy as np
from PIL import Image
import nowcast as n
import nowcast2 as m
import declutter
import imsdata
import verify

LEVELS = sorted(n.CB_MM)
FIVE = timedelta(minutes=5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--files"); ap.add_argument("--archive-in"); ap.add_argument("--days"); ap.add_argument("--stats")
    a = ap.parse_args()
    days = set(a.days.split(","))
    raw = {imsdata.scan_time(os.path.basename(p)): p for p in glob.glob(os.path.join(a.files, "*.PPI.*.h5"))}
    web = {}
    for p in glob.glob(os.path.join(a.archive_in, "*", "*", "*", "*.png")):
        t = datetime.strptime("".join(p.split(os.sep)[-4:])[:-4], "%Y%m%d%H%M")
        if t.strftime("%Y-%m-%d") in days:
            web[t] = p
    common = sorted(t for t in web if t in raw)
    print(f"{len(common)} times with both sources")
    mm = np.array([0.0] + LEVELS, np.float32)
    clutter = declutter.Clutter(a.stats, (940, 940))
    load = {"web": lambda t: mm[np.array(Image.open(web[t]))],
            "raw": lambda t: n.quantize(imsdata.decode(open(raw[t], "rb").read())).astype(np.float32)}
    cache = {}

    def frame(src, t, clean=True):
        k = (src, t, clean)
        if k not in cache:
            f = load[src](t)
            cache[k] = clutter.clean(f) if clean else f
        return cache[k]

    # how the frames differ
    stats = {s: [] for s in ("web", "raw")}
    for t in common[::6]:
        for s in stats:
            f0, f1 = frame(s, t, False), frame(s, t)
            stats[s].append(((f0 >= 0.2).sum(), (f1 >= 0.2).sum()))
    for s, v in stats.items():
        v = np.array(v)
        print(f"{s}: wet pixels before cleaning {v[:, 0].mean():.0f}, after {v[:, 1].mean():.0f}")
    both = [((frame("web", t) >= 0.2), (frame("raw", t) >= 0.2)) for t in common[::6]]
    agree = sum((w & r).sum() for w, r in both) / max(1, sum((w | r).sum() for w, r in both))
    print(f"wet pixels in both / in either (after cleaning): {100 * agree:.0f}%")

    # replay the live scoring on both
    origins = [t for t in common if all(t + k * FIVE in web and t + k * FIVE in raw for k in (-6, 12))]
    groups = []
    for t in origins:
        if groups and t - groups[-1][0] < timedelta(minutes=15):
            groups[-1].append(t)
        else:
            groups.append([t])
    verify.DL.ok = False
    tot = {s: {k: verify.zero() for k in ("adv", "per", "nb")} for s in ("web", "raw")}
    by_day = {}
    for s in tot:                                   # one source at a time: the motion cache is keyed by time only
        m._PAIR.clear(); cache.clear()
        for group in groups:
            end = group[-1] + timedelta(minutes=60)
            span = [end - (23 - j) * FIVE for j in range(24)]
            allf = [(t, frame(s, t)) for t in span if t in web and t in raw]
            for t0, c in verify.verify_each(allf, [], only=set(group)).items():
                if c["complete"]:
                    d = by_day.setdefault((s, t0.strftime("%Y-%m-%d")), verify.zero())
                    for k in tot[s]:
                        for i in range(12):
                            for j in range(3):
                                tot[s][k][i][j] += c[k][i][j]
                                if k == "adv":
                                    d[i][j] += c[k][i][j]
            if len(cache) > 400:
                cache.clear()
    csi = lambda c: round(100 * c[0] / sum(c), 1) if sum(c) else None
    print(f"\n{len(origins)} forecasts. CSI at 5, 15, 30, 45, 60 minutes:")
    for k in ("adv", "per", "nb"):
        for s in ("web", "raw"):
            print(f"{k:4} {s}: {[csi(tot[s][k][i]) for i in (0, 2, 5, 8, 11)]}")
    print("forecast (adv) at 15 minutes, per day:")
    for d in sorted({d for _, d in by_day}):
        print(" ", d, " ".join(f"{s} {csi(by_day[(s, d)][2])} ({sum(by_day[(s, d)][2])} cases)" for s in ("web", "raw") if (s, d) in by_day))


if __name__ == "__main__":
    main()
