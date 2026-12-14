"""Same times, same scoring, two sources: the ims.gov.il image (as archived by the live build) and the raw PPI file
from the IMS data site. Tells whether the source changes the accuracy numbers, and how the frames differ.

usage: python compare_sources.py --files DIR --archive-in DIR --days 2026-12-10,2026-12-11
"""
import argparse, glob, os
from scipy import ndimage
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
    ap.add_argument("--breakdown-only", action="store_true", help="only how the frames differ, no scoring")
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

    breakdown(common, frame)
    if a.breakdown_only:
        return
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


def breakdown(common, frame):
    """Where the two sources disagree: by distance (a shift of a pixel or two, or rain only one of them has),
    by rain strength and by distance from the radar; plus how smooth and how fragmented each one is."""
    PX_KM = 0.59521                                          # pixel size, from the raw files' metadata
    yy, xx = np.mgrid[0:940, 0:940]
    rng = np.hypot(xx - 469.5, yy - 469.5) * PX_KM            # the radar is in the middle of the grid
    RB = [(0, 50), (50, 100), (100, 150), (150, 200), (200, 400)]
    IB = [(0.2, 0.7), (0.7, 4), (4, 13), (13, 999)]
    st = ndimage.generate_binary_structure(2, 2)
    acc = {s: {"wet": 0, "exact": 0, "1px": 0, "2px": 0, "only": 0,
               "only_r": np.zeros(len(RB)), "wet_r": np.zeros(len(RB)),
               "only_i": np.zeros(len(IB)), "wet_i": np.zeros(len(IB)),
               "cells": 0, "flat": 0, "edge": 0, "lvl_change": 0} for s in ("web", "raw")}
    both_lv = []
    lv_of = lambda f: np.searchsorted(LEVELS, f, side="right")
    sample = common[::3]
    for t in sample:
        F = {s: frame(s, t) for s in ("web", "raw")}
        W = {s: F[s] >= 0.2 for s in F}
        for s, o in (("web", "raw"), ("raw", "web")):
            w, other = W[s], W[o]
            d1 = ndimage.binary_dilation(other, st); d2 = ndimage.binary_dilation(d1, st)
            a_ = acc[s]
            a_["wet"] += w.sum(); a_["exact"] += (w & other).sum(); a_["1px"] += (w & d1).sum(); a_["2px"] += (w & d2).sum()
            only = w & ~d2
            a_["only"] += only.sum()
            for k, (r0, r1) in enumerate(RB):
                band = (rng >= r0) & (rng < r1)
                a_["only_r"][k] += (only & band).sum(); a_["wet_r"][k] += (w & band).sum()
            for k, (i0, i1) in enumerate(IB):
                band = (F[s] >= i0) & (F[s] < i1)
                a_["only_i"][k] += (only & band).sum(); a_["wet_i"][k] += (w & band).sum()
            # texture: separate rain cells, pixels on a cell edge, and neighbours on another colour step
            a_["cells"] += ndimage.label(w, st)[1]
            a_["edge"] += (w & ~ndimage.binary_erosion(w, st)).sum()
            lv = lv_of(F[s])
            diff = (lv[1:, :] != lv[:-1, :]) & w[1:, :] & w[:-1, :]
            a_["lvl_change"] += diff.sum(); a_["flat"] += (w[1:, :] & w[:-1, :]).sum()
        both = W["web"] & W["raw"]
        both_lv.append(lv_of(F["raw"])[both].astype(int) - lv_of(F["web"])[both].astype(int))
    pc = lambda x, y: f"{100 * x / max(1, y):.0f}%"
    print(f"\n=== breakdown over {len(sample)} frames (after cleaning, rain = 0.2 mm/h and up)")
    for s, o in (("web", "raw"), ("raw", "web")):
        a_ = acc[s]
        print(f"{s}: {a_['wet'] / len(sample):.0f} rain px a frame; also rain in {o}: same px {pc(a_['exact'], a_['wet'])}, "
              f"within 1 px {pc(a_['1px'], a_['wet'])}, within 2 px {pc(a_['2px'], a_['wet'])}; "
              f"only in {s} (no {o} rain within 2 px): {pc(a_['only'], a_['wet'])}")
        print("   only-here share by distance from radar: " +
              ", ".join(f"{r0}-{r1} km {pc(a_['only_r'][k], a_['wet_r'][k])} of {a_['wet_r'][k] / len(sample):.0f}px" for k, (r0, r1) in enumerate(RB)))
        print("   only-here share by strength: " +
              ", ".join(f"{i0}-{i1 if i1 < 999 else '+'} mm/h {pc(a_['only_i'][k], a_['wet_i'][k])} of {a_['wet_i'][k] / len(sample):.0f}px" for k, (i0, i1) in enumerate(IB)))
        print(f"   texture: {a_['cells'] / len(sample):.0f} separate rain cells a frame, "
              f"{pc(a_['edge'], a_['wet'])} of rain px on a cell edge, "
              f"{pc(a_['lvl_change'], a_['flat'])} of neighbouring rain px on a different colour step")
    d = np.concatenate(both_lv) if both_lv else np.array([0])
    print(f"where both have rain: raw stronger by >=1 colour step {pc((d > 0).sum(), d.size)}, "
          f"same {pc((d == 0).sum(), d.size)}, weaker {pc((d < 0).sum(), d.size)} (mean {d.mean():+.2f} steps)")


if __name__ == "__main__":
    main()
