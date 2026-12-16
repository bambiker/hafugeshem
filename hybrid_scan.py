"""Hybrid scan: in each place, the lowest radar elevation that is not blocked (by the hills of Judea and Samaria,
buildings...), from the full volume files (PVOL, 16 elevations) instead of the 0.3° base scan alone.

Which elevation a place gets is learned from the month itself, against the IMS composite (radars + gauges):
for each place and elevation, the share of the composite's rain that elevation saw. A place gets the lowest
elevation that sees nearly as much as the best one, with the beam centre at most HMAX above the ground level
of the radar (higher beams see over the rain, or into melting snow). Learned on odd days, scored on even days
and the other way round; the map for the site is then learned on all days.

  python hybrid_scan.py --cache pvcache --comp compcache --out hybrid [--samples 220]
"""
import argparse, html as _h, io, math, os, re, time, urllib.parse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import numpy as np
import h5py
from scipy import ndimage
import imsdata, dl
import compare_composite as cc

PVOL_RE = re.compile(r"iltlv\.(\d{8})T(\d{6})Z\.PVOL\.h5")
N, PX = 940, 595.21
MAX_EL = 8                  # elevations used: 0.3 .. 4.5 deg
HMAX = 3.0                  # km, highest beam centre allowed
KR = 4 / 3 * 6371.0         # effective earth radius, km
SHIFT = (-4, 0)
COMP_RAIN, RAW_RAIN = 0.3, 0.2
TOWNS = {"Jerusalem": (31.778, 35.215), "Tel Aviv": (32.08, 34.78), "Haifa": (32.79, 34.99), "Beer Sheva": (31.25, 34.79),
         "Ashdod": (31.80, 34.65), "Modiin": (31.90, 35.01), "Netanya": (32.33, 34.86), "Ariel": (32.10, 35.17),
         "Bet Shemesh": (31.75, 34.99), "Hebron": (31.53, 35.10), "Afula": (32.61, 35.29), "Gaza coast": (31.50, 34.45)}


def pvol_listing():
    page = urllib.parse.unquote(_h.unescape(imsdata._curl(imsdata.RAW, timeout=120).decode("utf-8", "replace")))
    rows = {}
    for m in re.finditer(r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}:\d{2})\s*(AM|PM)?\s+(\d+)\s+<A HREF=\"[^\"]*?(iltlv\.\d{8}T\d{6}Z\.PVOL\.h5)", page, re.I):
        fmt = "%m/%d/%Y %I:%M %p" if m.group(3) else "%m/%d/%Y %H:%M"
        up = datetime.strptime(f"{m.group(1)} {m.group(2)}" + (f" {m.group(3)}" if m.group(3) else ""), fmt)
        name = m.group(5); g = PVOL_RE.search(name)
        t = datetime.strptime(g.group(1) + g.group(2), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).astimezone(imsdata.IL).replace(tzinfo=None)
        slot = t.replace(second=0) - timedelta(minutes=t.minute % 5)
        rows[slot] = (name, int(m.group(4)), (up - t).total_seconds() / 60)
    if not rows:
        names = re.findall(r"iltlv\.[^\"<> ]+", page)
        print("no PVOL in the listing; kinds of files there:", Counter(re.sub(r"\d", "#", x) for x in names).most_common(8))
    return rows


class Grid:
    """Index arrays from the polar sweeps to the 940x940 grid (azimuthal equidistant around the radar)."""
    def __init__(self):
        ii, jj = np.mgrid[0:N, 0:N]
        x = (jj - (N - 1) / 2) * PX; y = ((N - 1) / 2 - ii) * PX
        self.az = (np.degrees(np.arctan2(x, y)) + 360) % 360
        self.s = np.hypot(x, y)
        self.idx = {}

    def take(self, el, rstart, rscale, nrays, nbins, polar):
        key = (round(el, 2), rstart, rscale, nrays, nbins)
        if key not in self.idx:
            r = self.s / math.cos(math.radians(el))
            b = ((r - rstart * 1000) / rscale).astype(np.int32)
            ray = np.floor(self.az * nrays / 360 + 0.5).astype(np.int32) % nrays
            ok = (b >= 0) & (b < nbins)
            self.idx[key] = (ray[ok], b[ok], ok)
        ray, b, ok = self.idx[key]
        out = np.zeros((N, N), np.float32); out[ok] = polar[ray, b]
        return out


def read_pvol(data, grid):
    """{elevation: rain rate mm/h on the grid} from the clutter-filtered reflectivity (DBZH), Marshall-Palmer."""
    out = {}
    with h5py.File(io.BytesIO(data), "r") as f:
        for k in f:
            if not k.startswith("dataset"):
                continue
            w = f[k]["where"].attrs; el = float(w["elangle"])
            q = None
            for dk in f[k]:
                if dk.startswith("data") and f[k][dk]["what"].attrs.get("quantity", b"") in (b"DBZH", "DBZH"):
                    q = f[k][dk]; break
            if q is None:
                continue
            wh = q["what"].attrs; d = q["data"][:].astype(np.float32)
            z = d * float(wh["gain"]) + float(wh["offset"])
            bad = (d == float(wh["nodata"])) | (d == float(wh["undetect"]))
            rate = np.where(bad, 0.0, (10 ** (z / 10) / 200) ** (1 / 1.6)).astype(np.float32)
            rate[rate < 0.1] = 0
            out[el] = grid.take(el, float(w["rstart"]), float(w["rscale"]), d.shape[0], d.shape[1], rate)
    return dict(sorted(out.items())[:MAX_EL])


def beam_h(s_km, el):
    r = s_km / math.cos(math.radians(el))
    return np.sqrt(r ** 2 + KR ** 2 + 2 * r * KR * math.sin(math.radians(el))) - KR + 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="pvcache"); ap.add_argument("--comp", default="compcache")
    ap.add_argument("--out", default="hybrid"); ap.add_argument("--samples", type=int, default=220)
    args = ap.parse_args()
    for d in (args.cache, args.comp, args.out):
        os.makedirs(d, exist_ok=True)
    lines = []
    P = lambda s: (print(s, flush=True), lines.append(s))

    pv = pvol_listing()
    if not pv:
        return
    lag = np.array([v[2] for v in pv.values()]); size = np.array([v[1] for v in pv.values()]) / 1e6
    P(f"PVOL files: {len(pv)}, {min(pv):%d/%m %H:%M} .. {max(pv):%d/%m %H:%M}; size median {np.median(size):.1f} MB; "
      f"up on the site after (min, name time = scan start): median {np.median(lag):.1f}, 10-90% {np.percentile(lag, 10):.1f}..{np.percentile(lag, 90):.1f}")

    comps, _, _ = cc.comp_listing()
    def get_comp(t):
        p = os.path.join(args.comp, comps[t])
        if not (os.path.exists(p) and os.path.getsize(p) > 0):
            open(p, "wb").write(imsdata._curl(cc.COMP + comps[t]))
        return open(p, "rb").read()
    ri, ci, cok = cc.site_to_comp_index()
    valid = cok & np.roll(np.roll(cok, SHIFT[0], 0), SHIFT[1], 1)
    def comp_site(t):
        c = cc.decode_comp(get_comp(t))
        return np.roll(np.roll(np.where(cok, c[ri, ci], 0.0).astype(np.float32), SHIFT[0], 0), SHIFT[1], 1)
    t1 = time.time()
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(get_comp, sorted(comps)))
    print(f"composites downloaded ({time.time() - t1:.0f}s)", flush=True)
    yy, xx = np.mgrid[0:N, 0:N]
    s_km = np.hypot(xx - (N - 1) / 2, yy - (N - 1) / 2) * PX / 1000
    inside = valid & (s_km <= 150)
    # rainy composites whose two scans have a volume file, at least 30 minutes apart
    cand = []
    for c in sorted(comps):
        if (c - timedelta(minutes=10)) in pv and (c - timedelta(minutes=5)) in pv:
            cand.append(c)
    rainy = []
    for c in cand:
        try:
            C = comp_site(c)
        except Exception:
            continue
        if (C[inside] >= COMP_RAIN).mean() >= 0.01 and (not rainy or c - rainy[-1] >= timedelta(minutes=30)):
            rainy.append(c)
    P(f"{len(cand)} composites with both volume files, {len(rainy)} rainy ones 30+ min apart")
    if len(rainy) > args.samples:
        rainy = [rainy[i] for i in np.linspace(0, len(rainy) - 1, args.samples).astype(int)]
    need = sorted({pv[c - timedelta(minutes=m)][0] for c in rainy for m in (5, 10)})
    t1 = time.time()
    def get_pv(nm):
        p = os.path.join(args.cache, nm)
        if os.path.exists(p) and os.path.getsize(p) > 0:
            return
        for k in range(3):                       # big files, slow site: long timeout, a few tries, skip on failure
            try:
                open(p, "wb").write(imsdata._curl(imsdata.RAW + nm, timeout=300)); return
            except Exception as e:
                print("  retry", nm, str(e)[-80:], flush=True)
    with ThreadPoolExecutor(2) as ex:            # gently: the live site reads the same data site every 5 minutes
        for k, _ in enumerate(ex.map(get_pv, need)):
            if k % 20 == 0:
                print(f"  volume files {k}/{len(need)} ({time.time() - t1:.0f}s)", flush=True)
    P(f"{len(need)} volume files downloaded ({time.time() - t1:.0f}s)")

    grid = Grid(); els = None
    h, w = N // dl.DS, N // dl.DS
    acc = {}
    def add(key, A):
        acc[key] = acc.get(key, 0) + A
    t1 = time.time()
    for k, c in enumerate(rainy):
        try:
            a = read_pvol(open(os.path.join(args.cache, pv[c - timedelta(minutes=10)][0]), "rb").read(), grid)
            b = read_pvol(open(os.path.join(args.cache, pv[c - timedelta(minutes=5)][0]), "rb").read(), grid)
        except Exception as e:
            print("unreadable", c, e); continue
        if els is None:
            els = list(a)
        if list(a) != els or list(b) != els:
            continue
        C = dl.coarse(comp_site(c)); cw = C >= COMP_RAIN
        half = c.day % 2
        add(("comp", half), cw.astype(np.float32)); add(("csum", half), np.where(cw, C, 0))
        for e_i, el in enumerate(els):
            R = dl.coarse((a[el] + b[el]) / 2)
            add(("both", half, e_i), (cw & (R >= RAW_RAIN)).astype(np.float32))
            add(("false", half, e_i), (~cw & (R >= RAW_RAIN)).astype(np.float32))
            add(("rsum", half, e_i), np.where(cw, R, 0))
        add(("n", half), 1)
        if k % 20 == 0:
            print(f"  {k}/{len(rainy)} ({time.time() - t1:.0f}s)", flush=True)
    P(f"elevations: {els}")

    cs_km = dl.coarse(s_km.astype(np.float32)); cin = dl.coarse(inside.astype(np.float32)) > 0.99
    H = np.stack([beam_h(cs_km, el) for el in els])
    def pick(halves):
        comp = sum(acc[("comp", hh)] for hh in halves)
        seen = np.stack([sum(acc[("both", hh, e)] for hh in halves) / np.maximum(comp, 1) for e in range(len(els))])
        seen = ndimage.uniform_filter(seen, size=(1, 3, 3))
        ok_h = H <= HMAX; ok_h[0] = True
        best = np.where(ok_h, seen, -1).max(0)
        choice = np.zeros((h, w), int)
        for e in range(len(els) - 1, -1, -1):
            good = ok_h[e] & (seen[e] >= 0.85 * best)
            choice = np.where(good, e, choice)
        choice = np.where(comp >= 10, choice, 0)
        return ndimage.median_filter(choice, 3)
    def score(choice, halves):
        comp = sum(acc[("comp", hh)] for hh in halves)
        both = {e: sum(acc[("both", hh, e)] for hh in halves) for e in range(len(els))}
        fal = {e: sum(acc[("false", hh, e)] for hh in halves) for e in range(len(els))}
        rs = {e: sum(acc[("rsum", hh, e)] for hh in halves) for e in range(len(els))}
        cs = sum(acc[("csum", hh)] for hh in halves)
        sel = lambda D: np.choose(choice, [D[e] for e in range(len(els))])
        return comp, sel(both), sel(fal), sel(rs), cs
    # honest: choose on one half of the days, score on the other
    res = {}
    for name, ch in (("0.3 only", lambda hv: np.zeros((h, w), int)), ("hybrid", pick)):
        tot = None
        for tr, te in (((1,), (0,)), ((0,), (1,))):
            sc = score(ch(tr), te)
            tot = sc if tot is None else tuple(x + y for x, y in zip(tot, sc))
        res[name] = tot
    P("\nof the composite's rain, % the radar saw | false rain (radar wet, composite dry, as % of composite rain) | amount radar/composite")
    for nm, (la, lo) in TOWNS.items():
        x, y = cc.n.to_px(la, lo, N, N); i, j = int(y / dl.DS), int(x / dl.DS); sl = (slice(i - 2, i + 3), slice(j - 2, j + 3))
        row = []
        for name in ("0.3 only", "hybrid"):
            comp, both, fal, rs, cs = res[name]
            row.append(f"{100 * both[sl].sum() / max(comp[sl].sum(), 1):4.0f}% / {100 * fal[sl].sum() / max(comp[sl].sum(), 1):4.0f}% / x{rs[sl].sum() / max(cs[sl].sum(), 1e-6):4.2f}")
        P(f"  {nm:<12} 0.3°: {row[0]}   hybrid: {row[1]}")
    for name in ("0.3 only", "hybrid"):
        comp, both, fal, rs, cs = res[name]
        m = cin & (comp >= 10)
        sp = both[m] / comp[m]
        P(f"  within 150 km, {name:<8}: radar saw {100 * both[m].sum() / comp[m].sum():.0f}% of the composite's rain; "
          f"places seeing under half {100 * (sp < 0.5).mean():.0f}%; false rain {100 * fal[m].sum() / comp[m].sum():.0f}%")
    # the user's question: does a higher beam give amounts closer to the composite (more of the cloud)?
    comp = sum(acc[("comp", hh)] for hh in (0, 1)); cs = sum(acc[("csum", hh)] for hh in (0, 1))
    P("\nrain amount, radar / composite, where the composite saw rain, by elevation and distance from the radar:")
    for lo, hi in ((5, 40), (40, 80), (80, 120), (120, 150)):
        ring = cin & (cs_km >= lo) & (cs_km < hi) & (comp >= 10)
        P(f"  {lo:>3}-{hi:<3} km: " + "  ".join(f"{el}° x{sum(acc[('rsum', hh, e)] for hh in (0, 1))[ring].sum() / max(cs[ring].sum(), 1e-6):.2f}"
                                          f" ({100 * sum(acc[('both', hh, e)] for hh in (0, 1))[ring].sum() / max(comp[ring].sum(), 1):.0f}% seen)"
                                          for e, el in enumerate(els)))
    final = pick((0, 1))
    P("  share of the area per elevation (all days): " + ", ".join(f"{el}°: {100 * (final[cin] == e).mean():.0f}%" for e, el in enumerate(els)))
    np.savez_compressed(os.path.join(args.out, "hybrid_elev.npz"), choice=final.astype(np.uint8), elevations=np.array(els), ds=dl.DS)
    open(os.path.join(args.out, "report.txt"), "w").write("\n".join(lines) + "\n")

    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    import osm_background as osm
    cxp = cyp = (N - 1) / 2 / dl.DS; Rr = 165 / (PX / 1000 * dl.DS)
    x0, x1, y0, y1 = int(cxp - Rr), int(cxp + Rr), int(cyp - Rr), int(cyp + Rr)
    bg = osm.background(osm.lat_of_row(y1, h), osm.lat_of_row(y0, h), osm.lon_of_col(x0, w), osm.lon_of_col(x1, w))
    sub = lambda A: A[y0:y1, x0:x1]; ext = [0, 1, 1, 0]
    comp_all = sum(acc[("comp", hh)] for hh in (0, 1))
    def seen_map(choice):
        both = np.choose(choice, [sum(acc[("both", hh, e)] for hh in (0, 1)) for e in range(len(els))])
        return np.where(cin & (comp_all >= 10), 100 * both / np.maximum(comp_all, 1), np.nan)
    panels = [(seen_map(np.zeros((h, w), int)), "today (0.3° only): % of the composite's rain seen", "RdYlGn", 0, 100),
              (seen_map(final), "hybrid: % of the composite's rain seen", "RdYlGn", 0, 100),
              (np.where(cin, np.array(els)[final], np.nan), "elevation used (deg)", "viridis", 0, max(els))]
    fig, axs = plt.subplots(1, 3, figsize=(21, 7.4))
    for ax, (A, ttl, cmap, vmin, vmax) in zip(axs, panels):
        ax.imshow(bg, extent=ext)
        im = ax.imshow(sub(A), extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.6, interpolation="nearest")
        ax.plot(.5, .5, "k^", ms=7)
        for nm, (la, lo) in TOWNS.items():
            px_, py_ = cc.n.to_px(la, lo, N, N)
            ax.plot((px_ / dl.DS - x0) / (x1 - x0), (py_ / dl.DS - y0) / (y1 - y0), "ko", ms=3)
            ax.text((px_ / dl.DS - x0) / (x1 - x0) + .01, (py_ / dl.DS - y0) / (y1 - y0), nm, fontsize=7)
        ax.set_xlim(0, 1); ax.set_ylim(1, 0); ax.set_title(ttl, fontsize=10); ax.set_xticks([]); ax.set_yticks([])
        plt.colorbar(im, ax=ax, fraction=.046)
    fig.text(0.01, 0.01, "Map © OpenStreetMap contributors  ·  ▲ IMS radar (Beit Dagan)", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "hybrid.png"), dpi=90); plt.close()


if __name__ == "__main__":
    main()
