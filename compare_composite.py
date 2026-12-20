"""One-off: how does the raw PPI rain (what the site forecasts from and scores against) compare with the IMS
composite (COMPOSITE_RADAR: radars + automatic rain gauges, INCA, every 10 minutes)?

The composite is rain in the last 10 minutes (mm/10min) as a 1122x1122 PNG in azimuthal equidistant
projection around the IMS radar (500 m pixels), drawn in 14 colour classes. Here it is read as mm/h (the
class's lower bound x6) and sampled onto the site's 940x940 grid. The raw side is the mean of the two PPI
scans in the same 10 minutes, cleaned of specks as on the site. Both count as rain from 0.05 mm/10min
(0.3 mm/h), the composite's lowest class.

Prints: how late the composite is, whether the two line up, how much rain each sees, where they disagree
(by distance from the radar and by rain strength), and how the amounts compare where both see rain.
"""
import argparse, math, os, re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import io
import numpy as np
from PIL import Image
import nowcast as n
import declutter
import imsdata

COMP = imsdata.ROOT + "COMPOSITE_RADAR/"
COMP_RE = re.compile(r"radar280comp_(\d{12})\.png")
IL = ZoneInfo("Asia/Jerusalem")
LAT0, LON0, R_EARTH = 32.007, 34.81456004, 6371008.8
HALF, RES = 280500.0, 500.0                    # composite: +-280.5 km around the radar, 500 m pixels (1122)
# colour classes (manual) and their lower bounds in mm/10min (colorbar)
CLS_RGB = np.array([(21, 224, 238), (12, 147, 255), (22, 0, 205), (16, 242, 10), (6, 196, 0), (9, 141, 4),
                    (245, 253, 9), (230, 191, 2), (255, 142, 4), (255, 1, 1), (202, 1, 7), (170, 11, 16),
                    (232, 10, 231), (155, 85, 197)], float)
CLS_MM10 = np.array([0.05, 0.1, 0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 10.0, 12.0, 15.0, 20.0])
RAIN = 0.3                                     # mm/h = 0.05 mm/10min
SIZE = 940


def comp_time(name):
    """File name (UTC end of the 10 minutes) -> Israel local time."""
    t = datetime.strptime(COMP_RE.search(name).group(1), "%Y%m%d%H%M").replace(tzinfo=timezone.utc)
    return t.astimezone(IL).replace(tzinfo=None)


def comp_listing():
    html = imsdata._curl(COMP, timeout=90).decode("utf-8", "replace")
    import html as _h, urllib.parse
    html = urllib.parse.unquote(_h.unescape(html))
    print(f"composite listing: {len(html)} characters; sample: {re.sub(r'\\s+', ' ', html[:300])} ... "
          f"{re.sub(r'\\s+', ' ', html[len(html) // 2:len(html) // 2 + 300])}")
    names = sorted(set(COMP_RE.findall(html)))
    # IIS listings carry the upload time before each link: "12/14/2026  5:13 PM  18869 <A HREF=...>"
    up = {}
    for m in re.finditer(r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}:\d{2})\s*(AM|PM)?\s+\d+\s+<A HREF=\"[^\"]*radar280comp_(\d{12})\.png", html, re.I):
        try:
            fmt = "%m/%d/%Y %I:%M %p" if m.group(3) else "%m/%d/%Y %H:%M"
            up[m.group(4)] = datetime.strptime(f"{m.group(1)} {m.group(2)}" + (f" {m.group(3)}" if m.group(3) else ""), fmt)
        except ValueError:
            pass
    return {comp_time(f"radar280comp_{s}.png"): f"radar280comp_{s}.png" for s in names}, up, html


# The images are smoothed: next to a class boundary a pixel is a blend of the two neighbouring legend colours
# (dark blue 0.5 + bright green 0.8 make a teal that is nearest to dark green 1.5). So a colour is placed on the
# legend's colour path (the segment between two neighbouring classes nearest to it) and its value interpolated
# there, in log, between the classes' lower bounds. Against the IMS gauges (2-4/12, 65 stations): x1.01 of the
# gauges' rain, correlation 0.88; nearest legend colour gave x1.57 (0.68), class middles x1.21.
CLS_MID = np.sqrt(CLS_MM10 * np.append(CLS_MM10[1:], 25.0))


def decode_comp(png, values=None):
    """Composite PNG -> mm/h on its own 1122 grid (mm in 10 minutes x6), colours read along the legend's colour
    path (see CLS_MID); pixels with alpha < 128 (the soft edge) are dry."""
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
    out = np.zeros(a.shape[:2], np.float32)
    on = a[..., 3] >= 128
    if on.any():
        rgb = a[on][:, :3].astype(np.float32)
        P0, P1 = CLS_RGB[:-1].astype(np.float32), CLS_RGB[1:].astype(np.float32)
        D = P1 - P0
        t = np.clip(((rgb[:, None, :] - P0[None]) * D[None]).sum(-1) / (D ** 2).sum(-1)[None], 0, 1)
        d2 = ((P0[None] + t[..., None] * D[None] - rgb[:, None, :]) ** 2).sum(-1)
        k = d2.argmin(1); tk = t[np.arange(len(k)), k]
        lv = np.log(CLS_MM10 if values is None else values)
        out[on] = np.exp(lv[k] * (1 - tk) + lv[k + 1] * tk) * 6.0
    return out


def decode_comp_nearest(png):
    """Composite PNG -> mm/h on its own 1122 grid (class lower bound x6; edges half-transparent count from alpha 128)."""
    a = np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))
    out = np.zeros(a.shape[:2], np.float32)
    on = a[..., 3] >= 128
    if on.any():
        rgb = a[on][:, :3].astype(float)
        k = np.argmin(((rgb[:, None, :] - CLS_RGB[None]) ** 2).sum(-1), axis=1)
        out[on] = CLS_MM10[k] * 6.0
    return out


def aed(lat, lon):
    p0, l0, p, l = np.radians(LAT0), np.radians(LON0), np.radians(lat), np.radians(lon)
    c = np.arccos(np.clip(np.sin(p0) * np.sin(p) + np.cos(p0) * np.cos(p) * np.cos(l - l0), -1, 1))
    k = np.where(c > 1e-12, c / np.sin(np.maximum(c, 1e-12)), 1.0)
    x = R_EARTH * k * np.cos(p) * np.sin(l - l0)
    y = R_EARTH * k * (np.cos(p0) * np.sin(p) - np.sin(p0) * np.cos(p) * np.cos(l - l0))
    return x, y


def site_to_comp_index(shift=(0, 0)):
    """For every site pixel, the composite pixel at the same place (via the site's lat/lon mapping)."""
    jj, ii = np.meshgrid(np.arange(SIZE) + 0.5, np.arange(SIZE) + 0.5)
    lon = n.W + jj / SIZE * (n.E - n.W)
    mN, mS = n.merc_y(n.N), n.merc_y(n.S)
    my = mN - ii / SIZE * (mN - mS)
    lat = np.degrees(2 * np.arctan(np.exp(my)) - np.pi / 2)
    x, y = aed(lat, lon)
    col = np.floor((x + HALF) / RES).astype(int) + shift[1]
    row = np.floor((HALF - y) / RES).astype(int) + shift[0]
    ok = (col >= 0) & (col < 1122) & (row >= 0) & (row < 1122)
    return np.clip(row, 0, 1121), np.clip(col, 0, 1121), ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="compcache")
    ap.add_argument("--ppi", default="ppi")
    args = ap.parse_args()

    comps, up, html = comp_listing()
    print(f"composite: {len(comps)} files, {min(comps)} .. {max(comps)} (Israel time)")
    if up:
        lags = []
        for t, name in comps.items():
            s = COMP_RE.search(name).group(1)
            if s in up:                                  # listing times are the server's local time (Israel)
                lags.append((up[s] - t).total_seconds() / 60)
        if lags:
            lags = np.array(lags)
            print(f"upload delay after the end of the 10 minutes: median {np.median(lags):.0f} min, "
                  f"10-90% {np.percentile(lags, 10):.0f}..{np.percentile(lags, 90):.0f} min ({len(lags)} files)")
    else:
        print("no upload times in the listing; first lines:", re.sub(r"\s+", " ", html[:600]))

    ppis = imsdata.listing()
    times = [t for t in sorted(comps) if t in ppis and (t - timedelta(minutes=5)) in ppis]
    print(f"{len(times)} composite times with both raw scans of the same 10 minutes")

    os.makedirs(args.cache, exist_ok=True)

    def get_comp(t):
        p = os.path.join(args.cache, comps[t])
        if not (os.path.exists(p) and os.path.getsize(p) > 0):
            open(p, "wb").write(imsdata._curl(COMP + comps[t]))
        return open(p, "rb").read()

    with ThreadPoolExecutor(8) as ex:
        list(ex.map(get_comp, times))
        need = sorted({ppis[t] for t in times} | {ppis[t - timedelta(minutes=5)] for t in times})
        list(ex.map(lambda nm: imsdata.fetch(nm, args.ppi), need))
    print("downloaded")

    ri, ci, cok = site_to_comp_index()
    rx, ry = n.to_px(LAT0, LON0, SIZE, SIZE)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    dist = np.hypot((xx + 0.5 - rx), (yy + 0.5 - ry)) * 0.595          # km (site pixels are ~595 m)
    RINGS = [(0, 50), (50, 100), (100, 150), (150, 200), (200, 999)]
    ring_of = np.digitize(dist, [50, 100, 150, 200])
    STR = [(0.3, 1), (1, 4), (4, 12), (12, 1e9)]                       # mm/h
    clean = lambda f: np.where(declutter.speckle_mask(f), f, 0.0)

    tot = defaultdict(float)
    ring = defaultdict(lambda: defaultdict(float))
    by_str_raw = defaultdict(lambda: [0, 0])      # raw strength class -> [pixels, of which composite also rain]
    by_str_comp = defaultdict(lambda: [0, 0])     # composite strength class -> [pixels, of which raw also rain]
    ratio_both = defaultdict(list)                # ring -> composite / raw amount where both rain (per frame sums)
    day = defaultdict(lambda: np.zeros(3))
    shifts = [(dy, dx) for dy in range(-4, 5, 2) for dx in range(-4, 5, 2)]
    shift_hits = defaultdict(lambda: np.zeros(3))
    near = lambda a: np.maximum.reduce([np.roll(np.roll(a, dy, 0), dx, 1) for dy in (-2, 0, 2) for dx in (-2, 0, 2)])
    rainy = 0
    for k, t in enumerate(times):
        c = decode_comp(get_comp(t))
        comp = np.where(cok, c[ri, ci], 0.0)
        r0 = imsdata.decode(imsdata.fetch(ppis[t], args.ppi))
        r1 = imsdata.decode(imsdata.fetch(ppis[t - timedelta(minutes=5)], args.ppi))
        raw_unclean = (r0 + r1) / 2
        raw = (clean(r0) + clean(r1)) / 2
        R, C, RU = raw >= RAIN, (comp >= RAIN) & cok, (raw_unclean >= RAIN)
        if not (R.any() or C.any()):
            continue
        rainy += 1
        both = R & C
        tot["raw"] += R.sum(); tot["comp"] += C.sum(); tot["both"] += both.sum(); tot["raw_unclean"] += RU.sum()
        tot["unclean_both"] += (RU & C).sum()
        tot["raw_only_near"] += (R & ~C & near(C)).sum()       # raw rain within ~1 km of composite rain
        tot["comp_only_near"] += (C & ~R & near(R)).sum()
        tot["amt_raw"] += raw[both].sum(); tot["amt_comp"] += comp[both].sum()
        tot["sum_raw"] += raw[R].sum() / 6; tot["sum_comp"] += comp[C].sum() / 6   # mm in 10 minutes, summed
        day[t.strftime("%m-%d")] += [R.sum(), C.sum(), both.sum()]
        for q in range(len(RINGS)):
            m_ = ring_of == q
            ring[q]["raw"] += (R & m_).sum(); ring[q]["comp"] += (C & m_).sum(); ring[q]["both"] += (both & m_).sum()
            ring[q]["amt_raw"] += raw[both & m_].sum(); ring[q]["amt_comp"] += comp[both & m_].sum()
        for s, (lo, hi) in enumerate(STR):
            mr = (raw >= lo) & (raw < hi); mc = (comp >= lo) & (comp < hi) & cok
            by_str_raw[s][0] += mr.sum(); by_str_raw[s][1] += (mr & C).sum()
            by_str_comp[s][0] += mc.sum(); by_str_comp[s][1] += (mc & R).sum()
        if k % 6 == 0:                                         # alignment check on a sample of frames
            for sh in shifts:
                Cs = np.roll(np.roll(C, sh[0], 0), sh[1], 1)
                shift_hits[sh] += [(R & Cs).sum(), (R & ~Cs).sum(), (~R & Cs).sum()]
    print(f"{rainy} times with rain in either\n")

    csi = lambda h, a, b: 100 * h / max(1, a + b - h)
    print("=== alignment: agreement when the composite is moved by (rows, cols) site pixels (~0.6 km) ===")
    ranked = sorted(shift_hits.items(), key=lambda kv: -kv[1][0] / max(1, kv[1].sum()))
    for sh, (h, mo, fo) in ranked[:5] + [kv for kv in ranked[5:] if kv[0] == (0, 0)]:
        print(f"  shift {sh}: {100 * h / max(1, h + mo + fo):.1f}%")

    print("\n=== overall (site grid, rain >= 0.3 mm/h, both over the same 10 minutes) ===")
    print(f"  rain pixels: raw {tot['raw']:.0f}, composite {tot['comp']:.0f}  (raw/composite {tot['raw'] / max(1, tot['comp']):.2f})")
    print(f"  both: {tot['both']:.0f}  -> agreement {csi(tot['both'], tot['raw'], tot['comp']):.1f}%")
    print(f"  of the raw rain, also in the composite: {100 * tot['both'] / max(1, tot['raw']):.1f}%"
          f"   (+ within ~1 km: {100 * (tot['both'] + tot['raw_only_near']) / max(1, tot['raw']):.1f}%)")
    print(f"  of the composite rain, also in the raw: {100 * tot['both'] / max(1, tot['comp']):.1f}%"
          f"   (+ within ~1 km: {100 * (tot['both'] + tot['comp_only_near']) / max(1, tot['comp']):.1f}%)")
    print(f"  raw before speck cleaning: {tot['raw_unclean']:.0f} px, of it in the composite "
          f"{100 * tot['unclean_both'] / max(1, tot['raw_unclean']):.1f}%  (cleaning removed "
          f"{tot['raw_unclean'] - tot['raw']:.0f} px, of which in the composite {tot['unclean_both'] - tot['both']:.0f})")
    print(f"  amounts where both see rain: composite/raw = {tot['amt_comp'] / max(1e-9, tot['amt_raw']):.2f}")
    print(f"  total rain (sum over pixels and times): composite/raw = {tot['sum_comp'] / max(1e-9, tot['sum_raw']):.2f}")

    print("\n=== by distance from the radar ===")
    print("  km        raw px   comp px  agreement  raw also in comp  comp also in raw  amount comp/raw")
    for q, (a, b) in enumerate(RINGS):
        g = ring[q]
        print(f"  {a:>3}-{b:<4} {g['raw']:>9.0f} {g['comp']:>9.0f}   {csi(g['both'], g['raw'], g['comp']):6.1f}%"
              f"          {100 * g['both'] / max(1, g['raw']):6.1f}%           {100 * g['both'] / max(1, g['comp']):6.1f}%"
              f"          {g['amt_comp'] / max(1e-9, g['amt_raw']):5.2f}")

    print("\n=== by rain strength ===")
    print("  mm/h        raw px  of it in comp   |  comp px  of it in raw")
    for s, (lo, hi) in enumerate(STR):
        a, b = by_str_raw[s], by_str_comp[s]
        print(f"  {lo:>4}-{'' if hi > 1e8 else hi:<5} {a[0]:>9} {100 * a[1] / max(1, a[0]):8.1f}%     | {b[0]:>8} {100 * b[1] / max(1, b[0]):8.1f}%")

    print("\n=== by day (raw px, composite px, agreement) ===")
    for d, (a, b, h) in sorted(day.items()):
        print(f"  {d}: {a:>9.0f} {b:>9.0f}  {csi(h, a, b):5.1f}%")


if __name__ == "__main__":
    main()
