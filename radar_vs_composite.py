"""Where does the raw radar miss rain (or see rain that is not there)? Place by place over the month, against the
IMS composite (radars + rain gauges). Maps on an OpenStreetMap background, and numbers for some towns.

  1  how often the raw radar saw rain                      (as the first map before)
  2  vs places at the same range on nearby bearings        (as the second map before: narrow rays)
  3  of the composite's rain, the share the raw radar saw  (whole blocked sectors too: e.g. behind the hills)
  4  raw rain amount / composite rain amount

  python radar_vs_composite.py --ppi ppi --cache compcache --stats statsdir --out rvc
"""
import argparse, math, os, time
from argparse import Namespace
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import numpy as np
import backfill, declutter, dl, imsdata
import compare_composite as cc
import osm_background as osm

SHIFT = (-4, 0)
COMP_RAIN, RAW_RAIN = 0.3, 0.2
TOWNS = {"Jerusalem": (31.778, 35.215), "Tel Aviv": (32.08, 34.78), "Haifa": (32.79, 34.99), "Beer Sheva": (31.25, 34.79),
         "Ashdod": (31.80, 34.65), "Modiin": (31.90, 35.01), "Netanya": (32.33, 34.86), "Ariel": (32.10, 35.17),
         "Bet Shemesh": (31.75, 34.99), "Hebron": (31.53, 35.10), "Afula": (32.61, 35.29), "Gaza coast": (31.50, 34.45)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ppi", default="ppi"); ap.add_argument("--cache", default="compcache")
    ap.add_argument("--stats", default="statsdir"); ap.add_argument("--out", default="rvc")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True); os.makedirs(args.cache, exist_ok=True)
    comps, _, _ = cc.comp_listing()
    ppis = imsdata.listing()

    def get_comp(t):
        p = os.path.join(args.cache, comps[t])
        if not (os.path.exists(p) and os.path.getsize(p) > 0):
            open(p, "wb").write(imsdata._curl(cc.COMP + comps[t]))
        return open(p, "rb").read()

    t1 = time.time()
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda t: (get_comp(t) if True else None), sorted(comps)))
        list(ex.map(lambda nm: imsdata.fetch(nm, args.ppi), sorted(ppis.values())))
    print(f"downloaded ({time.time() - t1:.0f}s)", flush=True)
    src = backfill.sources(Namespace(files=args.ppi, archive_in=None))
    F = backfill.Frames(src, declutter.Clutter(args.stats, (940, 940)))
    ri, ci, cok = cc.site_to_comp_index()
    valid = cok & np.roll(np.roll(cok, SHIFT[0], 0), SHIFT[1], 1)
    cvalid = dl.coarse(valid.astype(np.float32)) > 0.99

    # 1: how often the raw radar saw rain (frames with some rain)
    acc = None; cnt = 0
    for k, t in enumerate(sorted(src)):
        c = dl.coarse(F.get(t)[1])
        if (c >= RAW_RAIN).mean() < 0.002:
            continue
        acc = (c >= RAW_RAIN).astype(np.float64) if acc is None else acc + (c >= RAW_RAIN); cnt += 1
        if k % 2000 == 0:
            print(f"  raw {k}/{len(src)}", flush=True)
    fr = acc / max(cnt, 1)
    # 3, 4: against the composite
    h, w = fr.shape
    both = np.zeros((h, w)); comp_w = np.zeros((h, w)); raw_w = np.zeros((h, w)); rs = np.zeros((h, w)); cs = np.zeros((h, w)); npairs = 0
    for k, c in enumerate(sorted(comps)):
        a, b = c - timedelta(minutes=10), c - timedelta(minutes=5)
        if a not in src or b not in src:
            continue
        try:
            cm = cc.decode_comp(get_comp(c))
        except Exception:
            continue
        comp = np.roll(np.roll(np.where(cok, cm[ri, ci], 0.0).astype(np.float32), SHIFT[0], 0), SHIFT[1], 1)
        raw = (F.get(a)[1] + F.get(b)[1]) / 2
        C, R = dl.coarse(comp), dl.coarse(raw)
        if (C >= COMP_RAIN).mean() < 0.002:
            continue
        cw, rw = C >= COMP_RAIN, R >= RAW_RAIN
        both += cw & rw; comp_w += cw; raw_w += rw; rs += np.where(cw, R, 0); cs += np.where(cw, C, 0); npairs += 1
        if k % 500 == 0:
            print(f"  composite {k}/{len(comps)}", flush=True)
    print(f"{cnt} raw frames with rain, {npairs} composites with rain", flush=True)
    seen = np.where(comp_w >= 15, both / np.maximum(comp_w, 1), np.nan)
    amt = np.where(comp_w >= 15, (rs + 0.05) / (cs + 0.05), np.nan)

    yy, xx = np.mgrid[0:h, 0:w]
    rpx, rpy = cc.n.to_px(32.007, 34.81456, 940, 940)
    dx, dy = (xx + .5) * dl.DS - rpx, (yy + .5) * dl.DS - rpy
    rng = np.hypot(dx, dy) * 0.595; az = (np.degrees(np.arctan2(dx, -dy)) + 360) % 360
    ref = np.full_like(fr, np.nan); rb = (rng // 5).astype(int)
    for r_ in np.unique(rb[rng <= 160]):
        ring = rb == r_; a_r, f_r = az[ring], fr[ring]
        for i, j in zip(*np.where(ring)):
            d = np.abs((a_r - az[i, j] + 180) % 360 - 180); ref[i, j] = np.median(f_r[d <= 20])
    nbr = (fr + 0.002) / (ref + 0.002)
    np.savez_compressed(os.path.join(args.out, "radar_vs_composite.npz"), raw_freq=fr.astype(np.float32), nbr=nbr.astype(np.float32),
                        seen=seen.astype(np.float32), amount=amt.astype(np.float32), comp_n=comp_w.astype(np.float32))

    lines = []
    P = lambda s: (print(s, flush=True), lines.append(s))
    P(f"{cnt} raw frames with rain, {npairs} composites (10 min) with rain, {sorted(comps)[0]:%d/%m} .. {sorted(comps)[-1]:%d/%m}")
    P("town: raw radar saw rain % of the time | composite rain times | of the composite's rain, raw saw | raw/composite amount | vs neighbours")
    def at(lat, lon, A, r=2):
        x, y = cc.n.to_px(lat, lon, 940, 940); i, j = int(y / dl.DS), int(x / dl.DS)
        return np.nanmean(A[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1])
    for nm, (la, lo) in TOWNS.items():
        P(f"  {nm:<12} {100 * at(la, lo, fr):5.1f}%  | {at(la, lo, comp_w):6.0f} | {100 * at(la, lo, seen):5.0f}% | x{at(la, lo, amt):5.2f} | x{at(la, lo, nbr):4.2f}")
    m150 = (rng <= 150) & cvalid & ~np.isnan(seen)
    P(f"within 150 km: raw saw {100 * np.nanmedian(seen[m150]):.0f}% of the composite's rain (median place); "
      f"places where it saw less than half: {100 * (seen[m150] < 0.5).mean():.0f}%")
    open(os.path.join(args.out, "report.txt"), "w").write("\n".join(lines) + "\n")

    # maps
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cx_, cy_ = rpx / dl.DS, rpy / dl.DS; Rr = 165 / (0.595 * dl.DS)
    x0, x1, y0, y1 = int(cx_ - Rr), int(cx_ + Rr), int(cy_ - Rr), int(cy_ + Rr)
    bg = osm.background(osm.lat_of_row(y1, h), osm.lat_of_row(y0, h), osm.lon_of_col(x0, w), osm.lon_of_col(x1, w))
    sub = lambda A: A[y0:y1, x0:x1]; ext = [0, 1, 1, 0]
    near = rng <= 160
    panels = [(np.where(near, fr * 100, np.nan), "1. how often the raw radar saw rain (% of rainy times)", "Blues", 0, np.nanpercentile(fr[near] * 100, 99)),
              (np.log2(np.where(near, nbr, np.nan)), "2. vs same range, nearby bearings (log2): red more, blue less", "RdBu_r", -1.5, 1.5),
              (np.where(near & cvalid, seen * 100, np.nan), "3. of the composite's rain, % the raw radar saw", "RdYlGn", 0, 100),
              (np.log2(np.where(near & cvalid, amt, np.nan)), "4. raw amount / composite amount (log2): blue = too little", "RdBu_r", -3, 3)]
    fig, axs = plt.subplots(2, 2, figsize=(14, 14))
    for ax, (A, ttl, cmap, vmin, vmax) in zip(np.ravel(axs), panels):
        ax.imshow(bg, extent=ext)
        im = ax.imshow(sub(A), extent=ext, cmap=cmap, vmin=vmin, vmax=vmax, alpha=0.6, interpolation="nearest")
        ax.add_patch(plt.Circle(((cx_ - x0) / (x1 - x0), (cy_ - y0) / (y1 - y0)), 150 / (0.595 * dl.DS) / (x1 - x0), fill=False, ls="--", lw=.8))
        ax.plot((cx_ - x0) / (x1 - x0), (cy_ - y0) / (y1 - y0), "k^", ms=7)
        for nm, (la, lo) in TOWNS.items():
            px_, py_ = cc.n.to_px(la, lo, 940, 940)
            ax.plot((px_ / dl.DS - x0) / (x1 - x0), (py_ / dl.DS - y0) / (y1 - y0), "ko", ms=3)
            ax.text((px_ / dl.DS - x0) / (x1 - x0) + .01, (py_ / dl.DS - y0) / (y1 - y0), nm, fontsize=7)
        ax.set_xlim(0, 1); ax.set_ylim(1, 0)
        ax.set_title(ttl, fontsize=10); ax.set_xticks([]); ax.set_yticks([]); plt.colorbar(im, ax=ax, fraction=.046)
    fig.text(0.01, 0.005, "Map © OpenStreetMap contributors  ·  ▲ IMS radar (Beit Dagan)  ·  dashed = 150 km", fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(args.out, "radar_vs_composite.png"), dpi=100); plt.close()


if __name__ == "__main__":
    main()
