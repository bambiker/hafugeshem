"""Which motion gives the best forecast? A month check, scored like verify.py (moved radar and area method).

Variants:
  cur        the live field: 128 px tiles (~78 km) every 64 px, from the last 30 minutes of radar
  t64/t32/t20  the same with smaller tiles: ~38 km, ~19 km, ~12 km (step = half a tile)
  nwp        ECMWF wind at 700 hPa (~3 km, where the rain clouds are steered), hourly, changing with time
  nwp850     the same at 850 hPa (~1.5 km)
  mix50      half radar (cur), half ECMWF 700
  ramp       radar at the start, ECMWF more and more with the lead (all ECMWF at 60 minutes)
  t32ramp    the same with the 19 km radar field

  python eval_motion.py --archive-in archivedir --stats statsdir [--every 2]
"""
import argparse, json, math, time, urllib.parse, urllib.request
from datetime import datetime, timedelta
import numpy as np
import backfill, declutter, verify
import nowcast as n
import nowcast2 as m

LEADS = verify.LEADS
H = W = 940


# ---------- radar motion with any tile size (same rules as nowcast2.motion_field, batched FFTs) ----------
def tile_motion(fields, tile, stride):
    cy = list(range(0, H - tile + 1, stride)); cx = list(range(0, W - tile + 1, stride))
    win = np.outer(np.hanning(tile), np.hanning(tile))
    yy, xx = np.meshgrid(cy, cx, indexing="ij"); Y0, X0 = yy.ravel(), xx.ravel()
    idx_y = Y0[:, None, None] + np.arange(tile)[None, :, None]
    idx_x = X0[:, None, None] + np.arange(tile)[None, None, :]
    for frac in m.FALLBACK_FRACS:
        ests = [[] for _ in Y0]
        for (t1, a), (t2, b) in zip(fields[:-1], fields[1:]):
            A, B = a[idx_y, idx_x], b[idx_y, idx_x]
            okk = ((A >= m.RAIN_MM).mean((1, 2)) >= frac) & ((B >= m.RAIN_MM).mean((1, 2)) >= frac)
            if not okk.any():
                continue
            k = np.where(okk)[0]
            FA = np.fft.fft2(np.log1p(A[k]) * win); FB = np.fft.fft2(np.log1p(B[k]) * win)
            R = FB * np.conj(FA)
            r = np.fft.fftshift(np.fft.ifft2(R / (np.abs(R) + 1e-9)).real, axes=(1, 2))
            c = tile // 2
            zero = r[:, c - 1:c + 2, c - 1:c + 2].reshape(len(k), -1).max(1)
            rm = r.copy(); rm[:, c - 1:c + 2, c - 1:c + 2] = -np.inf
            flat = rm.reshape(len(k), -1).argmax(1); iy, ix = flat // tile, flat % tile
            mins = (t2 - t1).total_seconds() / 60
            for q, kk in enumerate(k):
                if rm[q, iy[q], ix[q]] < 0.35 * zero[q]:
                    dx = dy = 0.0
                else:
                    def sub(cv, l, rr):
                        den = l - 2 * cv + rr
                        return 0 if den == 0 or not np.isfinite(den) else 0.5 * (l - rr) / den
                    i_, j_ = iy[q], ix[q]; rq = r[q]
                    dy = i_ + sub(rq[i_, j_], rq[max(i_ - 1, 0), j_], rq[min(i_ + 1, tile - 1), j_]) - c
                    dx = j_ + sub(rq[i_, j_], rq[i_, max(j_ - 1, 0)], rq[i_, min(j_ + 1, tile - 1)]) - c
                if math.hypot(dx, dy) / mins <= m.MAX_PX_PER_MIN:
                    ests[kk].append((dx / mins, dy / mins))
        U = np.full(len(Y0), np.nan); V = U.copy()
        for kk, e in enumerate(ests):
            if len(e) >= 2:
                e = np.array(e); U[kk], V[kk] = np.median(e[:, 0]), np.median(e[:, 1])
        U, V = U.reshape(yy.shape), V.reshape(yy.shape)
        if (~np.isnan(U)).sum() >= m.FALLBACK_MIN_TILES:
            break
    ok = ~np.isnan(U)
    for i, j in zip(*np.where(ok)):
        sl = (slice(max(0, i - 1), i + 2), slice(max(0, j - 1), j + 2))
        mu, mv = np.nanmedian(U[sl]), np.nanmedian(V[sl])
        if math.hypot(U[i, j] - mu, V[i, j] - mv) > 0.6:
            U[i, j], V[i, j] = mu, mv
    ok = ~np.isnan(U)
    if ok.sum() == 0:
        U[:], V[:] = 0, 0
    elif (~ok).any():
        gi, gj = np.mgrid[0:U.shape[0], 0:U.shape[1]]
        oi, oj = gi[ok], gj[ok]; ou, ov = U[ok], V[ok]
        for i, j in zip(*np.where(~ok)):
            wgt = 1 / ((oi - i) ** 2 + (oj - j) ** 2) ** 1.5
            U[i, j] = (ou * wgt).sum() / wgt.sum(); V[i, j] = (ov * wgt).sum() / wgt.sum()
    pad = lambda A: np.pad(A, 1, mode="edge")
    sm = lambda A: sum(pad(A)[a:a + A.shape[0], b:b + A.shape[1]] for a in range(3) for b in range(3)) / 9
    U, V = sm(U), sm(V)
    return Field(U, V, np.array(cy) + tile / 2, np.array(cx) + tile / 2, stride)


class Field:
    def __init__(self, U, V, cy, cx, stride):
        self.U, self.V, self.cy, self.cx, self.s = U, V, cy, cx, stride

    def at(self, xs, ys):
        fy = np.clip((ys - self.cy[0]) / self.s, 0, len(self.cy) - 1.0001)
        fx = np.clip((xs - self.cx[0]) / self.s, 0, len(self.cx) - 1.0001)
        i, j = fy.astype(int), fx.astype(int); ay, ax = fy - i, fx - j
        bl = lambda A: (A[i, j] * (1 - ay) * (1 - ax) + A[i + 1, j] * ay * (1 - ax) +
                        A[i, j + 1] * (1 - ay) * ax + A[i + 1, j + 1] * ay * ax)
        return bl(self.U), bl(self.V)


# ---------- ECMWF wind ----------
NLAT = [29.0 + 0.25 * i for i in range(23)]     # 29 .. 34.5
NLON = [33.5 + 0.25 * j for j in range(15)]     # 33.5 .. 37
STEP = 40                                       # px between wind-grid nodes on the site grid


def nwp_wind(start, end, level):
    pts = [(la, lo) for la in NLAT for lo in NLON]
    out = []
    for k in range(0, len(pts), 100):
        chunk = pts[k:k + 100]
        q = {"latitude": ",".join(f"{a:.2f}" for a, _ in chunk), "longitude": ",".join(f"{b:.2f}" for _, b in chunk),
             "hourly": f"wind_speed_{level}hPa,wind_direction_{level}hPa", "models": "ecmwf_ifs025",
             "timezone": "Asia/Jerusalem", "wind_speed_unit": "kmh", "start_date": start, "end_date": end}
        url = "https://historical-forecast-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q)
        for attempt in range(5):
            try:
                d = json.loads(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "hafugeshem-nowcast"}), timeout=180).read())
                break
            except Exception as e:
                print("  wind retry", attempt, e); time.sleep(20 * (attempt + 1))
        d = d if isinstance(d, list) else [d]
        out += d
    times = [datetime.strptime(t, "%Y-%m-%dT%H:%M") for t in out[0]["hourly"]["time"]]
    sp = np.array([[np.nan if v is None else v for v in o["hourly"][f"wind_speed_{level}hPa"]] for o in out])
    dr = np.array([[np.nan if v is None else v for v in o["hourly"][f"wind_direction_{level}hPa"]] for o in out])
    # direction is where the wind comes FROM; motion goes the other way. u east, v north, km/h
    u = -sp * np.sin(np.radians(dr)); v = -sp * np.cos(np.radians(dr))
    # to px/min on the site grid, node by node
    cy = np.arange(0, H + 1, STEP, dtype=float); cx = np.arange(0, W + 1, STEP, dtype=float)
    # lat/lon of each node (invert to_px numerically by linear search on the regular lat/lon grid)
    la_g = np.linspace(28.5, 35.0, 400); lo_g = np.linspace(32.5, 37.5, 400)
    py = np.array([n.to_px(la, 35.0, W, H)[1] for la in la_g]); px = np.array([n.to_px(32.0, lo, W, H)[0] for lo in lo_g])
    node_lat = np.interp(cy, py[::-1], la_g[::-1]) if py[0] > py[-1] else np.interp(cy, py, la_g)
    node_lon = np.interp(cx, px, lo_g)
    # px per km at each node
    fields = {}
    U = u.reshape(len(NLAT), len(NLON), -1); V = v.reshape(len(NLAT), len(NLON), -1)
    from scipy.interpolate import RegularGridInterpolator
    LA, LO = np.meshgrid(node_lat, node_lon, indexing="ij")
    pts_ = np.stack([LA.ravel(), LO.ravel()], 1)
    d = 0.05
    pxk_x = np.array([(n.to_px(la, lo + d, W, H)[0] - n.to_px(la, lo, W, H)[0]) / (d * 111.32 * math.cos(math.radians(la)))
                      for la, lo in pts_]).reshape(LA.shape)
    pxk_y = np.array([(n.to_px(la + d, lo, W, H)[1] - n.to_px(la, lo, W, H)[1]) / (d * 110.57) for la, lo in pts_]).reshape(LA.shape)
    for h, t in enumerate(times):
        if np.isnan(U[:, :, h]).all():
            continue
        iu = RegularGridInterpolator((NLAT, NLON), np.nan_to_num(U[:, :, h]), bounds_error=False, fill_value=None)
        iv = RegularGridInterpolator((NLAT, NLON), np.nan_to_num(V[:, :, h]), bounds_error=False, fill_value=None)
        uu = iu(pts_).reshape(LA.shape) / 60; vv = iv(pts_).reshape(LA.shape) / 60     # km/min
        fields[t] = Field(uu * pxk_x, vv * pxk_y, cy, cx, STEP)                       # px/min (y down: pxk_y < 0)
    return fields


def nwp_at(fields, t):
    """Linear in time between the hourly fields."""
    t0 = t.replace(minute=0, second=0); t1 = t0 + timedelta(hours=1)
    a, b = fields.get(t0), fields.get(t1)
    if a is None or b is None:
        return a or b
    w = (t - t0).total_seconds() / 3600
    return Field(a.U * (1 - w) + b.U * w, a.V * (1 - w) + b.V * w, a.cy, a.cx, a.s)


# ---------- scoring ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive-in", required=True); ap.add_argument("--stats", required=True)
    ap.add_argument("--every", type=int, default=2, help="score every n-th origin group")
    ap.add_argument("--max-origins", type=int, default=0)
    ap.add_argument("--part", default="0/1", help="i/n: score every n-th origin starting at i (parallel jobs)")
    ap.add_argument("--out", help="save the summed counts here (json)")
    ap.add_argument("--combine", nargs="*", help="only print the tables from these saved files")
    ap.add_argument("--wind", help="pickle of the ECMWF wind: loaded if it exists, else fetched and saved there")
    ap.add_argument("--wind-only", action="store_true", help="just fetch the wind into --wind")
    args = ap.parse_args()
    if args.combine:
        return report(*merge(args.combine))
    src = backfill.sources(argparse.Namespace(files=None, archive_in=args.archive_in))
    times = sorted(src)
    print(f"{len(times)} frames, {times[0]} .. {times[-1]}", flush=True)
    clutter = declutter.Clutter(args.stats, (W, H))
    F = backfill.Frames(src, clutter)
    have = set(times)
    # origins: 30 minutes of history and the next hour all present, rain around, one every 10 minutes
    origins = [t for t in times if t.minute % 10 == 0 and all(t + k * backfill.FIVE in have for k in range(-6, 13))]
    origins = origins[::args.every]
    pi, pn = map(int, args.part.split("/"))
    origins = origins[pi::pn]
    if args.max_origins:
        origins = origins[:args.max_origins]
    print(len(origins), "origins", flush=True)
    t_a = time.time()
    import os, pickle
    if args.wind and os.path.exists(args.wind):
        wind = pickle.load(open(args.wind, "rb"))
    else:
        wind = {}
        for lv in (700, 850):
            wind[lv] = nwp_wind(f"{times[0]:%Y-%m-%d}", f"{times[-1]:%Y-%m-%d}", lv)
        if args.wind:
            pickle.dump(wind, open(args.wind, "wb"))
    for lv in (700, 850):
        print(f"ECMWF {lv} hPa: {len(wind[lv])} hours ({time.time() - t_a:.0f}s)", flush=True)
    if args.wind_only:
        return
    tot = {(v, meth): np.zeros((len(LEADS), 3)) for v in V for meth in ("adv", "nb")}
    speed = {v: [] for v in ("cur", "t32", "t20", "nwp")}
    gy, gx = np.mgrid[100:840:6, 100:840:6]
    t1 = time.time(); used = 0
    for k, t0 in enumerate(origins):
        past = [(t0 + j * backfill.FIVE, F.get(t0 + j * backfill.FIVE)[1]) for j in range(-6, 1)]
        f0 = past[-1][1]
        if (f0 >= m.RAIN_MM).mean() < backfill.WET_FRAC:
            continue
        futs = {L: F.get(t0 + timedelta(minutes=L))[1] for L in LEADS}
        cover = np.max([f for _, f in past] + list(futs.values()), 0) >= m.RAIN_MM
        sel = cover[gy, gx]
        if sel.sum() < 20:
            continue
        xs0, ys0 = gx[sel].astype(float), gy[sel].astype(float)
        m._PAIR.clear()
        Uc, Vc, _, (cy, cx) = m.motion_field(past)
        rad = {"cur": Field(Uc, Vc, np.array(cy), np.array(cx), m.STRIDE),
               "t64": tile_motion(past, 64, 32), "t32": tile_motion(past, 32, 16), "t20": tile_motion(past, 20, 10)}
        if nwp_at(wind[700], t0) is None or nwp_at(wind[850], t0) is None:
            continue
        used += 1
        wet0 = (f0 >= m.RAIN_MM).astype(float)
        pos = {v: (xs0.copy(), ys0.copy()) for v in V if v != "per"}
        for v in ("cur", "t32", "t20"):
            a, b = rad[v].at(xs0, ys0); speed[v].append(float(np.hypot(a, b).mean()))
        a, b = nwp_at(wind[700], t0).at(xs0, ys0); speed["nwp"].append(float(np.hypot(a, b).mean()))
        for minute in range(1, LEADS[-1] + 1):
            tn = t0 + timedelta(minutes=minute)
            n7, n8 = nwp_at(wind[700], tn), nwp_at(wind[850], tn)
            for v in pos:
                x, y = pos[v]
                if v in rad:
                    vx, vy = rad[v].at(x, y)
                elif v == "nwp":
                    vx, vy = n7.at(x, y)
                elif v == "nwp850":
                    vx, vy = n8.at(x, y)
                else:
                    base = rad["t32" if v == "t32ramp" else "cur"].at(x, y); w7 = n7.at(x, y)
                    wgt = 0.5 if v == "mix50" else minute / 60
                    vx, vy = base[0] * (1 - wgt) + w7[0] * wgt, base[1] * (1 - wgt) + w7[1] * wgt
                pos[v] = (x - vx, y - vy)
            if minute not in LEADS:
                continue
            li = LEADS.index(minute)
            obs = verify.box_mean(futs[minute], xs0, ys0)

            def add(key, fc):
                ok = ~np.isnan(obs) & ~np.isnan(fc)
                o, f_ = obs[ok] >= m.RAIN_MM, fc[ok] >= m.RAIN_MM
                tot[key][li] += [(o & f_).sum(), (o & ~f_).sum(), (~o & f_).sum()]
            per = verify.box_mean(f0, xs0, ys0)
            add(("per", "adv"), per); add(("per", "nb"), per)
            for v, (x, y) in pos.items():
                add((v, "adv"), verify.box_mean(f0, x, y))
                p = verify.box_mean(wet0, x, y, verify.NB_R[minute])
                add((v, "nb"), np.where(np.isnan(p), np.nan, (p >= verify.NB_T(minute)) * 1e3))
        if k % 25 == 0:
            import resource
            print(f"  {k}/{len(origins)} origins ({time.time() - t1:.0f}s, {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024} MB)", flush=True)
        if args.out and k % 100 == 0:
            save(args.out, tot, speed, used, origins)
    if args.out:
        save(args.out, tot, speed, used, origins)
    report(tot, speed, used, f"{origins[0]:%d/%m} .. {origins[-1]:%d/%m}")


V = ["per", "cur", "t64", "t32", "t20", "nwp", "nwp850", "mix50", "ramp", "t32ramp"]


def save(path, tot, speed, used, origins):
    json.dump({"tot": {f"{v}|{mth}": c.tolist() for (v, mth), c in tot.items()}, "speed": speed, "used": used,
               "span": f"{origins[0]:%d/%m} .. {origins[-1]:%d/%m}"}, open(path, "w"))


def merge(paths):
    tot, speed, used, spans = {}, {}, 0, []
    for p in paths:
        d = json.load(open(p))
        for k, c in d["tot"].items():
            v, mth = k.split("|"); tot[(v, mth)] = tot.get((v, mth), 0) + np.array(c)
        for v, s in d["speed"].items():
            speed.setdefault(v, []).extend(s)
        used += d["used"]; spans.append(d["span"])
    return tot, speed, used, ", ".join(spans)


def report(tot, speed, used, span):

    csi = lambda c: 100 * c[0] / max(c.sum(), 1)
    print(f"\n{used} forecasts scored, {span}")
    show = [5, 10, 15, 20, 30, 45, 60]
    for meth, title in (("adv", "moved radar"), ("nb", "area method (the site from 15 minutes)")):
        print(f"\n=== success (CSI %) by lead, {title} ===")
        print("  motion     " + "".join(f"{L:>7}" for L in show) + "   mean")
        for v in V:
            row = [csi(tot[(v, meth)][LEADS.index(L)]) for L in show]
            allm = np.mean([csi(tot[(v, meth)][i]) for i in range(len(LEADS))])
            print(f"  {v:<10} " + "".join(f"{x:7.1f}" for x in row) + f"  {allm:5.1f}")
    print("\n=== the site's forecast: moved radar up to 10 min, area method from 15 (CSI %) ===")
    for v in V:
        row = [csi(tot[(v, "adv" if L <= 10 else "nb")][LEADS.index(L)]) for L in LEADS]
        print(f"  {v:<10} mean {np.mean(row):5.1f}   15-30 min {np.mean(row[2:6]):5.1f}   35-60 min {np.mean(row[6:]):5.1f}")
    print("\n  mean motion speed at the points (px/min, 1 px/min ~ 36 km/h):",
          {v: round(float(np.mean(s)), 2) for v, s in speed.items() if s})


if __name__ == "__main__":
    main()
