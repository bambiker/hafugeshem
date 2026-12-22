"""Rain nowcast with a per-region motion field (tiled phase correlation + semi-Lagrangian advection)."""
import json, math, sys
from datetime import datetime, timedelta
import numpy as np
from PIL import Image, ImageDraw
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import nowcast as n

TILE, STRIDE = 128, 64       # px (~78 km tile, ~39 km step)
MIN_RAIN_FRAC = 0.04         # a tile needs some echoes to give a motion
FALLBACK_FRACS = (MIN_RAIN_FRAC, 0.015, 0.005)   # less and less, when almost nothing is measured
FALLBACK_MIN_TILES = 3
MAX_PX_PER_MIN = 3.0         # ~110 km/h: anything faster is a bad match
RAIN_MM = 0.1                # "it rains" (raw radar mm/h). The raw scan shows about a fifth of the real rain, so 0.2 missed
                             # everything under ~1 mm/h; 0.1 catches 70% of the gauges' rain instead of 57% (Dec 2026)
SOLID_MM = 0.2               # a clear echo: for measuring motion and telling rainy hours from faint noise

PLACES = {"תל אביב": (32.0853, 34.7818), "חיפה": (32.794, 34.990), "ירושלים": (31.778, 35.235),
          "באר שבע": (31.252, 34.791), "טבריה": (32.79, 35.53), "אשדוד": (31.80, 34.65),
          "ים מול ת\"א (40 ק\"מ)": (32.13, 34.36)}


def shift_est_moving(a, b):
    """Phase correlation that ignores the zero-shift peak (radar coverage edge, clutter) when a
    reasonable moving match exists. Returns (dx, dy) in px."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A, B = np.fft.fft2(np.log1p(a) * win), np.fft.fft2(np.log1p(b) * win)
    R = B * np.conj(A)
    r = np.fft.fftshift(np.fft.ifft2(R / (np.abs(R) + 1e-9)).real)
    c = np.array(r.shape) // 2
    zero_peak = r[c[0] - 1:c[0] + 2, c[1] - 1:c[1] + 2].max()
    rm = r.copy(); rm[c[0] - 1:c[0] + 2, c[1] - 1:c[1] + 2] = -np.inf
    iy, ix = np.unravel_index(rm.argmax(), r.shape)
    if rm[iy, ix] < 0.35 * zero_peak:          # really looks stationary
        return 0.0, 0.0
    def sub(cv, l, rr):
        den = l - 2 * cv + rr
        return 0 if den == 0 or not np.isfinite(den) else 0.5 * (l - rr) / den
    h, w = r.shape
    dy = iy + sub(r[iy, ix], r[max(iy - 1, 0), ix], r[min(iy + 1, h - 1), ix]) - c[0]
    dx = ix + sub(r[iy, ix], r[iy, max(ix - 1, 0)], r[iy, min(ix + 1, w - 1)]) - c[1]
    return dx, dy


def load(nframes=None):
    d = json.loads(n.get(n.BASE + "/he/radar_satellite"))["data"]
    fr = sorted([f for f in d["types"]["IMSRadar"] if f["file_name"].endswith("_0.png")],
                key=lambda f: f["forecast_time"])
    if nframes: fr = fr[-nframes:]
    return [(datetime.strptime(f["forecast_time"], "%Y-%m-%d %H:%M:%S"), n.decode(n.get(n.BASE + f["file_name"])))
            for f in fr]


_PAIR = {}     # (t1, t2, y0, x0, min_frac) -> shift estimate; the same frame pair gives the same answer for every origin


def motion_field(fields, passes=1):
    """Returns (vx, vy) arrays in px/min on the full image grid. passes = 3x3 smoothing passes.
    With only scattered light showers no tile has MIN_RAIN_FRAC of rain, so the field would be all zero and the
    forecast would stand still: then ask for less rain per tile, step by step, until a few tiles are measured."""
    for frac in FALLBACK_FRACS:
        out = _motion_field(fields, passes, frac)
        if out[2].sum() >= FALLBACK_MIN_TILES:
            return out
    return out


def _motion_field(fields, passes, min_frac):
    h, w = fields[-1][1].shape
    cy = list(range(0, h - TILE + 1, STRIDE)); cx = list(range(0, w - TILE + 1, STRIDE))
    U = np.full((len(cy), len(cx)), np.nan); V = U.copy(); Q = np.zeros_like(U)
    for i, y0 in enumerate(cy):
        for j, x0 in enumerate(cx):
            ests = []
            for (t1, a), (t2, b) in zip(fields[:-1], fields[1:]):
                key = (t1, t2, y0, x0, min_frac)
                if key not in _PAIR:
                    A, B = a[y0:y0 + TILE, x0:x0 + TILE], b[y0:y0 + TILE, x0:x0 + TILE]
                    if (A >= SOLID_MM).mean() < min_frac or (B >= SOLID_MM).mean() < min_frac:
                        _PAIR[key] = None
                    else:
                        dx, dy = shift_est_moving(A, B)
                        mins = (t2 - t1).total_seconds() / 60
                        _PAIR[key] = (dx / mins, dy / mins, 1) if math.hypot(dx, dy) / mins <= MAX_PX_PER_MIN else None
                if _PAIR[key] is not None:
                    ests.append(_PAIR[key])
            if len(ests) >= 2:
                e = np.array(ests)
                U[i, j], V[i, j] = np.median(e[:, 0]), np.median(e[:, 1]); Q[i, j] = len(ests)
    # robustness: drop tiles far from their neighbours' median, then fill gaps (inverse-distance)
    ok = ~np.isnan(U)
    gu, gv = np.nanmedian(U), np.nanmedian(V)
    for i, j in zip(*np.where(ok)):
        sl = (slice(max(0, i - 1), i + 2), slice(max(0, j - 1), j + 2))
        mu, mv = np.nanmedian(U[sl]), np.nanmedian(V[sl])
        if math.hypot(U[i, j] - mu, V[i, j] - mv) > 0.6:  # >~22 km/h off from neighbours
            U[i, j], V[i, j] = mu, mv
    ok = ~np.isnan(U)
    yy, xx = np.mgrid[0:len(cy), 0:len(cx)]
    if ok.sum() == 0:
        U[:], V[:] = 0, 0
    else:
        for i, j in zip(*np.where(~ok)):
            dist2 = (yy[ok] - i) ** 2 + (xx[ok] - j) ** 2
            wgt = 1 / dist2 ** 1.5
            U[i, j] = (U[ok] * wgt).sum() / wgt.sum(); V[i, j] = (V[ok] * wgt).sum() / wgt.sum()
    # light smoothing (3x3 mean)
    pad = lambda A: np.pad(A, 1, mode="edge")
    sm = lambda A: sum(pad(A)[a:a + A.shape[0], b:b + A.shape[1]] for a in range(3) for b in range(3)) / 9
    for _ in range(passes):
        U, V = sm(U), sm(V)
    tile_c = (np.array(cy) + TILE / 2, np.array(cx) + TILE / 2)
    return U, V, ok, tile_c


def sample(U, V, tile_c, x, y):
    """Bilinear interpolation of the tile field at pixel (x, y)."""
    cy, cx = tile_c
    fy = np.clip((y - cy[0]) / STRIDE, 0, len(cy) - 1.0001); fx = np.clip((x - cx[0]) / STRIDE, 0, len(cx) - 1.0001)
    i, j = int(fy), int(fx); ay, ax = fy - i, fx - j
    def bl(A):
        return (A[i, j] * (1 - ay) * (1 - ax) + A[i + 1, j] * ay * (1 - ax) +
                A[i, j + 1] * (1 - ay) * ax + A[i + 1, j + 1] * ay * ax)
    return bl(U), bl(V)


def origin(U, V, tile_c, x, y, minutes):
    """Where the air now at (x, y) will have come from `minutes` ago... i.e. backward trajectory."""
    for _ in range(minutes):
        vx, vy = sample(U, V, tile_c, x, y)
        x, y = x - vx, y - vy
    return x, y


def rain_at(f, x, y, r=2):
    h, w = f.shape; xi, yi = int(round(x)), int(round(y))
    if not (r <= xi < w - r and r <= yi < h - r): return float("nan")
    return float(f[yi - r:yi + r + 1, xi - r:xi + r + 1].mean())


def kmh_dir(vx, vy, lat):
    kx = (n.E - n.W) / 940 * 111.32 * math.cos(math.radians(lat)); ky = (n.N - n.S) / 940 * 110.57
    spd = math.hypot(vx * kx, vy * ky) * 60
    frm = (math.degrees(math.atan2(-vx * kx, vy * ky)) + 360) % 360
    return spd, frm


def compass(deg):
    return ["צפון", "צפון-מזרח", "מזרח", "דרום-מזרח", "דרום", "דרום-מערב", "מערב", "צפון-מערב"][int((deg + 22.5) // 45) % 8]


def draw(f, U, V, ok, tile_c, path):
    rgb = np.zeros(f.shape + (3,), np.uint8) + 235
    lvl = np.clip(np.log1p(f) / np.log1p(20), 0, 1)
    rain = f >= RAIN_MM
    rgb[rain] = (np.stack([40 + 200 * lvl, 120 + 60 * (1 - lvl), 220 * (1 - lvl)], -1)[rain]).astype(np.uint8)
    im = Image.fromarray(rgb); d = ImageDraw.Draw(im)
    cy, cx = tile_c
    for i, y in enumerate(cy):
        for j, x in enumerate(cx):
            ex, ey = x + U[i, j] * 30, y + V[i, j] * 30   # arrow = 30 min of travel
            col = (0, 0, 0) if ok[i, j] else (150, 150, 150)
            d.line([(x, y), (ex, ey)], fill=col, width=3); d.ellipse([ex - 4, ey - 4, ex + 4, ey + 4], fill=col)
    for name, (la, lo) in PLACES.items():
        x, y = n.to_px(la, lo, 940, 940); d.rectangle([x - 4, y - 4, x + 4, y + 4], outline=(255, 0, 0), width=2)
    im.save(path)


def forecast(fields, U, V, tile_c, lat, lon, horizon=90):
    now_t, now_f = fields[-1]
    px, py = n.to_px(lat, lon, 940, 940)
    return [(m, now_t + timedelta(minutes=m), rain_at(now_f, *origin(U, V, tile_c, px, py, m)))
            for m in range(0, horizon + 1, 5)]


def verdict(out):
    wet = lambda r: r >= RAIN_MM
    if wet(out[0][2]):
        stop = next((o for o in out if not wet(o[2])), None)
        if not stop: return "יורד גשם, אין הפסקה בשעה וחצי הקרובות"
        back = next((o for o in out if o[0] > stop[0] and wet(o[2])), None)
        s = f"יורד גשם, צפוי להיפסק בעוד ~{stop[0]} דק' ({stop[1]:%H:%M})"
        return s + (f", חוזר בעוד ~{back[0]} דק' ({back[1]:%H:%M})" if back else ", ויבש עד סוף הטווח")
    nxt = next((o for o in out if wet(o[2])), None)
    return "יבש עכשיו" + (f", גשם בעוד ~{nxt[0]} דק' ({nxt[1]:%H:%M})" if nxt else ", בלי גשם בשעה וחצי הקרובות")


def backtest(fields):
    """CSI (hits / (hits + misses + false alarms)) for rain, regional field vs one vector vs persistence,
    over points inside the radar coverage."""
    cover = np.max([f for _, f in fields], 0) >= RAIN_MM
    pts = [(x, y) for x in range(150, 800, 15) for y in range(150, 800, 15) if cover[y, x]]
    res = {}
    for lead in (15, 30, 60):
        k = lead // 5
        c = {m_: [0, 0, 0] for m_ in ("אזורי", "אחיד", "כמו עכשיו")}
        for i in range(0, len(fields) - k - 6, 2):
            past = fields[i:i + 7]
            U, V, ok, tc = motion_field(past)
            gu, gv = np.median(U[ok]) if ok.any() else 0, np.median(V[ok]) if ok.any() else 0
            f0, f1 = past[-1][1], fields[i + 6 + k][1]
            for x, y in pts:
                obs = rain_at(f1, x, y)
                if obs != obs: continue
                obs = obs >= RAIN_MM
                fc = {"אזורי": rain_at(f0, *origin(U, V, tc, x, y, lead)),
                      "אחיד": rain_at(f0, x - gu * lead, y - gv * lead), "כמו עכשיו": rain_at(f0, x, y)}
                for m_, v in fc.items():
                    v = v == v and v >= RAIN_MM
                    if v and obs: c[m_][0] += 1
                    elif obs: c[m_][1] += 1
                    elif v: c[m_][2] += 1
        res[lead] = {m_: h / max(1, h + mi + fa) for m_, (h, mi, fa) in c.items()}
    return res


if __name__ == "__main__":
    out_png = sys.argv[1] if len(sys.argv) > 1 else "motion.png"
    allf = load()
    fields = allf[-7:]
    U, V, ok, tc = motion_field(fields)
    print(f"תמונות: {fields[0][0]:%H:%M}–{fields[-1][0]:%H:%M}, אריחים עם הד: {ok.sum()}/{ok.size}")
    print("\nתנועה מקומית:")
    for name, (la, lo) in PLACES.items():
        x, y = n.to_px(la, lo, 940, 940)
        s, d = kmh_dir(*sample(U, V, tc, x, y), la)
        print(f"  {name:22s} {s:4.0f} קמ\"ש, מגיע מ{compass(d)} ({d:.0f}°)")
    for name in ("תל אביב", "ירושלים", "חיפה"):
        out = forecast(fields, U, V, tc, *PLACES[name])
        print(f"\n{name}: " + "  ".join(f"{t:%H:%M} {r:.1f}" for _, t, r in out))
        print("  → " + verdict(out))
    draw(fields[-1][1], U, V, ok, tc, out_png)
    print(f"\nמפה: {out_png}")
    print("\nבדיקה לאחור, CSI לגשם (1 = מושלם):")
    for lead, r in backtest(allf).items():
        print(f"  {lead:2d} דק': " + ", ".join(f"{k} {v:.2f}" for k, v in r.items()))
