"""Quick rain nowcast for one point from IMS radar frames (extrapolation by phase correlation)."""
import io, json, math, sys, urllib.request
from datetime import datetime, timedelta
import numpy as np
from PIL import Image

LAT, LON = 32.0853, 34.7818  # default: Tel Aviv
BASE = "https://ims.gov.il"
# Leaflet bounds from ims.gov.il radar-satellite.events.js: [[latN, lonE], [latS, lonW]]
N, E, S, W = 34.5318966003582659, 37.864813247553009, 29.4468656950938161, 31.7662931774178858
CBAR = [(200, "#ff00fe"), (100, "#d00078"), (50, "#e10a12"), (40, "#fb3f00"), (30, "#ff7d01"),
        (24, "#ffa800"), (18, "#ffcf00"), (13, "#fefd19"), (9, "#7cff21"), (6, "#12f218"),
        (4, "#01d31c"), (2, "#00b02c"), (1.2, "#008c4d"), (0.7, "#00a09b"), (0.2, "#00c3c9"), (0.1, "#0165ef")]
CB_RGB = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for _, c in CBAR], float)
CB_MM = np.array([m for m, _ in CBAR])
RAIN_MM = 0.2  # what counts as "raining" (mm/h)


def get(url, tries=4):
    """GET with retries: ims.gov.il sometimes doesn't answer for a while."""
    import time
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "hafugeshem-nowcast"})
            return urllib.request.urlopen(req, timeout=20).read()
        except Exception as e:
            if attempt == tries - 1:
                raise
            print(f"retry {attempt + 1} for {url.rsplit('/', 1)[-1]}: {e}", flush=True)
            time.sleep(5 * (attempt + 1))


def merc_y(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def to_px(lat, lon, w, h):
    x = (lon - W) / (E - W) * w
    y = (merc_y(N) - merc_y(lat)) / (merc_y(N) - merc_y(S)) * h
    return x, y


def decode(png):
    im = Image.open(io.BytesIO(png))
    pal = np.array(im.getpalette()[:768] + [0] * (768 - len(im.getpalette()[:768]))).reshape(-1, 3)
    idx = np.array(im)
    trans = im.info.get("transparency")
    # rain rate per palette entry by nearest colorbar colour
    d = ((pal[:, None, :] - CB_RGB[None]) ** 2).sum(-1)
    lut = CB_MM[d.argmin(1)].astype(float)
    if isinstance(trans, int):
        lut[trans] = 0
    elif isinstance(trans, (bytes, bytearray)):
        for i, a in enumerate(trans):
            if a == 0:
                lut[i] = 0
    return lut[idx]


def quantize(mm):
    """Rain rate -> the lower edge of its colour-scale step, exactly what decode() gives for an IMS image, so
    frames from the raw data and from the images behave the same everywhere (thresholds, training, archive)."""
    edges = np.sort(CB_MM)
    i = np.searchsorted(edges, mm, side="right") - 1
    return np.where(i >= 0, edges[np.clip(i, 0, None)], 0.0)


def shift_est(a, b):
    """Translation (dx, dy) in px that moves a onto b (phase correlation, subpixel by parabola)."""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    A, B = np.fft.fft2(np.log1p(a) * win), np.fft.fft2(np.log1p(b) * win)
    R = B * np.conj(A)
    r = np.fft.ifft2(R / (np.abs(R) + 1e-9)).real
    iy, ix = np.unravel_index(r.argmax(), r.shape)

    def sub(c, l, rr):
        den = l - 2 * c + rr
        return 0 if den == 0 else 0.5 * (l - rr) / den
    h, w = r.shape
    dy = iy + sub(r[iy, ix], r[(iy - 1) % h, ix], r[(iy + 1) % h, ix])
    dx = ix + sub(r[iy, ix], r[iy, (ix - 1) % w], r[iy, (ix + 1) % w])
    if dy > h / 2: dy -= h
    if dx > w / 2: dx -= w
    return dx, dy, r.max()


def main():
    global LAT, LON
    if len(sys.argv) > 2:
        LAT, LON = float(sys.argv[1]), float(sys.argv[2])
    data = json.loads(get(BASE + "/he/radar_satellite"))["data"]
    frames = [f for f in data["types"]["IMSRadar"] if f["file_name"].endswith("_0.png")]
    frames.sort(key=lambda f: f["forecast_time"])
    frames = frames[-7:]  # last 30 minutes
    fields = [(datetime.strptime(f["forecast_time"], "%Y-%m-%d %H:%M:%S"), decode(get(BASE + f["file_name"])))
              for f in frames]
    h, w = fields[-1][1].shape
    px, py = to_px(LAT, LON, w, h)
    km_per_px_x = (E - W) / w * 111.32 * math.cos(math.radians(LAT))
    km_per_px_y = (N - S) / h * 110.57  # approx (mercator stretch is small here)
    print(f"Frames: {fields[0][0]:%H:%M} .. {fields[-1][0]:%H:%M} (Israel time), {w}x{h}px, "
          f"point at px ({px:.0f},{py:.0f}), ~{km_per_px_x:.2f} km/px")

    # motion over a 256x256 px (~170 km) box around the point
    S2 = 128
    y0, x0 = int(max(0, min(h - 2 * S2, py - S2))), int(max(0, min(w - 2 * S2, px - S2)))
    box = lambda f: f[y0:y0 + 2 * S2, x0:x0 + 2 * S2]
    vs = []
    for (t1, f1), (t2, f2) in zip(fields[:-1], fields[1:]):  # 5-min pairs
        dx, dy, q = shift_est(box(f1), box(f2))
        mins = (t2 - t1).total_seconds() / 60
        vs.append((dx / mins, dy / mins, q))
    vx = float(np.median([v[0] for v in vs])); vy = float(np.median([v[1] for v in vs]))
    spd = math.hypot(vx * km_per_px_x, vy * km_per_px_y) * 60
    # direction the rain comes FROM (meteorological), north up
    frm = (math.degrees(math.atan2(-vx * km_per_px_x, vy * km_per_px_y)) + 360) % 360
    print(f"Motion: {spd:.0f} km/h, coming from {frm:.0f}° (pairs: " +
          ", ".join(f"{math.hypot(a*km_per_px_x,b*km_per_px_y)*60:.0f}km/h" for a, b, _ in vs) + ")")

    now_t, now_f = fields[-1]
    radius = 2  # px (~1.3 km) around the point

    def rain_at(f, x, y):
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < w and 0 <= yi < h): return float("nan")
        return float(f[max(0, yi - radius):yi + radius + 1, max(0, xi - radius):xi + radius + 1].mean())

    print("\nObserved at the point:")
    for t, f in fields:
        print(f"  {t:%H:%M}  {rain_at(f, px, py):5.2f} mm/h")
    print("\nForecast (advecting the latest frame):")
    out = []
    for m in range(0, 95, 5):
        r = rain_at(now_f, px - vx * m, py - vy * m)
        out.append((m, r))
        bar = "#" * min(40, int(r * 10)) if r == r else "?"
        print(f"  +{m:2d} min {now_t + timedelta(minutes=m):%H:%M}  {r:5.2f} mm/h  {bar}")

    raining = lambda r: r >= RAIN_MM
    if raining(out[0][1]):
        stop = next((m for m, r in out if not raining(r)), None)
        if stop is None:
            print("\nVerdict: raining now, no break in the next ~90 min.")
        else:
            back = next((m for m, r in out if m > stop and raining(r)), None)
            print(f"\nVerdict: raining now, expected to stop in ~{stop} min "
                  f"({now_t + timedelta(minutes=stop):%H:%M})" +
                  (f", next rain in ~{back} min ({now_t + timedelta(minutes=back):%H:%M})." if back else
                   ", dry for the rest of the next ~90 min."))
    else:
        nxt = next((m for m, r in out if raining(r)), None)
        print("\nVerdict: dry now" + (f", rain expected in ~{nxt} min ({now_t + timedelta(minutes=nxt):%H:%M})."
                                      if nxt is not None else ", no rain expected in the next ~90 min."))


if __name__ == "__main__": main()
