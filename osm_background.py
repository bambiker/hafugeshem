"""OpenStreetMap background for plots of the site grid (Web Mercator, the site's bounds). Tiles cached in tiles/."""
import math, os, urllib.request
from PIL import Image
N,S,E,W = 34.531896600358266, 29.446865695093816, 37.86481324755301, 31.766293177417886
Z = 9
def tx(lon): return (lon + 180) / 360 * 2**Z
def ty(lat): r = math.radians(lat); return (1 - math.log(math.tan(r) + 1/math.cos(r)) / math.pi) / 2 * 2**Z
def background(lat0, lat1, lon0, lon1):
    """OSM map for a lat/lon box (Web Mercator, like the site grid)."""
    x0, x1, y0, y1 = tx(lon0), tx(lon1), ty(lat1), ty(lat0)
    big = Image.new("RGB", ((int(x1) - int(x0) + 1) * 256, (int(y1) - int(y0) + 1) * 256))
    for i in range(int(x0), int(x1) + 1):
        for j in range(int(y0), int(y1) + 1):
            os.makedirs("tiles", exist_ok=True); p = f"tiles/{Z}_{i}_{j}.png"
            if not os.path.exists(p):
                req = urllib.request.Request(f"https://tile.openstreetmap.org/{Z}/{i}/{j}.png", headers={"User-Agent": "hafugeshem-study/1.0"})
                open(p, "wb").write(urllib.request.urlopen(req, timeout=30).read())
            big.paste(Image.open(p).convert("RGB"), ((i - int(x0)) * 256, (j - int(y0)) * 256))
    box = ((x0 - int(x0)) * 256, (y0 - int(y0)) * 256, (x1 - int(x0)) * 256, (y1 - int(y0)) * 256)
    return big.crop(tuple(int(round(v)) for v in box))


def lat_of_row(y, rows):
    """Latitude of the centre of row y of a grid with `rows` rows over the site's bounds."""
    yN, yS = ty(N), ty(S)
    t = yN + (y + .5) / rows * (yS - yN)
    return math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * t / 2 ** Z))))


def lon_of_col(x, cols):
    return W + (x + .5) / cols * (E - W)
