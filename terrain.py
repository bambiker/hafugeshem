"""Build model/terrain.npz: ground height and sea on the learned model's coarse radar grid.

Source: the public Terrarium elevation tiles (Mapzen / AWS open data, SRTM-based, with sea depth).
Height is in metres, sea is 0 m (the sea surface); the Dead Sea and Jordan valley keep their negative height.
Sea: below-zero ground that touches the edge of the map (the Mediterranean and the Gulf of Aqaba), so the
Dead Sea and Lake Kinneret count as land. Run once: python terrain.py (needs internet).
"""
import io, math, os, urllib.request
import numpy as np
from PIL import Image
from scipy import ndimage
import nowcast as n
import dl

Z = 8
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "terrain.npz")
SIZE = 940                       # the radar frame (pixels)


def tile_xy(lat, lon):
    k = 2 ** Z
    x = (lon + 180) / 360 * k
    r = np.radians(lat)
    y = (1 - np.log(np.tan(r) + 1 / np.cos(r)) / math.pi) / 2 * k
    return x, y


def main():
    x0, y0 = tile_xy(n.N, n.W); x1, y1 = tile_xy(n.S, n.E)
    tx = range(int(x0), int(x1) + 1); ty = range(int(y0), int(y1) + 1)
    mos = np.zeros((len(ty) * 256, len(tx) * 256), np.float32)
    for j, y in enumerate(ty):
        for i, x in enumerate(tx):
            req = urllib.request.Request(URL.format(z=Z, x=x, y=y), headers={"User-Agent": "hafugeshem-terrain"})
            rgb = np.asarray(Image.open(io.BytesIO(urllib.request.urlopen(req, timeout=60).read())).convert("RGB"), np.float32)
            mos[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256] = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768
    # every radar pixel -> lat/lon (the same mapping the site uses) -> mosaic pixel
    px = (np.arange(SIZE) + 0.5) / SIZE
    lon = n.W + px * (n.E - n.W)
    my = n.merc_y(n.N) - px * (n.merc_y(n.N) - n.merc_y(n.S))
    lat = np.degrees(2 * np.arctan(np.exp(my)) - math.pi / 2)
    LON, LAT = np.meshgrid(lon, lat)
    tx_, ty_ = tile_xy(LAT, LON)
    elev = ndimage.map_coordinates(mos, [(ty_ - ty.start) * 256 - 0.5, (tx_ - tx.start) * 256 - 0.5], order=1, mode="nearest")
    lab, _ = ndimage.label(elev < 0)
    edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    sea = np.isin(lab, edge[edge > 0])
    height = np.where(sea, 0.0, elev)
    h, s = dl.coarse(height).astype(np.float32), dl.coarse(sea.astype(np.float32)).astype(np.float32)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez_compressed(OUT, height=h, sea=s)
    print(f"saved {OUT}: grid {h.shape}, height {h.min():.0f}..{h.max():.0f} m, sea {100 * s.mean():.0f}% of the map")


if __name__ == "__main__":
    main()
