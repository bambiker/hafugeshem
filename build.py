"""Build the static site data: latest radar frames as level PNGs + the per-region motion field.

Usage: python3 build.py OUT_DIR   (copies web/ into OUT_DIR and writes OUT_DIR/data/)
"""
import json, os, shutil, sys
from datetime import datetime, timezone, timedelta
import numpy as np
from PIL import Image
import nowcast as n
import nowcast2 as m

out = sys.argv[1] if len(sys.argv) > 1 else "_site"
here = os.path.dirname(os.path.abspath(__file__))
shutil.rmtree(out, ignore_errors=True)
shutil.copytree(os.path.join(here, "web"), out)
os.makedirs(os.path.join(out, "data"))

allf = m.load()          # ~2 hours of frames, for the verification
fields = allf[-7:]       # the last 30 minutes, for the motion field
U, V, ok, (cy, cx) = m.motion_field(fields)

# rain rate -> level index (0 = none, 1.. = colorbar step, light to heavy); stored in the red channel
mm_levels = sorted(n.CB_MM)                       # 0.1 .. 200


def levels(f):
    lv = np.zeros(f.shape, np.uint8)
    for i, v in enumerate(mm_levels, start=1):
        lv[f >= v - 1e-6] = i
    return lv


frames = []
for t, f in fields:
    name = f"rain_{t:%Y%m%d%H%M}.png"
    Image.fromarray(levels(f), "L").save(os.path.join(out, "data", name), optimize=True)
    # IMS times are Israel local time
    frames.append({"time": t.strftime("%Y-%m-%dT%H:%M:00"), "file": "data/" + name})



def sample_many(U, V, cy, cx, xs, ys):
    """Vectorised bilinear interpolation of the tile field at many pixels."""
    fy = np.clip((ys - cy[0]) / m.STRIDE, 0, len(cy) - 1.0001); fx = np.clip((xs - cx[0]) / m.STRIDE, 0, len(cx) - 1.0001)
    i, j = fy.astype(int), fx.astype(int); ay, ax = fy - i, fx - j
    bl = lambda A: (A[i, j] * (1 - ay) * (1 - ax) + A[i + 1, j] * ay * (1 - ax) +
                    A[i, j + 1] * (1 - ay) * ax + A[i + 1, j + 1] * ay * ax)
    return bl(U), bl(V)


def box_mean(f, xs, ys, r=2):
    """Mean rain in a (2r+1)^2 box around each point; NaN outside the image."""
    h, w = f.shape
    xi, yi = np.rint(xs).astype(int), np.rint(ys).astype(int)
    inside = (xi >= r) & (yi >= r) & (xi < w - r) & (yi < h - r)
    out = np.full(xs.shape, np.nan)
    c = np.pad(f, 1).cumsum(0).cumsum(1)    # integral image
    x0, x1, y0, y1 = xi[inside] - r, xi[inside] + r + 1, yi[inside] - r, yi[inside] + r + 1
    out[inside] = (c[y1, x1] - c[y0, x1] - c[y1, x0] + c[y0, x0]) / (2 * r + 1) ** 2
    return out


def verify(allf, max_lead=60, step=5):
    """How often the forecast was right, by lead time, over the frames we have.
    Score = CSI: of the places where it rained or we said it would rain, the share where we were right.
    Compared with persistence ("what was, will be")."""
    cover = np.max([f for _, f in allf], 0) >= m.RAIN_MM          # where the radar saw any rain lately
    gy, gx = np.mgrid[100:840:6, 100:840:6]
    sel = cover[gy, gx]
    xs0, ys0 = gx[sel].astype(float), gy[sel].astype(float)
    leads = list(range(step, max_lead + 1, step))
    tot = {L: {"adv": [0, 0, 0], "per": [0, 0, 0]} for L in leads}
    for i in range(6, len(allf) - 1):
        past = allf[i - 6:i + 1]
        Ui, Vi, _, (cyi, cxi) = m.motion_field(past)
        f0 = past[-1][1]
        xs, ys = xs0.copy(), ys0.copy()
        for minute in range(1, max_lead + 1):
            vx, vy = sample_many(Ui, Vi, cyi, cxi, xs, ys)
            xs, ys = xs - vx, ys - vy
            if minute % step or i + minute // step >= len(allf):
                continue
            obs = box_mean(allf[i + minute // step][1], xs0, ys0)
            for key, fc in (("adv", box_mean(f0, xs, ys)), ("per", box_mean(f0, xs0, ys0))):
                ok_ = ~np.isnan(obs) & ~np.isnan(fc)
                o, f_ = obs[ok_] >= m.RAIN_MM, fc[ok_] >= m.RAIN_MM
                t = tot[minute][key]
                t[0] += int((o & f_).sum()); t[1] += int((o & ~f_).sum()); t[2] += int((~o & f_).sum())
    res = {"leads": leads, "advection": [], "persistence": [], "cases": []}
    for L in leads:
        for key, name in (("adv", "advection"), ("per", "persistence")):
            h_, mi, fa = tot[L][key]
            res[name].append(round(100 * h_ / (h_ + mi + fa), 1) if h_ + mi + fa else None)
        res["cases"].append(sum(tot[L]["adv"]))
    res["from"] = allf[0][0].strftime("%Y-%m-%dT%H:%M:00"); res["to"] = allf[-1][0].strftime("%Y-%m-%dT%H:%M:00")
    return res


verification = verify(allf)
h, w = fields[-1][1].shape
meta = {
    "verification": verification,
    "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "frames": frames,
    "bounds": {"N": n.N, "S": n.S, "E": n.E, "W": n.W},
    "size": [w, h],
    "levels_mm": mm_levels,
    "colors": {str(mm): c for mm, c in n.CBAR},
    "rain_mm": m.RAIN_MM,
    "motion": {
        "tile": m.TILE, "stride": m.STRIDE,
        "cy": [float(v) for v in cy], "cx": [float(v) for v in cx],
        "u": np.round(U, 4).tolist(), "v": np.round(V, 4).tolist(),   # px per minute
        "measured": ok.astype(int).tolist(),
    },
}
with open(os.path.join(out, "data", "nowcast.json"), "w") as fh:
    json.dump(meta, fh, separators=(",", ":"))
print("verification:", verification)
print(f"built {out}: {len(frames)} frames, last {frames[-1]['time']}, motion tiles measured {int(ok.sum())}/{ok.size}")
