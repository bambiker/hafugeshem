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

fields = m.load(7)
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

h, w = fields[-1][1].shape
meta = {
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
print(f"built {out}: {len(frames)} frames, last {frames[-1]['time']}, motion tiles measured {int(ok.sum())}/{ok.size}")
