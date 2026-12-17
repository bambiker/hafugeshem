"""Live hybrid scan: where the 0.3° base scan is blocked (the hills of Judea and Samaria...), the rain comes from
a higher elevation of the full volume file (PVOL) of the same 5-minute slot.

Which elevation each place gets: hybrid_elev.npz, learned against the IMS composite by hybrid_scan.py (Dec 2026:
Jerusalem saw 4% of the composite's rain with 0.3°, 82% with the hybrid; within 150 km 69% -> 78%).

A volume file is up on the data site ~6 minutes after the scan, ~4 minutes after the base scan, so the newest
frames get the latest volume moved forward by the motion field. Each volume is read once (only the low sweeps,
by byte ranges, ~0.5 MB of ~8 MB) and its hybrid field is kept in the radar cache.
"""
import os, time
from datetime import timedelta
import numpy as np
from scipy import ndimage
import hybrid_scan as hs
import nowcast2 as m

HERE = os.path.dirname(os.path.abspath(__file__))
BUDGET_S = 75          # reading volume files per build, at most (one takes ~25 s)
MAX_LAG = 15           # minutes: older volume than this, the frame is left as it is
KEEP_H = 4             # hours of hybrid fields kept in the cache


class Hybrid:
    def __init__(self, cache_dir):
        d = np.load(os.path.join(HERE, "hybrid_elev.npz"))
        self.els = [float(e) for e in d["elevations"]]
        ds = int(d["ds"])
        self.choice = np.repeat(np.repeat(d["choice"].astype(np.int64), ds, 0), ds, 1)
        self.blocked = self.choice > 0
        self.n_el = int(self.choice.max()) + 1
        self.dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.grid = None

    def _path(self, slot):
        return os.path.join(self.dir, f"{slot:%Y%m%d%H%M}.npz")

    def field(self, slot, row):
        """Hybrid rain field (mm/h) of one volume file: each place from its own elevation."""
        p = self._path(slot)
        if os.path.exists(p):
            return np.load(p)["f"].astype(np.float32)
        if self.grid is None:
            self.grid = hs.Grid()
        sweeps, _, _ = hs.read_pvol_remote(row[0], row[1], self.grid, self.n_el)
        if list(sweeps)[:self.n_el] != self.els[:self.n_el]:
            raise RuntimeError(f"unexpected elevations {list(sweeps)}")
        f = np.choose(self.choice, [sweeps[e] for e in self.els[:self.n_el]]).astype(np.float32)
        np.savez_compressed(p, f=f.astype(np.float16))
        return f

    def merge(self, frames, listing_html, now_il, log=print):
        """frames: [(slot, mm/h)] from the base scan. Returns the frames with the blocked places filled, and info."""
        t0 = time.time()
        pv = hs.pvol_listing(listing_html)
        for f in os.listdir(self.dir):          # drop old cached fields
            try:
                if f.endswith(".npz") and now_il - __import__("datetime").datetime.strptime(f[:12], "%Y%m%d%H%M") > timedelta(hours=KEEP_H):
                    os.remove(os.path.join(self.dir, f))
            except ValueError:
                pass
        slots = [t for t, _ in frames]
        have = {}
        read = failed = 0
        for t in sorted((t for t in slots if t in pv), reverse=True):      # newest first, within the time budget
            if not os.path.exists(self._path(t)) and time.time() - t0 > BUDGET_S:
                continue
            try:
                cached = os.path.exists(self._path(t))
                have[t] = self.field(t, pv[t])
                read += not cached
            except Exception as e:
                failed += 1
                log(f"hybrid: volume {t:%H:%M} unreadable: {str(e)[-100:]}")
        if not have:
            log("hybrid: no volume file for these frames; base scan only")
            return frames, {"filled": 0}
        U = V = tile_c = None
        out, same, moved = [], 0, 0
        for t, f in frames:
            src = max((s for s in have if s <= t), default=None)
            lag = (t - src).total_seconds() / 60 if src else None
            if src is None or lag > MAX_LAG:
                out.append((t, f)); continue
            H = have[src]
            if lag > 0:
                if U is None:
                    U, V, _, tile_c = m.motion_field(frames[-7:])
                H = advect(H, U, V, tile_c, lag); moved += 1
            else:
                same += 1
            g = f.copy(); g[self.blocked] = H[self.blocked]
            out.append((t, g))
        info = {"filled": same + moved, "moved_forward": moved, "volumes_read": read, "failed": failed,
                "newest_volume": max(have).strftime("%Y-%m-%dT%H:%M:00"), "seconds": round(time.time() - t0, 1),
                "blocked_share": round(float(self.blocked.mean()), 3)}
        log(f"hybrid: {info}")
        return out, info


def advect(F, U, V, tile_c, minutes):
    """Move a field forward by the tile motion field (px per minute), semi-Lagrangian."""
    cy, cx = tile_c
    h, w = F.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    fy = np.clip((yy - cy[0]) / m.STRIDE, 0, len(cy) - 1); fx = np.clip((xx - cx[0]) / m.STRIDE, 0, len(cx) - 1)
    u = ndimage.map_coordinates(U, [fy, fx], order=1); v = ndimage.map_coordinates(V, [fy, fx], order=1)
    return ndimage.map_coordinates(F, [yy - v * minutes, xx - u * minutes], order=1, cval=0.0).astype(np.float32)
