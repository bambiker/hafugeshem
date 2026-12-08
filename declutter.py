"""Remove radar echoes that are not rain.

1. Fixed clutter (hills, buildings, sea returns that repeat at the same place): a per-pixel count of how
   often each pixel is "wet" in frames where there is almost no rain anywhere. A pixel that keeps showing
   echoes on dry hours is clutter and is masked out. The counts live in the stats branch (clutter.npz).
2. Thin radial streaks and lone specks (interference, anomalous propagation): a 3x3 morphological opening
   removes features narrower than ~2 km, and connected areas smaller than MIN_PIX are dropped.
"""
import os
import numpy as np
from scipy import ndimage

WET = 0.1                 # mm/h, the lowest IMS level
MIN_PIX = 12              # ~4.5 km^2
DRY_FRAME = 0.0025        # a frame is "dry" when under 0.25% of the image (~1% of the coverage) is wet after filtering
CLUTTER_FREQ = 0.3        # wet in >=30% of dry frames -> clutter
MIN_DRY_FRAMES = 100      # ~8 hours of dry frames before the fixed mask is trusted
MEMORY = 600              # dry frames (~50 hours): older frames fade out, so clutter that is gone is forgotten
_st = np.ones((3, 3), bool)


def speckle_mask(f):
    """True where the echo survives the streak/speck filter."""
    wet = f >= WET
    keep = ndimage.binary_opening(wet, _st)
    lab, k = ndimage.label(keep, _st)
    if k:
        size = ndimage.sum(keep, lab, index=np.arange(1, k + 1))
        keep &= np.concatenate([[False], size >= MIN_PIX])[lab]
    # give back the edges the opening shaved off real cells (only next to what survived)
    return wet & ndimage.binary_dilation(keep, _st)


class Clutter:
    def __init__(self, stats_dir, shape):
        self.path = os.path.join(stats_dir, "clutter.npz") if stats_dir else None
        self.count = np.zeros(shape, np.float32); self.n = 0.0; self.last = ""
        if self.path and os.path.exists(self.path):
            z = np.load(self.path)
            if z["count"].shape == shape:
                self.count, self.n, self.last = z["count"].astype(np.float32), float(z["n"]), str(z["last"])

    def mask(self):
        if self.n < MIN_DRY_FRAMES:
            return np.zeros(self.count.shape, bool)
        return ndimage.binary_dilation(self.count >= CLUTTER_FREQ * self.n, _st)

    def learn(self, t_str, f_raw):
        """Count frames newer than the last one counted; only dry frames (little rain after speck filter)."""
        if t_str <= self.last:
            return False
        self.last = t_str
        if (speckle_mask(f_raw) & ~self.mask()).mean() > DRY_FRAME:
            return True
        # exponentially fading counts: n saturates at MEMORY, so the mask follows the radar as it is now
        keep = 1 - 1 / MEMORY
        self.count = self.count * keep + (f_raw >= WET); self.n = self.n * keep + 1
        self.learned = getattr(self, "learned", 0) + 1
        return True

    def save(self):
        if self.path:
            np.savez_compressed(self.path, count=self.count.astype(np.float16), n=self.n, last=self.last)

    def clean(self, f):
        return np.where(speckle_mask(f) & ~self.mask(), f, 0.0).astype(f.dtype)
