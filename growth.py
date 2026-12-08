"""Experimental: places where rain tends to form or dissipate, learned from the last hour.

For each pair of frames 5 minutes apart we move the earlier frame along the motion field and compare it with
the later one (in dB). Where the radar keeps showing more rain than was carried in, rain forms or strengthens
there (hills, coastline); where it keeps showing less, rain dies out. Smoothed over ~7 km and averaged over the
hour this gives a growth map G (dB per 5 minutes, fixed in place). The forecast adds G along the backward
trajectory to the advected rain, so a shower that moves over a "growth" area gets stronger, and rain can
even appear from almost nothing where growth is strong.
"""
import numpy as np
from scipy import ndimage

DS = 4                 # work on a 4x coarser grid (~2.4 km)
SIGMA = 3              # smoothing, coarse px (~7 km)
ZERO_DB = -15.0        # dB value for "no rain" (0.03 mm/h)
MAX_G = 3.0            # dB per 5 minutes
SHRINK = 6.0           # wet pairs of evidence before G gets weight (little evidence -> close to 0)


def to_db(mm):
    return np.where(mm >= 0.1, 10 * np.log10(np.maximum(mm, 0.1)), ZERO_DB)


def coarse(f):
    h, w = f.shape
    return f[: h // DS * DS, : w // DS * DS].reshape(h // DS, DS, w // DS, DS).mean((1, 3))


class Growth:
    def __init__(self, sample_many, rain_mm):
        self.sample_many, self.rain_mm = sample_many, rain_mm
        self.thr_db = 10 * np.log10(rain_mm)
        self._c = {}

    def _coarse(self, t, f):
        if t not in self._c:
            self._c[t] = coarse(f)
        return self._c[t]

    def prepare(self, past, U, V, cy, cx):
        """past: (time, field) frames of the last hour ending at the origin."""
        s = d = None
        for (t1, a), (t2, b) in zip(past[:-1], past[1:]):
            A, B = self._coarse(t1, a), self._coarse(t2, b)
            h, w = B.shape
            yy, xx = np.mgrid[0:h, 0:w]
            xs, ys = (xx.ravel() + 0.5) * DS, (yy.ravel() + 0.5) * DS      # full-res px of coarse centres
            for _ in range(int(round((t2 - t1).total_seconds() / 60))):
                vx, vy = self.sample_many(U, V, cy, cx, xs, ys)
                xs, ys = xs - vx, ys - vy
            adv = ndimage.map_coordinates(A, [ys / DS - 0.5, xs / DS - 0.5], order=1, mode="nearest").reshape(h, w)
            wet = (adv >= self.rain_mm) | (B >= self.rain_mm)
            diff = np.where(wet, to_db(B) - to_db(adv), 0.0)
            s = diff if s is None else s + diff
            d = wet.astype(float) if d is None else d + wet
        if s is None:
            self.G = None
            return
        S, D = ndimage.gaussian_filter(s, SIGMA), ndimage.gaussian_filter(d, SIGMA)
        self.G = np.clip(S / (D + SHRINK), -MAX_G, MAX_G)      # little evidence -> close to 0

    def rate(self, xs, ys):
        """Growth in dB per minute at full-res pixels."""
        if self.G is None:
            return np.zeros_like(xs)
        return ndimage.map_coordinates(self.G, [ys / DS - 0.5, xs / DS - 0.5], order=1, mode="nearest") / 5.0

    def wet(self, mm_at_origin, acc_db):
        """Forecast as rain (1e3) / dry (0) / NaN, from the advected rain and the growth gathered on the way."""
        v = to_db(np.nan_to_num(mm_at_origin)) + acc_db
        return np.where(np.isnan(mm_at_origin), np.nan, (v >= self.thr_db) * 1e3)
