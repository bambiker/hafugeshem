"""Experimental: let small rain cells die out (scale-dependent decay, like S-PROG in pySTEPS).

The rain field (in dB) is split into scales with Gaussian blurs (~1 km .. ~20 km bands plus the largest
scales). For each band we measure how much of it survives 5 minutes of travel (its Lagrangian correlation
from the latest frames); in the forecast each band is multiplied by that factor per 5 minutes, so small
cells fade quickly and large systems persist. The wet area is kept the same as now by choosing the rain
threshold as a quantile (simple probability matching).
"""
import numpy as np

SIGMAS = [2, 4, 8, 16, 32]          # px (~0.6 km each)
ZERO_DB = -15.0
_kernels = {}


def blur(f, s):
    h, w = f.shape
    key = (h, w, s)
    if key not in _kernels:
        ky = np.fft.fftfreq(2 * h)[:, None]; kx = np.fft.fftfreq(2 * w)[None, :]
        _kernels[key] = np.exp(-2 * (np.pi * s) ** 2 * (kx ** 2 + ky ** 2))
    F = np.fft.rfft2(f, s=(2 * h, 2 * w))
    k = _kernels[key][:, : F.shape[1]]
    return np.fft.irfft2(F * k, s=(2 * h, 2 * w))[:h, :w]


def decompose(f_mm):
    x = np.where(f_mm >= 0.1, 10 * np.log10(np.maximum(f_mm, 0.1)), ZERO_DB) - ZERO_DB
    levels = [x] + [blur(x, s) for s in SIGMAS]
    return [levels[k] - levels[k + 1] for k in range(len(SIGMAS))], levels[-1]


class Decay:
    """Per-origin decayed forecasts. `sample_many(U, V, cy, cx, xs, ys)` gives motion in px/min."""

    def __init__(self, sample_many, rain_mm):
        self.sample_many, self.rain_mm, self._dec = sample_many, rain_mm, {}

    def bands(self, t, f):
        if t not in self._dec:
            self._dec[t] = decompose(f)
        return self._dec[t]

    def prepare(self, past, U, V, cy, cx):
        """past: list of (time, field) ending at the origin. Sets rho per band, the mask and wet fraction."""
        t0, f0 = past[-1]
        self.mask = blur((f0 >= self.rain_mm).astype(float), 8) > 0.05
        yy, xx = np.nonzero(self.mask)
        step = max(1, len(yy) // 40000)                     # enough points for a correlation
        yy, xx = yy[::step], xx[::step]
        rhos = []
        for (t1, a), (t2, b) in list(zip(past[:-1], past[1:]))[-2:]:
            xs, ys = xx.astype(float), yy.astype(float)
            for _ in range(int(round((t2 - t1).total_seconds() / 60))):
                vx, vy = self.sample_many(U, V, cy, cx, xs, ys)
                xs, ys = xs - vx, ys - vy
            h, w = a.shape
            xi = np.clip(np.rint(xs).astype(int), 0, w - 1); yi = np.clip(np.rint(ys).astype(int), 0, h - 1)
            ba, _ = self.bands(t1, a); bb, _ = self.bands(t2, b)
            r = []
            for A, B in zip(ba, bb):
                x, y = A[yi, xi], B[yy, xx]
                r.append(np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else 0.0)
            rhos.append(r)
        self.rho = np.clip(np.nan_to_num(np.mean(rhos, 0)), 0.0, 0.999)
        self.bands0, self.resid0 = self.bands(t0, f0)
        self.wet = (f0[self.mask] >= self.rain_mm).mean() if self.mask.any() else 0.0

    def field(self, minutes):
        """Decayed field (dB above zero) and the threshold that keeps today's wet area."""
        dec = self.resid0 + sum(b * r ** (minutes / 5) for b, r in zip(self.bands0, self.rho))
        thr = np.quantile(dec[self.mask], 1 - self.wet) if 0 < self.wet < 1 else np.inf
        return dec, thr
