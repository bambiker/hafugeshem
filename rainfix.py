"""Correct the raw radar's rain amounts with the IMS composite (radars + rain gauges).

The raw 0.3° scan shows several times less rain than the composite, and by different amounts in different
places and at different strengths. The composite is ~11 minutes late, but that ratio changes slowly, so the
correction is learned from the composites already published (the last hour) and applied to the newest frames.

What it learns, from pixels where both saw rain:
  - a factor per raw strength (weak rain at a cloud's edge is off by more than its core), and
  - a smooth map (~15 km) of what is still left, per area of the country.
Both are pulled towards the overall factor where there was little rain to learn from, and clipped.
Only rain amounts change: a pixel the raw radar shows dry stays dry, so the forecast's rain/no-rain decisions
and the accuracy stats do not move.
"""
from datetime import timedelta
import numpy as np
from scipy.ndimage import gaussian_filter

BINS = np.array([0.1, 0.3, 0.6, 1, 2, 4, 8, 16, 32])   # raw mm/h edges of the strength classes
COMP_RAIN = 0.3            # mm/h: the composite's lowest class (0.05 mm / 10 min)
MIN_SUM = 50.0             # raw mm/h summed over pixels: less than this and nothing is corrected
SHRINK_BIN = 20.0          # pull each class towards the overall factor (in raw mm/h summed)
SHRINK_MAP = 0.12          # the same for the map (smoothed raw mm/h per pixel, per pair)
LO, HI = 1.0, 10.0         # the factor's range
MAP_LO, MAP_HI = 1 / 3, 3.0
SMOOTH_KM, PX_KM, DOWN = 15.0, 0.595, 4
SHIFT = (-4, 0)            # composite -> site grid (~2.4 km, measured)
HISTORY = 6                # composites: one hour


def window(c):
    """The raw scans a composite named c (end of its 10 minutes) matches best: c-10 and c-5."""
    return c - timedelta(minutes=10), c - timedelta(minutes=5)


def _bin(r):
    return np.clip(np.searchsorted(BINS, r, side="right") - 1, 0, len(BINS) - 1)


def _smooth(a):
    """Gaussian of ~SMOOTH_KM on a 4x coarser grid (fast), back to full size."""
    h, w = a.shape
    s = a[: h - h % DOWN, : w - w % DOWN].reshape(h // DOWN, DOWN, w // DOWN, DOWN).sum((1, 3))
    s = gaussian_filter(s, SMOOTH_KM / PX_KM / DOWN)
    out = np.zeros_like(a)
    out[: h - h % DOWN, : w - w % DOWN] = np.repeat(np.repeat(s, DOWN, 0), DOWN, 1)
    return out


def learn(pairs, inside, local=True):
    """pairs: [(raw mm/h, composite mm/h on the site grid)]. Returns a model, or None when there is too
    little rain to learn from."""
    Rb, Cb = np.zeros(len(BINS)), np.zeros(len(BINS))
    both = []
    for r, c in pairs:
        m = (r >= BINS[0]) & (c >= COMP_RAIN) & inside
        if m.any():
            k = _bin(r[m])
            Rb += np.bincount(k, r[m], len(BINS)); Cb += np.bincount(k, c[m], len(BINS))
            both.append((r, c, m))
    if Rb.sum() < MIN_SUM:
        return None
    g = float(np.clip(Cb.sum() / Rb.sum(), LO, HI))
    f = np.clip((Cb + SHRINK_BIN * g) / (Rb + SHRINK_BIN), LO, HI)
    model = {"g": g, "f": f, "map": None, "n": float(Rb.sum())}
    if local:
        R = np.zeros(inside.shape, np.float32); C = np.zeros(inside.shape, np.float32)
        for r, c, m in both:
            R[m] += r[m] * f[_bin(r[m])]; C[m] += c[m]
        a = SHRINK_MAP * len(both)
        model["map"] = np.clip((_smooth(C) + a) / (_smooth(R) + a), MAP_LO, MAP_HI).astype(np.float32)
    return model


def apply(model, r, wet=0.0):
    """Corrected mm/h. Pixels below `wet` (dry on the site) are left as they are."""
    if model is None:
        return r
    fac = model["f"][_bin(r)]
    if model["map"] is not None:
        fac = fac * model["map"]
    out = np.where(r >= max(wet, BINS[0]), r * np.clip(fac, LO, HI), r)
    return out.astype(np.float32)


def comp_on_site(png, idx):
    """Composite PNG -> mm/h on the site grid. idx = compare_composite.site_to_comp_index()."""
    import compare_composite as cc
    ri, ci, ok = idx
    c = cc.decode_comp(png)
    f = np.where(ok, c[ri, ci], 0.0).astype(np.float32)
    return np.roll(np.roll(f, SHIFT[0], 0), SHIFT[1], 1)
