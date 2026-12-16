"""Correct the raw radar's rain amounts with the IMS composite (radars + rain gauges).

The raw 0.3° scan shows several times less rain than the composite, and by different amounts in different
places and at different strengths. The composite is ~11 minutes late, but that ratio changes slowly, so the
correction is learned from the composites already published (the last hour) and applied to the newest frames.

What it learns, from pixels where both saw rain:
  - a factor per raw strength (weak rain at a cloud's edge is off by more than its core), and
  - a smooth map (~15 km) of what is still left, per area of the country.
Both are pulled towards the overall factor where there was little rain to learn from, and clipped.
Guards against huge amounts: nothing is corrected when the last hour had too little rain to learn from;
the factor stays between 1 and HI; and a corrected pixel is never stronger than the strongest rain the
composite itself showed in that hour (its 99.5th percentile), unless the raw radar already shows more.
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
LO, HI = 1.0, 8.0          # the factor's range
CAP_Q, CAP_MIN = 99.5, 4.0 # corrected mm/h <= this percentile of the composite's recent rain (at least CAP_MIN)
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


def learn(pairs, inside, local=True, all_raw=True):
    """pairs: [(raw mm/h, composite mm/h on the site grid)]. Returns a model, or None when there is too
    little rain to learn from. all_raw: learn from every pixel where the raw radar shows rain, also where the
    composite is dry (the honest average); False: only where both see rain (overstates weak rain)."""
    Rb, Cb = np.zeros(len(BINS)), np.zeros(len(BINS))
    both, cvals = [], []
    for r, c in pairs:
        cw = c[(c >= COMP_RAIN) & inside]
        if cw.size:
            cvals.append(cw)
        m = (r >= BINS[0]) & inside & ((c >= COMP_RAIN) | all_raw)
        if m.any():
            k = _bin(r[m])
            Rb += np.bincount(k, r[m], len(BINS)); Cb += np.bincount(k, c[m], len(BINS))
            both.append((r, c, m))
    if Rb.sum() < MIN_SUM:
        return None
    g = float(np.clip(Cb.sum() / Rb.sum(), LO, HI))
    f = np.clip((Cb + SHRINK_BIN * g) / (Rb + SHRINK_BIN), LO, HI)
    cap = max(CAP_MIN, float(np.percentile(np.concatenate(cvals), CAP_Q))) if cvals else CAP_MIN
    model = {"g": g, "f": f, "map": None, "n": float(Rb.sum()), "cap": cap}
    if local:
        R = np.zeros(inside.shape, np.float32); C = np.zeros(inside.shape, np.float32)
        for r, c, m in both:
            R[m] += r[m] * f[_bin(r[m])]; C[m] += c[m]
        a = SHRINK_MAP * len(both)
        model["map"] = np.clip((_smooth(C) + a) / (_smooth(R) + a), MAP_LO, MAP_HI).astype(np.float32)
    return model


def learn_qm(pairs, inside, local=True):
    """Quantile mapping: the k-th strongest raw pixel of the last hour gets the k-th strongest composite value,
    so the corrected amounts have the composite's spread (strong stays strong, drizzle stays drizzle) instead
    of being pulled to the middle. Same guards as learn(); the map then corrects what is left by area."""
    rv, cv = [], []
    for r, c in pairs:
        rv.append(r[(r >= BINS[0]) & inside]); cv.append(c[(c >= COMP_RAIN) & inside])
    rv, cv = np.sort(np.concatenate(rv))[::-1], np.sort(np.concatenate(cv))[::-1]
    if rv.sum() < MIN_SUM or cv.size == 0:
        return None
    g = float(np.clip(cv.sum() / rv.sum(), LO, HI))
    # a table: raw mm/h -> factor, at 60 raw levels (log spaced)
    lv = np.geomspace(BINS[0], max(rv[0], BINS[0] * 2), 60)
    k = np.searchsorted(-rv, -lv, side="right")          # how many raw pixels are at least lv
    k = np.clip(k - 1, 0, None)
    comp_at = cv[np.minimum(k, cv.size - 1)]
    fac = np.clip(comp_at / lv, LO, HI)
    cap = max(CAP_MIN, float(np.percentile(cv, CAP_Q)))
    model = {"g": g, "qm": (lv, fac), "f": None, "map": None, "n": float(rv.sum()), "cap": cap}
    if local:
        R = np.zeros(inside.shape, np.float32); C = np.zeros(inside.shape, np.float32)
        for r, c in pairs:
            m = (r >= BINS[0]) & inside
            R[m] += r[m] * np.interp(np.log(r[m]), np.log(lv), fac); C[(c >= COMP_RAIN) & inside] += c[(c >= COMP_RAIN) & inside]
        a = SHRINK_MAP * len(pairs)
        model["map"] = np.clip((_smooth(C) + a) / (_smooth(R) + a), MAP_LO, MAP_HI).astype(np.float32)
    return model


def apply(model, r, wet=0.0):
    """Corrected mm/h. Pixels below `wet` (dry on the site) are left as they are."""
    if model is None:
        return r
    if model.get("qm") is not None:
        lv, fq = model["qm"]
        fac = np.interp(np.log(np.maximum(r, BINS[0])), np.log(lv), fq)
    else:
        fac = model["f"][_bin(r)]
    if model["map"] is not None:
        fac = fac * model["map"]
    cor = np.maximum(np.minimum(r * np.clip(fac, LO, HI), model.get("cap", np.inf)), r)
    out = np.where(r >= max(wet, BINS[0]), cor, r)
    return out.astype(np.float32)


def comp_on_site(png, idx):
    """Composite PNG -> mm/h on the site grid. idx = compare_composite.site_to_comp_index()."""
    import compare_composite as cc
    ri, ci, ok = idx
    c = cc.decode_comp(png)
    f = np.where(ok, c[ri, ci], 0.0).astype(np.float32)
    return np.roll(np.roll(f, SHIFT[0], 0), SHIFT[1], 1)


def for_site(frames, now_il, log=print):
    """The model for the live build. frames: {Israel time: cleaned raw mm/h}. Uses the newest HISTORY
    composites whose two raw scans are in frames. Returns (model or None, info for nowcast.json)."""
    import html as _h, re, urllib.parse
    from concurrent.futures import ThreadPoolExecutor
    import imsdata
    import compare_composite as cc
    page = urllib.parse.unquote(_h.unescape(imsdata._curl(cc.COMP, timeout=60).decode("utf-8", "replace")))
    names = {cc.comp_time(f"radar280comp_{s}.png"): f"radar280comp_{s}.png" for s in set(cc.COMP_RE.findall(page))}
    use = [c for c in sorted(names) if c <= now_il and all(t in frames for t in window(c))][-HISTORY:]
    if not use:
        log("rain amounts: no composite matches the frames; not corrected")
        return None, None
    with ThreadPoolExecutor(6) as ex:
        pngs = list(ex.map(lambda c: imsdata._curl(cc.COMP + names[c], timeout=60), use))
    idx = cc.site_to_comp_index()
    pairs = []
    for c, png in zip(use, pngs):
        a, b = window(c)
        pairs.append(((frames[a] + frames[b]) / 2, comp_on_site(png, idx)))
    shape = pairs[0][0].shape
    valid = idx[2] & np.roll(np.roll(idx[2], SHIFT[0], 0), SHIFT[1], 1)
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    rx, ry = cc.n.to_px(cc.LAT0, cc.LON0, shape[1], shape[0])
    inside = valid & (np.hypot(xx + 0.5 - rx, yy + 0.5 - ry) * PX_KM <= 150)
    model = learn_qm(pairs, inside)   # quantile mapping + area map: best for drizzle vs heavy (eval_correction, Dec 2026)
    info = {"composites": [c.strftime("%Y-%m-%dT%H:%M:00") for c in use]}
    if model is None:
        log(f"rain amounts: too little rain in {len(use)} composites; not corrected")
        return None, info
    lv, fq = model["qm"]
    by = {f"{lo:g}": round(float(np.interp(np.log(lo), np.log(lv), fq)), 2) for lo in BINS}
    info.update({"method": "quantile", "factor": round(model["g"], 2), "cap_mm_h": round(model["cap"], 1), "by_strength": by})
    log(f"rain amounts: x{model['g']:.2f} overall from {len(use)} composites up to {use[-1]:%H:%M}; "
        f"by strength {list(by.values())}; cap {model['cap']:.0f} mm/h")
    return model, info
