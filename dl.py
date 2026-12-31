"""Experimental learned nowcast: a small convolutional network that corrects the advection forecast.

The physics stays the same as the main forecast (the rain is carried along the motion field); the network
looks at the carried rain from the last three frames around each place and decides where it will really
rain, so it can learn where cells form, die, or the motion is off. It works on a 4x coarser grid (~2.4 km).

Inputs per lead time (channels):
  0..2  rain (dB) of the frames t0, t0-5 and t0-10, each carried along the backward trajectory to the target
  3     lead time / 60
Output: probability of rain (>= RAIN_MM) at the target cell; "rain" when it passes a threshold per lead.
The network is residual: it starts as the advection forecast and learns only corrections to it, so with
little data it stays close to the advection forecast instead of doing worse.

Training: train_dl.py (PyTorch). Running: plain numpy (no PyTorch needed in the 5-minute build).
"""
import os
import numpy as np
from scipy import ndimage

DS = 4
ZERO_DB = -15.0
LAGS = (0, 5, 10)                 # minutes before the origin
LEADS = list(range(5, 61, 5))
AMOUNT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "amounts.npz")      # see amount_probs
AMOUNT_LAGS = (0, 5, 10, 20, 30)
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "dl.npz")
TERRAIN_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "terrain.npz")   # terrain.py
N_TERRAIN = 5                     # extra channels when the model uses the ground (see features)
_TERRAIN = None


def terrain():
    """(height in km, sea 0..1) on the coarse grid."""
    global _TERRAIN
    if _TERRAIN is None:
        z = np.load(TERRAIN_PATH)
        _TERRAIN = (z["height"].astype(np.float32) / 1000.0, z["sea"].astype(np.float32))
    return _TERRAIN


def coarse(f):
    h, w = f.shape
    c = f[: h // DS * DS, : w // DS * DS].reshape(h // DS, DS, w // DS, DS).mean((1, 3))
    return np.round(c, 4)        # so that a cell full of 0.1 is 0.1 and not 0.0999999


def to_db(mm):
    return np.where(mm >= 0.1, 10 * np.log10(np.maximum(mm, 0.1)), ZERO_DB)


def features(frames, U, V, cy, cx, sample_many, leads=LEADS, at_origin=None, use_terrain=False, lags=None):
    """frames: {lag_minutes: full-res mm field} for LAGS (or lags). Returns {lead: array (C, h, w)} on the coarse grid.
    at_origin(lead, xs, ys), if given, is called with each coarse cell's trajectory origin (full-res pixels) and its
    results are returned as a second dict {lead: (h, w)} (training uses it to score other methods on the same cells).
    use_terrain adds the ground the rain crosses on its way to each cell (heights in km):
      height at the cell, height at the cell minus where the rain comes from (> 0: it climbs, < 0: it comes down),
      highest ground on the way minus the cell (> 0: a ridge was crossed, rain shadow), sea at the cell,
      share of the way over sea."""
    cf = {lag: (to_db(coarse(f)) - ZERO_DB) / 40.0 for lag, f in frames.items()}   # ~0..1.2
    h, w = next(iter(cf.values())).shape
    yy, xx = np.mgrid[0:h, 0:w]
    xs, ys = (xx.ravel() + 0.5) * DS, (yy.ravel() + 0.5) * DS
    lags = lags or LAGS
    need = max(leads) + max(lags)
    pos = {0: (xs.copy(), ys.copy())}
    for minute in range(1, need + 1):
        vx, vy = sample_many(U, V, cy, cx, xs, ys)
        xs, ys = xs - vx, ys - vy
        pos[minute] = (xs.copy(), ys.copy())
    if use_terrain:
        H, SEA = terrain()
        at = lambda f, px, py: ndimage.map_coordinates(f, [py / DS - 0.5, px / DS - 0.5], order=1, mode="nearest")
        h0, s0 = at(H, *pos[0]), at(SEA, *pos[0])
        hmax, ssum = h0.copy(), s0.copy()
        ground, want = {}, set(leads)
        for minute in range(1, max(leads) + 1):
            hm = at(H, *pos[minute]); ssum += at(SEA, *pos[minute]); hmax = np.maximum(hmax, hm)
            if minute in want:
                ground[minute] = [g.reshape(h, w) for g in (h0, h0 - hm, hmax - h0, s0, ssum / (minute + 1))]
    out = {}
    for lead in leads:
        ch = []
        for lag in lags:
            px, py = pos[lead + lag]
            ch.append(ndimage.map_coordinates(cf[lag], [py / DS - 0.5, px / DS - 0.5], order=1, mode="nearest").reshape(h, w))
        ch.append(np.full((h, w), lead / 60.0))
        if use_terrain:
            ch += ground[lead]
        out[lead] = np.stack(ch).astype(np.float32)
    if at_origin is None:
        return out
    return out, {lead: at_origin(lead, *pos[lead]).reshape(h, w) for lead in leads}


def truth(f_mm, rain_mm):
    return (coarse(f_mm) >= rain_mm).astype(np.float32)


# ---- numpy forward pass of the trained network ----
def _conv(x, W, b, dil):
    """x: (C, h, w); W: (O, C, 3, 3) or (O, C, 1, 1); 'same' zero padding with dilation."""
    O, C, kh, kw = W.shape
    if kh == 1:
        return np.tensordot(W[:, :, 0, 0], x, axes=([1], [0])) + b[:, None, None]
    p = dil
    xp = np.pad(x, ((0, 0), (p, p), (p, p)))
    h, w = x.shape[1:]
    y = np.zeros((O, h, w), np.float32)
    for i in range(3):
        for j in range(3):
            y += np.tensordot(W[:, :, i, j], xp[:, i * dil:i * dil + h, j * dil:j * dil + w], axes=([1], [0]))
    return y + b[:, None, None]


class Model:
    def __init__(self, path=MODEL_PATH):
        self.ok = os.path.exists(path)
        if not self.ok:
            return
        z = np.load(path)
        self.layers = [(z[f"w{k}"], z[f"b{k}"], int(z["dil"][k])) for k in range(len(z["dil"]))]
        self.thr = {int(l): float(t) for l, t in zip(z["leads"], z["thr"])}
        self.info = str(z["info"]) if "info" in z else ""
        self.scale, self.adv_thr = float(z["scale"]), float(z["adv_thr"])
        self.terrain = self.layers[0][0].shape[1] > 4          # trained with the ground channels
        # intensity (models since Dec 2026): one output per class "at least CLASS_MM mm/h" (raw radar scale)
        self.adv_thrs = [float(v) for v in z["adv_thrs"]] if "adv_thrs" in z else [self.adv_thr]
        self.classes_mm = [float(v) for v in z["classes_mm"]] if "classes_mm" in z else []
        self.thr_k = [{int(l): float(t) for l, t in zip(z["leads"], row)} for row in z["thr_k"]] if "thr_k" in z else [self.thr]

    def probs(self, x, monotone=True):
        """(K, h, w): probability of each intensity class (class 0 = rain). Residual network: the advection
        forecast (channel 0 against each class threshold) plus a learned correction. monotone: a stronger class
        is never more likely than a weaker one."""
        h = x
        for k, (W, b, dil) in enumerate(self.layers):
            h = _conv(h, W, b, dil)
            if k < len(self.layers) - 1:
                h = np.maximum(h, 0)
        base = np.stack([self.scale * (x[0] - t) for t in self.adv_thrs])
        p = 1 / (1 + np.exp(-np.clip(base + h[:len(self.adv_thrs)], -30, 30)))
        return np.minimum.accumulate(p, axis=0) if monotone else p

    def prob(self, x):
        """Probability of rain (>= RAIN_MM)."""
        return self.probs(x, monotone=False)[0]


def amount_probs(net, x):
    """How hard it rains, where the site's own network says rain: chance of at least 0.5, 1.2, 2, 6 and 13 mm/h (raw radar
    scale). net: Model(AMOUNT_PATH), learned on three winters; x: features with AMOUNT_LAGS and the ground.
    It never decides rain or dry. Against the gauges (17/11-30/12/2026, days it had not learned from) the amounts shown
    overlap the measured ones better than with the site's three classes: 34.5 against 31.7 half an hour ahead, 26.3
    against 23.1 an hour ahead (experiment/unet_check.py)."""
    unseen = np.zeros((2,) + x.shape[1:], np.float32)      # "the low scan sees nothing here": only in the old winters' pictures
    return net.probs(np.concatenate([x[:5], x[6:11], unseen, x[5:6]]), monotone=False)[1:]
