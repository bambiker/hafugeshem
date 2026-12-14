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
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "dl.npz")


def coarse(f):
    h, w = f.shape
    return f[: h // DS * DS, : w // DS * DS].reshape(h // DS, DS, w // DS, DS).mean((1, 3))


def to_db(mm):
    return np.where(mm >= 0.1, 10 * np.log10(np.maximum(mm, 0.1)), ZERO_DB)


def features(frames, U, V, cy, cx, sample_many, leads=LEADS, at_origin=None):
    """frames: {lag_minutes: full-res mm field} for LAGS. Returns {lead: array (C, h, w)} on the coarse grid.
    at_origin(lead, xs, ys), if given, is called with each coarse cell's trajectory origin (full-res pixels) and its
    results are returned as a second dict {lead: (h, w)} (training uses it to score other methods on the same cells)."""
    cf = {lag: (to_db(coarse(f)) - ZERO_DB) / 40.0 for lag, f in frames.items()}   # ~0..1.2
    h, w = next(iter(cf.values())).shape
    yy, xx = np.mgrid[0:h, 0:w]
    xs, ys = (xx.ravel() + 0.5) * DS, (yy.ravel() + 0.5) * DS
    need = max(leads) + max(LAGS)
    pos = {0: (xs.copy(), ys.copy())}
    for minute in range(1, need + 1):
        vx, vy = sample_many(U, V, cy, cx, xs, ys)
        xs, ys = xs - vx, ys - vy
        pos[minute] = (xs.copy(), ys.copy())
    out = {}
    for lead in leads:
        ch = []
        for lag in LAGS:
            px, py = pos[lead + lag]
            ch.append(ndimage.map_coordinates(cf[lag], [py / DS - 0.5, px / DS - 0.5], order=1, mode="nearest").reshape(h, w))
        ch.append(np.full((h, w), lead / 60.0))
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

    def prob(self, x):
        """Residual network: the advection forecast (channel 0) plus a learned correction."""
        base = self.scale * (x[0] - self.adv_thr)
        h = x
        for k, (W, b, dil) in enumerate(self.layers):
            h = _conv(h, W, b, dil)
            if k < len(self.layers) - 1:
                h = np.maximum(h, 0)
        return 1 / (1 + np.exp(-np.clip(base + h[0], -30, 30)))
