"""The gauge calibration of the forecast as plain arrays: gradient-boosted trees fitted by gauge_forecast_ml.py --train
(scikit-learn), run here in numpy so the site's build needs no extra package. One rain-chance model, one amount model
and one "it rains" limit per lead time. Holds only the trees, no gauge data."""
import json
import numpy as np


def pack(est):
    nodes, start = [], []
    for it in est._predictors:
        start.append(sum(len(x) for x in nodes)); nodes.append(it[0].nodes)
    off = np.repeat(start, [len(x) for x in nodes]); a = np.concatenate(nodes)
    return {"root": np.array(start, np.int32), "feat": a["feature_idx"].astype(np.int16), "thr": a["num_threshold"].astype(np.float64),
            "left": (a["left"] + off).astype(np.int32), "right": (a["right"] + off).astype(np.int32), "leaf": a["is_leaf"].astype(bool),
            "value": a["value"].astype(np.float32), "base": np.array(float(np.ravel(est._baseline_prediction)[0]))}


def run(t, X, prob):
    X = np.asarray(X, np.float32); out = np.full(len(X), float(t["base"])); row = np.arange(len(X))
    for r in t["root"]:
        at = np.full(len(X), r)
        while True:
            go = ~t["leaf"][at]
            if not go.any(): break
            i, n = row[go], at[go]
            at[go] = np.where(X[i, t["feat"][n]] <= t["thr"][n], t["left"][n], t["right"][n])
        out += t["value"][at]
    return 1 / (1 + np.exp(-out)) if prob else np.exp(out)


def save(path, models, info):
    d = {f"{L}.{kind}.{k}": v for L, m in models.items() for kind in ("rain", "mm") for k, v in m[kind].items()}
    np.savez_compressed(path, info=json.dumps({**info, "limits": {str(L): m["limit"] for L, m in models.items()}}), **d)


class Calib:
    def __init__(self, path):
        z = np.load(path); self.info = json.loads(str(z["info"])); self.cols = self.info["cols"]
        self.limit = {int(k): v for k, v in self.info["limits"].items()}; self.t = {}
        for k in z.files:
            if k != "info": L, kind, f = k.split("."); self.t.setdefault((int(L), kind), {})[f] = z[k]

    def chance(self, L, X): return run(self.t[(L, "rain")], X, True)
    def amount(self, L, X): return run(self.t[(L, "mm")], X, False)
