"""Trial in the background, never shown on the site and never waited for by it (.github/workflows/shadow.yml).

While it rains: every 10 minutes, at the rain gauges, 10, 30 and 60 minutes ahead, what the site's methods say, what the
network that also learned the composite says, and the amounts calibrated to the gauges. Radar: the frames the site's own run
saved (`archive` branch). Composite: whatever is really published at that moment, one new picture every 10 minutes.
  python experiment/shadow.py live ARCHIVE_DIR OUT_DIR      loops while it rains, saves OUT_DIR/YYYY-MM-DD/HHMM.npz
  python experiment/shadow.py report OUT_DIR [--from D]     against the gauges (IMS_API_TOKEN); totals only"""
import glob, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [ROOT, HERE]
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo
import numpy as np, torch
from scipy import ndimage
import gauge_check as gc, nowcast2 as m, dl, duo as Q, gauge_amount_ml as A
from verify import sample_many

five = timedelta(minutes=5); LEADS = (10, 30, 60); QS = A.QS; IL = ZoneInfo("Asia/Jerusalem")
COLS = A.FEAT + ["site_rain", "raw_rain", "comp_rain", "site_heavy", "raw_heavy", "comp_heavy", "calibrated"]; I = {k: i for i, k in enumerate(COLS)}
now_il = lambda: datetime.now(IL).replace(tzinfo=None)


def load_duo(w="all"):
    z = np.load(os.path.join(HERE, f"duo_{w}.npz")); net = Q.Duo(); net.load_state_dict({k: torch.from_numpy(z[k].astype(np.float32)) for k in z.files}); return net.eval()


def predict(F, C, t0, ST, mdl, six, net, calib, late):
    """[lead, station, COLS]. late: how old the newest composite is (None: there is none). Same steps as the studies
    (gauge_amount_ml.day, duo_check.day)."""
    t1 = time.time(); fixes = gc.Corrections(F, C); fixes.LATE = late if late is not None else timedelta(days=9); n_ = len(ST)
    xs = np.array([s["px"] for s in ST], float); ys = np.array([s["py"] for s in ST], float)
    at_ = [np.clip(ys / dl.DS - .5, 0, 233.9), np.clip(xs / dl.DS - .5, 0, 233.9)]; at = lambda c: ndimage.map_coordinates(c, at_, order=1)
    height = np.load(os.path.join(ROOT, "model", "terrain.npz"))["height"][np.clip((ys / 4).astype(int), 0, 234), np.clip((xs / 4).astype(int), 0, 234)]; km = np.array([s["km"] for s in ST])
    pick = lambda f, x, y: f[np.clip(np.round(y).astype(int), 0, f.shape[0] - 1), np.clip(np.round(x).astype(int), 0, f.shape[1] - 1)]
    b3 = lambda f: ndimage.uniform_filter(f, 3, mode="nearest"); rains = lambda v: np.where(v >= m.RAIN_MM, v, 0); f0 = F[t0]
    U, V, _, (cy, cx) = m.motion_field([(t0 - j * five, F[t0 - j * five]) for j in range(6, -1, -1)])
    X = dl.features({l: F[t0 - timedelta(minutes=l)] for l in dl.AMOUNT_LAGS}, U, V, cy, cx, sample_many, QS, use_terrain=True, lags=dl.AMOUNT_LAGS)
    P = {q: np.array([at(c) for c in (*mdl.probs(x[[0, 1, 2, 5, 6, 7, 8, 9, 10]])[:2], *dl.amount_probs(six, x))]) for q, x in X.items()}
    t2 = time.time(); c = t0 - fixes.LATE if late is not None else None; E = None
    if c is not None and c in C: lag = int(late.total_seconds() // 60) + 5; E = {q: x[0] for q, x in dl.features({lag: fixes.on_site(c)}, U, V, cy, cx, sample_many, QS, lags=(lag,)).items()}
    N = {}
    for q, x in X.items():
        e = np.stack([E[q], np.ones((235, 235))] if E is not None else [np.zeros((235, 235))] * 2)
        with torch.no_grad(): p = torch.sigmoid(net(torch.from_numpy(np.concatenate([x[:5], x[6:11], np.zeros((2, 235, 235)), x[5:6], e]).astype(np.float32)[None])))[0].numpy()
        N[q] = [at(p[k]) for k in (0, 7, 3, 9)]                  # raw: rain, composite: rain, raw: heavy, composite: heavy
    t3 = time.time(); pos = {0: (xs, ys)}
    for q in range(1, max(QS) + 1):
        vx, vy = sample_many(U, V, cy, cx, *pos[q - 1]); pos[q] = (pos[q - 1][0] - vx, pos[q - 1][1] - vy)
    fix = fixes.at(t0); B, top = fixes.classes(fix, f0, six.classes_mm); raw3, cor3 = b3(f0), b3(fixes.frame(fix, f0)); flat = ndimage.uniform_filter(f0, 3); near = pick(flat, xs, ys)
    b9, b25 = (ndimage.uniform_filter(f0, z, mode="constant") for z in (9, 25)); w25 = ndimage.uniform_filter((f0 >= .1).astype(np.float32), 25, mode="constant")
    one = lambda q: rains(pick(cor3, *pos[0])) if q == 0 else np.array([gc.shown_mm(v, P[q][[0, 2, 3, 4, 5, 6], i], [mdl.thr[q]] + [six.thr[q]] * 5, B, top) for i, v in enumerate(pick(cor3, *pos[q]))])
    full = lambda v: np.full(n_, v, float); out = []
    for L in LEADS:
        a, b = L - 10, L - 5; pa = P[a][0] if a else (pick(raw3, xs, ys) >= .1) * 1.; mx = lambda u, v: np.maximum(u, v)
        f = np.c_[(one(a) + one(b)) / 12, pick(cor3, *pos[a]), pick(cor3, *pos[b]), pick(raw3, *pos[a]), pick(raw3, *pos[b]), pick(b9, *pos[b]), pick(b25, *pos[b]), pick(w25, *pos[b]),
                  pick(raw3, xs, ys), pa, P[b][0], P[b][2:].T, full(fix["g"] if fix else 1), km, height].astype(np.float32)
        r = [mx(P[b][0] / mdl.thr[b], P[a][0] / mdl.thr[a] if a else (near >= .1) * 9.), mx(N[b][0], N[a][0] if a else (near >= .1) * 1.), mx(N[b][1], N[a][1]) if a else N[b][1],
             mx(P[b][1], P[a][1] if a else (near >= 2) * 1.), mx(N[b][2], N[a][2] if a else (near >= 2) * 1.), mx(N[b][3], N[a][3]) if a else N[b][3]]
        z = np.maximum(.02, calib[L].predict(f)) if calib else full(np.nan)               # what would fall if it rains; rain or dry is decided apart
        out.append(np.c_[f, np.array(r).T, z].astype(np.float32))
    return np.array(out), {"site_seconds": round(t2 - t1, 2), "new_network_seconds": round(t3 - t2, 2)}


class Published(gc.Composites):
    """The composites on the data site right now; each picture is downloaded once."""
    def __init__(self): self.zips, self.png = {}, {}
    def refresh(self, t):
        import html, urllib.parse, imsdata; self.im = imsdata; cc = gc.cc
        names = {cc.comp_time(f"radar280comp_{s}.png"): f"radar280comp_{s}.png" for s in set(cc.COMP_RE.findall(urllib.parse.unquote(html.unescape(imsdata._curl(cc.COMP, timeout=60).decode("utf-8", "replace")))))}
        self.zips = {c: (self, n) for c, n in names.items() if t - timedelta(hours=2) <= c <= t}
    def read(self, name):
        if name not in self.png: self.png[name] = self.im._curl(gc.cc.COMP + name, timeout=60)
        return self.png[name]


def station_list(out):
    p = os.path.join(out, "stations.json")                          # where the gauges are (public); never what they measured
    if os.path.exists(p): return json.load(open(p))
    raise SystemExit("no stations.json yet: run shadow_fit.py first")


def live(arch, out, hours):
    import joblib; torch.set_num_threads(2); ST, t_end = station_list(out), time.time() + 3600 * hours
    calib = joblib.load(os.path.join(out, "calib.joblib")); mdl, six, net = dl.Model(), dl.Model(dl.AMOUNT_PATH), load_duo(); C, done, dry, saved = Published(), None, time.time(), time.time(); new = 0
    def push():
        subprocess.run("git add -A && (git diff --cached --quiet || git -c user.name='github-actions[bot]' -c user.email='41898282+github-actions[bot]@users.noreply.github.com' commit -qm 'Background trial') && git push -q origin shadow", shell=True, cwd=out)
    while time.time() < t_end:
        try:
            subprocess.run("git fetch -q --depth 1 origin archive && git reset -q --hard FETCH_HEAD", shell=True, cwd=arch, check=True, timeout=120)
            F = gc.Frames([arch]); t = max((x for x in F.path if x <= now_il() + five), default=datetime.min); t0 = t - timedelta(minutes=t.minute % 10) if t > datetime.min else t
            if now_il() - t < timedelta(minutes=40): dry = time.time()
            elif time.time() - dry > 2400: print("no rain for 40 minutes: done", flush=True); break
            if t0 != done and now_il() - t0 < timedelta(minutes=40) and all(t0 - j * five in F for j in range(7)):
                made = now_il(); err = None
                try: C.refresh(t0)
                except Exception as e: err = type(e).__name__; C.zips = {}
                age = int((made - max(C.zips)).total_seconds() // 60) if C.zips else None
                C.zips = {c: v for c, v in C.zips.items() if c <= t0 - gc.Corrections.LATE}      # as in the studies: never one that a visitor at t0 could not have had
                late = t0 - max(C.zips) if C.zips else None
                x, secs = predict(F, C, t0, ST, mdl, six, net, calib, late)
                info = {"t0": f"{t0:%Y-%m-%dT%H:%M}", "made": f"{made:%Y-%m-%dT%H:%M:%S}", "composite_age_min": None if late is None else int(late.total_seconds() // 60), "composite_age_when_made_min": age, "composite_error": err, **secs}
                os.makedirs(d := os.path.join(out, f"{t0:%Y-%m-%d}"), exist_ok=True); np.savez_compressed(os.path.join(d, f"{t0:%H%M}.npz"), x=x.astype(np.float16), id=np.array([s["id"] for s in ST]), info=json.dumps(info))
                done = t0; new += 1; print(info, flush=True)
        except Exception as e: print("failed, going on:", type(e).__name__, str(e)[:200], flush=True)
        if time.time() - saved > 1200: push(); saved = time.time()
        time.sleep(60)
    push(); print(new, "moments saved", flush=True)


sc = lambda s, w: (round(float(100 * (s & w).sum() / max(1, (s | w).sum())), 1), round(float(100 * (s & w).sum() / max(1, w.sum()))), round(float(100 * (s & ~w).sum() / max(1, s.sum()))))


def report(out, d0):
    ST = station_list(out); lim = json.load(open(os.path.join(out, "limits.json"))); files = [p for p in sorted(glob.glob(os.path.join(out, "20*", "*.npz"))) if p.split(os.sep)[-2] >= d0]
    if not files: raise SystemExit("nothing saved yet")
    Z = [(json.loads(str(z["info"])), z["id"], z["x"].astype(np.float32)) for z in map(np.load, files)]; T = [datetime.fromisoformat(i["t0"]) for i, _, _ in Z]
    age = np.array([i["composite_age_min"] if i["composite_age_min"] is not None else np.nan for i, _, _ in Z]); wait = np.array([(datetime.fromisoformat(i["made"]) - t).total_seconds() / 60 for (i, _, _), t in zip(Z, T)])
    R = {"moments": len(Z), "from": f"{T[0]:%Y-%m-%d}", "to": f"{T[-1]:%Y-%m-%d}", "composite_age_min": dict(zip(("half", "9 of 10", "missing"), (float(np.nanmedian(age)), float(np.nanquantile(age, .9)), int(np.isnan(age).sum())))),
         "scan_age_when_made_min": float(np.median(wait)), "new_network_seconds": float(np.median([i["new_network_seconds"] for i, _, _ in Z])), "leads": {}}
    tok = os.environ["IMS_API_TOKEN"].strip(); G, t_end = {}, time.time() + 5400
    for k in range(6):
        miss = [s for s in ST if not G.get(s["id"])]
        if len(miss) <= (.1 if k < 3 else .3) * len(ST) or time.time() > t_end: break
        if k: time.sleep(600)
        G.update({a: v for a, v in gc.gauge_series(miss, tok, T[0].date(), (T[-1] + timedelta(hours=1)).date()).items() if v})
    if len(G) < gc.MIN_ANSWERED * len(ST): raise SystemExit("too few stations answered")
    jer = {s["id"] for s in ST if abs(s["lat"] - 31.77) < .2 and 35 < s["lon"] < 35.4}; south = {s["id"] for s in ST if s["lat"] < 31.5}
    for j, L in enumerate(LEADS):
        x = np.concatenate([z[2][j] for z in Z]); ids = np.concatenate([z[1] for z in Z]); g = np.concatenate([[G.get(int(i), {}).get(t + timedelta(minutes=L), np.nan) for i in z[1]] for z, t in zip(Z, T)]).astype(float); ok = ~np.isnan(g); x, ids, g = x[ok], ids[ok], g[ok]
        c = lambda k: x[:, I[k]]; l = lim[str(L)]; r = {"site": c("site_rain") >= 1, "new": (c("raw_rain") + c("comp_rain")) / 2 >= l["mix_rain"]}; h = {"site": c("site_heavy") >= l["site_heavy"], "new": (c("raw_heavy") + c("comp_heavy")) / 2 >= l["mix_heavy"]}
        w, hv = g >= A.WET, g >= A.HEAVY; J, S_ = np.isin(ids, list(jer)), np.isin(ids, list(south)); now = c("shown").astype(float); cal = np.where(now > 0, c("calibrated"), 0).astype(float)
        mm = {"site": now, "calibrated": cal, "average of both": (now + cal) / 2, "new network + calibrated": np.where(r["new"], c("calibrated"), 0).astype(float)}
        R["leads"][L] = {"wet": int(w.sum()), "heavy": int(hv.sum()), "rain": {k: sc(v, w) for k, v in r.items()}, "rain Jerusalem": {k: sc(v[J], w[J]) for k, v in r.items()}, "rain south": {k: sc(v[S_], w[S_]) for k, v in r.items()}, "heavy rain": {k: sc(v, hv) for k, v in h.items()},
                         "amounts": {k: (round(float(A.overlap(v, g)), 1), round(float(v.sum() / max(1e-9, g.sum())), 2)) for k, v in mm.items()}}
    json.dump(R, open(os.path.join(out, "report.json"), "w"), indent=1)
    for k, v in R.items():
        if k != "leads": print(k, v)
    for L, r in R["leads"].items():
        print(f"\n{L} MINUTES AHEAD")
        for k, v in r.items(): print(f"  {k}: {v}")


if __name__ == "__main__":
    if sys.argv[1] == "live": live(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 5.5)
    else: report(sys.argv[2], sys.argv[4] if len(sys.argv) > 4 else "2027-01-01")
