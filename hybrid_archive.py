"""Redo the radar archive (training frames) with the hybrid scan: blocked places (Jerusalem, Judea and Samaria)
from a higher elevation of the volume file of the same slot, as the live build does since 17/12/2026 06:15.

The volume files stay on the data site about a month, so the oldest frames go first. Frames without a volume
file are copied as they are. Resumable: a frame already in --out is skipped. Stops after --hours.

  python hybrid_archive.py --archive archivedir --out hybriddir [--threads 3] [--hours 5]
"""
import argparse, glob, os, shutil, threading, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import numpy as np
from PIL import Image
import imsdata, hybrid, hybrid_scan as hs
import nowcast as n

LEVELS = sorted(n.CB_MM)
LIVE_SINCE = datetime(2026, 12, 17, 6, 15)     # archive frames from the live build are hybrid already


def session_fetch():
    """fetch(url, lo, hi) over a kept-alive NTLM connection per thread (curl starts a new handshake per range)."""
    try:
        import requests
        from requests_ntlm import HttpNtlmAuth
    except ImportError:
        return None
    local = threading.local()
    def fetch(url, lo, hi):
        if not hasattr(local, "s"):
            local.s = requests.Session(); local.s.auth = HttpNtlmAuth(os.environ["IMS_USER"], os.environ["IMS_PASS"])
        for k in range(3):
            try:
                r = local.s.get(url, headers={"Range": f"bytes={lo}-{hi}"}, timeout=60)
                r.raise_for_status()
                return r.content
            except Exception:
                if k == 2:
                    raise
                local.s = requests.Session(); local.s.auth = HttpNtlmAuth(os.environ["IMS_USER"], os.environ["IMS_PASS"])
                time.sleep(3)
    return fetch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cache", default="hybcache"); ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--hours", type=float, default=5.0)
    args = ap.parse_args()
    t0 = time.time()
    pv = hs.pvol_listing()
    print(f"volume files on the site: {len(pv)}, from {min(pv):%d/%m %H:%M}", flush=True)
    files = sorted(glob.glob(os.path.join(args.archive, "*", "*", "*", "*.png")))
    todo = []
    for p in files:
        rel = os.path.relpath(p, args.archive)
        q = os.path.join(args.out, rel)
        if os.path.exists(q):
            continue
        y, mo, d, hm = rel[:-4].split(os.sep)
        todo.append((datetime(int(y), int(mo), int(d), int(hm[:2]), int(hm[2:])), p, q))
    print(f"archive frames {len(files)}, still to do {len(todo)}", flush=True)
    H = hybrid.Hybrid(args.cache); H.grid = hs.Grid()
    fetch = session_fetch()
    print("connection:", "kept-alive session" if fetch else "curl per range", flush=True)
    blocked = H.blocked
    stats = {"filled": 0, "copied": 0, "gone": 0, "failed": 0}
    lock = threading.Lock()

    def one(item):
        t, p, q = item
        if time.time() - t0 > args.hours * 3600:
            return
        os.makedirs(os.path.dirname(q), exist_ok=True)
        if t >= LIVE_SINCE:
            shutil.copy(p, q); key = "copied"
        elif t not in pv:
            shutil.copy(p, q); key = "gone"
        else:
            try:
                f = H.field(t, pv[t], fetch)
                lv = np.array(Image.open(p))
                fl = np.zeros(f.shape, np.uint8)
                for i, v in enumerate(LEVELS, start=1):
                    fl[f >= v - 1e-6] = i
                lv[blocked] = fl[blocked]
                Image.fromarray(lv, "L").save(q, optimize=True); key = "filled"
                os.remove(H._path(t))            # the field is in the frame now
            except Exception as e:
                print(f"  {t:%d/%m %H:%M} failed: {str(e)[-100:]}", flush=True); key = "failed"
        with lock:
            stats[key] += 1
            k = sum(stats.values())
            if k % 50 == 0:
                print(f"  {k}/{len(todo)} {stats} ({time.time() - t0:.0f}s) factors {H._factors()}", flush=True)

    with ThreadPoolExecutor(args.threads) as ex:          # oldest first: those volume files leave the site first
        list(ex.map(one, todo))
    print(f"done: {stats}, {time.time() - t0:.0f}s; factors {H._factors()}", flush=True)


if __name__ == "__main__":
    main()
