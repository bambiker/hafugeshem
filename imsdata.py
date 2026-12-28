"""Radar frames from the IMS data site (needs an account): IMS_RADAR_RAW/iltlv.YYYYmmddHHMMSS.PPI.NNNN.h5.

Each PPI file is the 0.3° base scan as rain rate (mm/h, Marshall-Palmer), on the same 940x940 grid as the
radar image on ims.gov.il (azimuthal equidistant around Bet Dagan, 595 m pixels), so it drops into the same
pipeline. File names carry UTC; everything else here works in Israel local time, like the rest of the code.
The files are up 1-6 minutes after the time in their name (median ~2.5; raw_lag.py, Dec 2026), sooner than the image on ims.gov.il.

The site uses Windows (NTLM) login, so downloads go through curl --ntlm. The user name and password come from
the IMS_USER / IMS_PASS environment variables (GitHub secrets) and are passed to curl on stdin, never on the
command line.
"""
import io, os, re, subprocess
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import numpy as np

ROOT = "https://data.israel-meteo-service.org/ims/"
RAW = ROOT + "IMS_RADAR_RAW/"
IL = ZoneInfo("Asia/Jerusalem")
PPI_RE = re.compile(r"iltlv\.(\d{14})\.PPI\.\d+\.h5")
NODATA = 65535.0


def configured():
    return bool(os.environ.get("IMS_USER") and os.environ.get("IMS_PASS"))


def _curl(url, timeout=60, rng=None):
    """rng=(first, last) byte: only that part of the file (HTTP Range)."""
    cfg = 'user = "%s:%s"\n' % (os.environ["IMS_USER"], os.environ["IMS_PASS"])
    extra = ["-r", "%d-%d" % rng] if rng else []
    r = subprocess.run(["curl", "-sS", "-f", "-L", "--ntlm", "-K", "-", "--max-time", str(timeout),
                        "--retry", "2", "--retry-all-errors", *extra, url],
                       input=cfg.encode(), capture_output=True)
    if r.returncode:
        raise RuntimeError(f"curl {r.returncode} for {url.rsplit('/', 1)[-1]}: {r.stderr.decode()[-200:].strip()}")
    return r.stdout


def scan_time(name):
    """File name (UTC, seconds after the 5-minute mark) -> Israel local time of the 5-minute slot."""
    t = datetime.strptime(PPI_RE.search(name).group(1), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    t = t.replace(second=0) - timedelta(minutes=t.minute % 5)
    return t.astimezone(IL).replace(tzinfo=None)


LAST_HTML = None


def listing(tries=3):
    """{local time: file name} of every PPI file on the site (about a month). An empty or failed listing is
    tried again (once it came back empty while the site was busy, and the build fell back to the slower source)."""
    import time
    global LAST_HTML
    keep = os.environ.get("LISTING_FILE")   # the page that wait_scan.py has just read: no need to ask for it again
    if keep and os.path.exists(keep) and time.time() - os.path.getmtime(keep) < 20:
        LAST_HTML = open(keep, encoding="utf-8").read()
        return {scan_time(name): name for name in set(re.findall(r"iltlv\.\d{14}\.PPI\.\d+\.h5", LAST_HTML))}
    for k in range(tries):
        try:
            html = _curl(RAW, timeout=90).decode("utf-8", "replace")
            LAST_HTML = html                    # the volume files (PVOL) are in the same listing
            out = {scan_time(name): name for name in set(re.findall(r"iltlv\.\d{14}\.PPI\.\d+\.h5", html))}
            if out or k == tries - 1:
                return out
            print(f"data site listing empty, trying again ({k + 1}/{tries})", flush=True)
        except Exception as e:
            if k == tries - 1:
                raise
            print(f"data site listing failed ({e}), trying again ({k + 1}/{tries})", flush=True)
        time.sleep(10)


def decode(h5bytes):
    """PPI file -> mm/h float array (0 where no rain or outside the radar's reach)."""
    import h5py
    with h5py.File(io.BytesIO(h5bytes), "r") as f:
        d = f["dataset1/data1/data"][:].astype(np.float32)
        what = f["dataset1/what"].attrs
        gain, offset = float(what.get("gain", 1.0)), float(what.get("offset", 0.0))
        nodata = float(what.get("nodata", NODATA))
    bad = (d == nodata) | ~np.isfinite(d)
    d = d * gain + offset
    d[bad] = 0.0
    return np.maximum(d, 0.0)


def fetch(name, cache_dir=None):
    """Bytes of one PPI file, from cache_dir when it was downloaded before (files never change)."""
    p = os.path.join(cache_dir, name) if cache_dir else None
    if p and os.path.exists(p) and os.path.getsize(p) > 0:
        return open(p, "rb").read()
    data = _curl(RAW + name)
    if p:
        os.makedirs(cache_dir, exist_ok=True)
        with open(p, "wb") as fh:
            fh.write(data)
    return data
