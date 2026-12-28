"""Wait (a little) for a radar scan newer than the one the live site shows, so a build publishes it at once.

A scan named HH:M0 reaches the IMS data site 1-6 minutes later (median ~2.5; raw_lag.py, Dec 2026). Each run starts
the next one when it ends (pages.yml), so there is always a run here, ready, when the scan comes: it checks the data
site every few seconds, for at most MAX_WAIT, and goes on as soon as a newer scan is up. (cron-job.org also starts a
run every 5 minutes, which restarts the chain if it ever breaks.)
It waits only when the next scan is due within that time, not when the radar is off (no scan in the last
20 minutes) or when it cannot tell what the site shows. It never fails the build: any error ends the wait.
"""
import json, os, sys, time, urllib.error, urllib.request
from datetime import datetime, timedelta
import imsdata

SITE = "https://bambiker.github.io/hafugeshem/data/nowcast.json"
MAX_WAIT = int(os.environ.get("MAX_WAIT", 270))   # seconds
STEP = 8       # between checks; the listing itself takes 4-5 seconds
EARLIEST = timedelta(minutes=1)   # a scan is hardly ever up sooner than this after the time in its name


def live_last():
    # another name every minute: no cached copy (index.html, getData)
    for name in (f"now/{int(time.time() / 60) % 15}", "nowcast"):
        try:
            with urllib.request.urlopen(SITE.replace("nowcast", name), timeout=20) as r:
                meta = json.load(r)
            break
        except urllib.error.HTTPError as e:
            print(name, e.code)
    else:
        raise RuntimeError("the site's forecast file does not answer")
    return max(datetime.fromisoformat(f["time"]) for f in meta["frames"])


def main():
    if not imsdata.configured():
        return print("no data-site login; not waiting")
    shown = live_last()
    due = shown + timedelta(minutes=5) + EARLIEST
    now = datetime.now(imsdata.IL).replace(tzinfo=None)
    if now + timedelta(seconds=MAX_WAIT) < due:
        return print(f"next scan not due before {due:%H:%M:%S}; not waiting")
    start = time.time()
    while True:
        newest = max(imsdata.listing())
        now = datetime.now(imsdata.IL).replace(tzinfo=None)
        waited = int(time.time() - start)
        if newest > shown:
            if os.environ.get("LISTING_FILE"):
                with open(os.environ["LISTING_FILE"], "w", encoding="utf-8") as fh:
                    fh.write(imsdata.LAST_HTML)
            return print(f"new scan {newest:%H:%M} (site shows {shown:%H:%M}) after {waited}s")
        if now - newest > timedelta(minutes=20):
            return print(f"radar seems off (newest scan {newest:%H:%M}); not waiting")
        if waited + STEP > MAX_WAIT:
            return print(f"no newer scan than {shown:%H:%M} after {waited}s; building anyway")
        time.sleep(STEP)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:   # never block the build
        print("wait skipped:", e, file=sys.stderr)
