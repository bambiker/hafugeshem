"""Wait (a little) for a radar scan newer than the one the live site shows, so a build publishes it at once.

Builds start every 5 minutes (cron-job.org, at minutes 0, 5, 10...). A scan named HH:M0 reaches the IMS data
site 1-6 minutes later (median ~2.5; raw_lag.py, Dec 2026), so without waiting it can sit there until the next
build. Here a build that is ready
checks the data site every 30 seconds, for at most MAX_WAIT, and goes on as soon as a newer scan is up.
It waits only when the next scan is due within that time, not when the radar is off (no scan in the last
20 minutes) or when it cannot tell what the site shows. It never fails the build: any error ends the wait.
"""
import json, os, sys, time, urllib.request
from datetime import datetime, timedelta
import imsdata

SITE = "https://bambiker.github.io/hafugeshem/data/nowcast.json"
MAX_WAIT = int(os.environ.get("MAX_WAIT", 180))   # seconds; a whole run then takes about 5 minutes
STEP = 30
EARLIEST = timedelta(minutes=1)   # a scan is hardly ever up sooner than this after the time in its name


def live_last():
    with urllib.request.urlopen(f"{SITE}?t={int(time.time())}", timeout=20) as r:
        meta = json.load(r)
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
