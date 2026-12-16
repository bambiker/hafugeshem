"""Wait (a little) for a radar scan newer than the one the live site shows, so a build publishes it at once.

Builds start every 5 minutes, and a scan reaches the IMS data site 2-3 minutes after it is taken. Without
waiting, a scan that lands just after a build starts sits there until the next build, up to ~7 minutes.
Here a build that is ready checks the data site every 30 seconds, for at most MAX_WAIT, and goes on as soon
as a newer scan is up. It does not wait when the radar is off (no scan in the last 20 minutes) or when it
cannot tell what the site shows. It never fails the build: any error just ends the wait.
"""
import json, os, sys, time, urllib.request
from datetime import datetime, timedelta
import imsdata

SITE = "https://bambiker.github.io/hafugeshem/data/nowcast.json"
MAX_WAIT = int(os.environ.get("MAX_WAIT", 150))   # seconds; keeps a whole run under the 5-minute trigger
STEP = 30


def live_last():
    with urllib.request.urlopen(f"{SITE}?t={int(time.time())}", timeout=20) as r:
        meta = json.load(r)
    return max(datetime.fromisoformat(f["time"]) for f in meta["frames"])


def main():
    if not imsdata.configured():
        return print("no data-site login; not waiting")
    shown = live_last()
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
