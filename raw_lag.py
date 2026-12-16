"""One-off: when do raw scans reach the data site, relative to the time in their name? (IIS listing times)"""
import html as _h, re, urllib.parse
from collections import Counter
from datetime import datetime, timedelta, timezone
import numpy as np
import imsdata

page = urllib.parse.unquote(_h.unescape(imsdata._curl(imsdata.RAW, timeout=90).decode("utf-8", "replace")))
rows = []
for m in re.finditer(r"(\d{1,2}/\d{1,2}/\d{4})\s+(\d{1,2}:\d{2})\s*(AM|PM)?\s+\d+\s+<A HREF=\"[^\"]*iltlv\.(\d{14})\.PPI", page, re.I):
    fmt = "%m/%d/%Y %I:%M %p" if m.group(3) else "%m/%d/%Y %H:%M"
    up = datetime.strptime(f"{m.group(1)} {m.group(2)}" + (f" {m.group(3)}" if m.group(3) else ""), fmt)
    name = datetime.strptime(m.group(4), "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc).astimezone(imsdata.IL).replace(tzinfo=None)
    rows.append((name, up))
print(len(rows), "files with upload times")
if rows:
    lag = np.array([(u - nm).total_seconds() / 60 for nm, u in rows])   # upload minute is truncated: +0..1 min
    print(f"upload minus exact name time (min): median {np.median(lag):.1f}, 10-90% {np.percentile(lag,10):.1f}..{np.percentile(lag,90):.1f}")
    print("seconds in the name:", Counter(nm.second for nm, _ in rows).most_common(8))
    print("name minute mod 5:", Counter(nm.minute % 5 for nm, _ in rows).most_common())
    print("upload minute mod 5:", Counter(u.minute % 5 for _, u in rows).most_common())
    print("last 12:")
    for nm, u in sorted(rows)[-12:]:
        print(f"  {nm:%m-%d %H:%M:%S} -> {u:%H:%M}")
else:
    print(re.sub(r"\s+", " ", page[:800]))
