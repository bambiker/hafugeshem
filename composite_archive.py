"""Keep the IMS composite radar (radars + rain gauges, 10-minute PNGs) of rainy times, which leaves the data site
after about a month. One zip per day (Israel local date), uploaded by the workflow as an asset of the GitHub
release "composite" (outside the git history, so the repo stays small).

A composite is kept when the radar archive has a frame within 10 minutes of it (the archive keeps the radar
around rain only), so dry days add nothing.

  python composite_archive.py --frames frames.txt --have assets.txt --out zips [--days 2]
    frames.txt: archive paths YYYY/MM/DD/HHMM.png; assets.txt: names of the zips already uploaded
    --days N: only the last N full days (the daily run); 0 = every day still on the data site (backfill)
"""
import argparse, os, time, zipfile
from datetime import datetime, timedelta
import imsdata
import compare_composite as cc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True); ap.add_argument("--have", required=True)
    ap.add_argument("--out", default="zips"); ap.add_argument("--days", type=int, default=2)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    frames = set()
    for line in open(args.frames):
        p = line.strip()
        if p.count("/") == 3 and p.endswith(".png"):
            y, m, d, hm = p[:-4].split("/")
            try:
                frames.add(datetime(int(y), int(m), int(d), int(hm[:2]), int(hm[2:])))
            except ValueError:
                pass
    have = {l.strip() for l in open(args.have)} if os.path.exists(args.have) else set()
    comps, _, _ = cc.comp_listing()
    today = datetime.now(imsdata.IL).replace(tzinfo=None).date()
    days = sorted({c.date() for c in comps if c.date() < today})
    if args.days:
        days = days[-args.days:]
    t0 = time.time(); total = 0
    for day in days:
        name = f"composite-{day:%Y-%m-%d}.zip"
        if name in have:
            continue
        keep = [c for c in sorted(comps) if c.date() == day
                and any(c + timedelta(minutes=k) in frames for k in range(-10, 11, 5))]
        if not keep:
            print(f"{day}: no rain in the archive", flush=True); continue
        zp = os.path.join(args.out, name); n = 0
        with zipfile.ZipFile(zp + ".part", "w", zipfile.ZIP_STORED) as z:  # renamed when whole          # PNGs are compressed already
            for c in keep:
                try:
                    z.writestr(comps[c], imsdata._curl(cc.COMP + comps[c], timeout=60)); n += 1
                except Exception as e:
                    print(f"  {comps[c]} failed: {str(e)[-80:]}", flush=True)
                time.sleep(0.3)                                          # gently: the live site uses the same server
        os.replace(zp + ".part", zp)
        total += os.path.getsize(zp)
        print(f"{day}: {n} of {len([c for c in comps if c.date() == day])} composites, "
              f"{os.path.getsize(zp) / 1e6:.1f} MB ({time.time() - t0:.0f}s)", flush=True)
    print(f"done: {total / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
