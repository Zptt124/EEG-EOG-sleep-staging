"""Download ISRUC-Sleep subgroup I (5 standard files per subject) from the
official Google Drive mirror listed on https://sleeptight.isr.uc.pt/.

Only N.rec, N_1.txt, N_2.txt, N_1.xlsx, N_2.xlsx are fetched. Extra files that
exist in a few folders (identifiable copies / PDF reports) are skipped on purpose.

Files are fetched with curl from drive.usercontent.google.com (gdown gets
blocked after ~40 files). Each file is written to <name>.part and renamed only
after a non-HTML, non-empty response.

Usage:
  python download_isruc_I.py --listing list.json --out data/raw/ISRUC-Sleep-I
`list.json` comes from `gdown --json <folder url>` (entries with url and path).
"""
import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

STD = re.compile(r"^ISRUC-Sleep-I/(\d+)/(\1\.rec|\1_[12]\.txt|\1_[12]\.xlsx)$")
URL = "https://drive.usercontent.google.com/download?id={}&export=download&confirm=t"


def fetch(file_id, dst):
    part = dst.with_name(dst.name + ".part")
    r = subprocess.run(
        ["curl", "-sSL", "--fail", "--retry", "3", "--max-time", "1800",
         "-C", "-", "-o", str(part), "-w", "%{content_type}", URL.format(file_id)],
        capture_output=True, text=True)
    ctype = r.stdout.strip()
    if r.returncode != 0 or "text/html" in ctype or not part.exists() or part.stat().st_size == 0:
        if "text/html" in ctype:
            part.unlink(missing_ok=True)      # got an interstitial/error page, not data
        return False, f"rc={r.returncode} ctype={ctype} {r.stderr.strip()[-200:]}"
    part.rename(dst)
    return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--listing", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pause", type=float, default=1.0)
    args = ap.parse_args()

    out = Path(args.out)
    entries = []
    for e in json.load(open(args.listing)):
        m = STD.match(e["path"])
        if m:
            entries.append((int(m.group(1)), m.group(2), e["url"].split("id=")[1]))
    entries.sort()
    print(f"{len(entries)} standard files to fetch", flush=True)

    backoff = 60
    for i, (sid, name, fid) in enumerate(entries, 1):
        dst = out / str(sid) / name
        if dst.exists() and dst.stat().st_size > 0:
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        for p in dst.parent.glob(name + "*.part"):   # leftovers from the gdown run
            if p.name != name + ".part":
                p.unlink()
        while True:
            ok, msg = fetch(fid, dst)
            if ok:
                print(f"[{i}/{len(entries)}] ok {sid}/{name} {dst.stat().st_size}", flush=True)
                backoff = 60
                break
            print(f"[{i}/{len(entries)}] FAIL {sid}/{name}: {msg}; sleep {backoff}s", flush=True)
            time.sleep(backoff)
            backoff = min(backoff * 2, 1800)
        time.sleep(args.pause)
    print("DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
