from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import random
import urllib.request

out = Path(__file__).resolve().parent
source = "https://physionet.org/files/hmc-sleep-staging/1.1/"
seed = 2026113011
with urllib.request.urlopen(source+"RECORDS", timeout=45) as response:
    files = response.read().decode().splitlines()
records = sorted(p for p in files if p.endswith(".edf") and "_sleepscoring" not in p)
assert len(records) >= 145, len(records)
chosen = sorted(random.Random(seed).sample(records,50))
spec = {"source":source,"seed":seed,"records":chosen,"eeg":"F4-M1","eog":"E1-M2 minus E2-M2","margin_pp":1}
cfg = out/"hmc_sample.json"
if cfg.exists():
    assert json.loads(cfg.read_bytes()) == spec
else:
    cfg.write_text(json.dumps(spec,indent=2))
print(f"Frozen {len(chosen)} HMC records", flush=True)
raw = out/"raw"
raw.mkdir(exist_ok=True)

def fetch(relative):
    import shutil
    import time
    dest = raw/Path(relative).name
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        for attempt in range(5):
            try:
                with urllib.request.urlopen(source+relative,timeout=60) as r, tmp.open("wb") as f:
                    shutil.copyfileobj(r,f,1024*1024)
                    assert int(r.headers["Content-Length"]) == f.tell()
                tmp.replace(dest)
                break
            except (OSError, AssertionError):
                if attempt == 4:
                    raise
                time.sleep(2)
    print(dest.name, dest.stat().st_size, flush=True)

with ThreadPoolExecutor(max_workers=5) as pool:
    list(pool.map(fetch,[p for record in chosen for p in (record,record.removesuffix(".edf")+"_sleepscoring.edf")]))
print("Download complete", flush=True)
