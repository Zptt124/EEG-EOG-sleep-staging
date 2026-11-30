from pathlib import Path
import json
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
for _ in range(180):
    for stage in ("download","freeze"):
        error = (root/(stage+".stderr.log")).read_text(errors="replace")
        if "Traceback (most recent call last):" in error:
            raise RuntimeError(f"{stage} failed; see {stage}.stderr.log")
    sample = root/"hmc_sample.json"
    if sample.exists() and (root/"frozen_heads.json").exists():
        records = json.loads(sample.read_bytes())["records"]
        if all((root/"raw"/(Path(p).stem+s)).is_file() for p in records
               for s in (".edf","_sleepscoring.edf")):
            subprocess.run([sys.executable,str(root/"confirm.py"),"score"],check=True)
            break
    time.sleep(20)
else:
    raise TimeoutError("HMC download or source fitting did not finish within one hour")
