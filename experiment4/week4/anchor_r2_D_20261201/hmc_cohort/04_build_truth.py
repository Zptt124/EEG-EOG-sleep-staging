"""D：HMC 独立队列真值文件（D 保管，模型冻结后评分用，不交给 C）。
每条记录一个 int8 数组，下标 = 物理 30 秒段号，值 0..4 = W/N1/N2/N3/REM，-1 = 未评分。
与 02_hmc_audit.py 用同一套注释规则，并核对窗口内段数与交给 C 的评分掩码一致。"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

STAGES = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3, "Sleep stage R": 4}


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def main():
    import mne
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--cohort", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    co = pd.read_csv(a.cohort)
    arrays, check = {}, []
    for r in co.itertuples():
        raw = mne.io.read_raw_edf(Path(a.raw) / f"{r.record_id}.edf", verbose="ERROR", preload=False)
        n = raw.n_times // (256 * 30)
        ann = mne.read_annotations(Path(a.raw) / f"{r.record_id}_sleepscoring.edf")
        y = np.full(n, -1, np.int8)
        for start, dur, desc in zip(ann.onset, ann.duration, ann.description):
            if desc in STAGES:
                f0, c = int(round(start / 30)), int(round(dur / 30))
                y[f0:f0 + c] = STAGES[desc]
        w = y[r.start_epoch:r.stop_epoch]
        if (w < 0).any() or len(w) != r.n_scoring_epochs:
            fail(f"{r.record_id}: window truth does not match cohort mask")
        arrays[r.record_id] = y
        check.append(dict(record=r.record_id, epochs=n, window=len(w)))
    np.savez_compressed(a.out, **arrays)
    h = hashlib.sha256(Path(a.out).read_bytes()).hexdigest()
    print(json.dumps(dict(records=len(arrays), window_epochs=int(sum(c["window"] for c in check)), sha256=h)), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
