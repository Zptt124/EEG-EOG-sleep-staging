"""D（12-08）：回放夜 YASA 概率 v02 = v01 每个 npz 加 y（K1 index 的 y_true，不在 index 里的段为 -1）。

用于自然源分布拟合（BCTS、C、pi_s）。proba / pred / valid / lo 与 v01 逐字节相同。
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROSTERS = (1, 5, 9, 13, 17, 21, 26, 30)


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    raise SystemExit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v01-dir", required=True)
    ap.add_argument("--index", required=True, help="K1 index.csv (record_id, epoch_index, y_true)")
    ap.add_argument("--replay-index", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(a.index, usecols=["record_id", "epoch_index", "y_true"])
    files = sorted(Path(a.v01_dir).glob("*.npz"))
    ys, n_lab = {}, 0
    for f in files:
        with np.load(f) as q:
            arr = {k: q[k] for k in q.files}
        lo, n = int(arr["lo"]), len(arr["proba"])
        y = np.full(n, -1, np.int64)
        g = idx[idx.record_id == f.stem]
        if g.empty:
            fail(f"{f.stem} not in index")
        pos = g.epoch_index.to_numpy() - lo
        if pos.min() < 0 or pos.max() >= n:
            fail(f"{f.stem}: index epochs outside YASA span")
        y[pos] = g.y_true.to_numpy()
        ys[f.stem] = (lo, y)
        n_lab += int(((y >= 0) & arr["valid"]).sum())
        np.savez(out / f.name, **arr, y=y)
    rp = pd.read_csv(a.replay_index)
    rp = rp[rp.roster.isin(ROSTERS) & (rp.step < 200)]
    got = np.array([ys[r][1][e - ys[r][0]] for r, e in zip(rp.record_id, rp.epoch_index)])
    if not np.array_equal(got, rp.stage.to_numpy()):
        fail("y disagrees with replay_index stage")
    rec = dict(nights=len(files), labelled_valid_epochs=n_lab, replay_rows_checked=len(rp))
    (out / "receipt_v02.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
