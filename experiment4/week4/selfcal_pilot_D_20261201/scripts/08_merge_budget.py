"""合并 07_budget_shape.py 的分进程输出，重算汇总（与 07 相同的统计口径）。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
parts = [Path(p) for p in sys.argv[2:]]
out.mkdir(parents=True, exist_ok=True)
ab = pd.concat([pd.read_csv(p / "absolute.csv") for p in parts], ignore_index=True)
pr = pd.concat([pd.read_csv(p / "pairs.csv") for p in parts], ignore_index=True)
lc = pd.concat([pd.read_csv(p / "label_counts.csv") for p in parts], ignore_index=True)
for n, d in (("absolute", ab), ("pairs", pr), ("label_counts", lc)):
    d.to_csv(out / f"{n}.csv", index=False)
rng = np.random.default_rng(2026120161)


def two_level(df):
    A = df.pivot_table(index="roster", columns="record", values="diff").values
    R, N = A.shape
    subj = np.nanmean(A, 0)
    b = rng.integers(N, size=(10000, N))
    one = np.percentile(subj[b].mean(1), [2.5, 97.5])
    ir = rng.integers(R, size=(10000, R))
    two = np.percentile([np.nanmean(A[ir[k]][:, b[k]]) for k in range(10000)], [2.5, 97.5])
    per = np.nanmean(A, 1)
    return dict(mean=round(float(np.nanmean(subj)), 2), subject_ci95=[round(float(x), 2) for x in one],
                two_level_ci95=[round(float(x), 2) for x in two], subjects_positive=f"{int((subj > 0).sum())}/{N}",
                per_roster_range=[round(float(per.min()), 2), round(float(per.max()), 2)],
                rosters_positive=f"{int((per > 0).sum())}/{R}", scorable_subjects=int(np.isfinite(subj).sum()))


summ = dict(stage="exploratory, HMC-50 raw, 8 rosters", absolute={}, pairs={})
a = ab.groupby("record").mean(numeric_only=True)
for arm in ("D0", "D1", "D2", "D3"):
    summ["absolute"][arm] = dict(after=round(float(a[f"{arm}_after"].mean()), 2), before_same_mask=round(float(a[f"{arm}_before"].mean()), 2))
for (pair, dmin), g in pr.groupby(["pair", "delta_min"]):
    s = two_level(g)
    s.update(diff_present=round(float(g.groupby("record").diff_present.mean().mean()), 2), mask_median=float(g.mask_median.median()),
             empty_rate=round(float(g.empty_rate.mean()), 3), missing_class_rate=round(float(g.missing_class_rate.mean()), 3))
    summ["pairs"].setdefault(pair, {})[f"delta_{dmin}min"] = s
summ["label_counts_mean"] = lc.groupby("arm")[["W", "N1", "N2", "N3", "REM"]].mean().round(1).to_dict(orient="index")
(out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
print(json.dumps(summ, indent=1, ensure_ascii=False))
