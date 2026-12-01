"""D 小试验：合并两个版本的逐名单逐被试结果，按被试做 bootstrap（名单平均、固定）。探索性。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

out = Path(sys.argv[1])
df = pd.concat([pd.read_csv(Path(p) / "per_roster_subject.csv") for p in sys.argv[2:]], ignore_index=True)
cols = ["base", "before_same", "calib_random", "calib_cover", "calib_entropy", "calib_oracle"]
subj = df.groupby(["variant", "record"])[cols].mean()
r_, t_ = subj.loc["raw"], subj.loc["tma"]
rng = np.random.default_rng(2026120131)


def ci(diff):
    diff = np.asarray(diff)
    b = rng.integers(len(diff), size=(10000, len(diff)))
    return dict(mean_pp=round(float(diff.mean()), 2), ci95_pp=[round(float(x), 2) for x in np.percentile(diff[b].mean(1), [2.5, 97.5])],
                subjects_positive=f"{int((diff > 0).sum())}/{len(diff)}")


res = dict(stage="exploratory pilot on HMC original-50 (used by C on 11-30; not confirmatory)",
           rosters=sorted(int(x) for x in df.roster.unique()), subjects=int(len(r_)),
           means_macro_f1_pct={v: {c: round(float(subj.loc[v][c].mean()), 2) for c in cols} for v in ("raw", "tma")},
           contrasts={
               "TMA vs raw, uncalibrated (base)": ci(t_.base - r_.base),
               "raw: self-calibration (random block) vs uncalibrated, same mask": ci(r_.calib_random - r_.before_same),
               "TMA + self-calibration (random) vs raw uncalibrated, same mask": ci(t_.calib_random - r_.before_same),
               "TMA vs raw, both self-calibrated (random)": ci(t_.calib_random - r_.calib_random),
               "raw: coverage block vs random": ci(r_.calib_cover - r_.calib_random),
               "TMA: coverage block vs random": ci(t_.calib_cover - t_.calib_random),
               "raw: entropy block vs random": ci(r_.calib_entropy - r_.calib_random),
               "TMA: entropy block vs random": ci(t_.calib_entropy - t_.calib_random)},
           note="subject bootstrap 10,000 over HMC subjects; rosters averaged and fixed; exploratory only")
(out / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(res, indent=1, ensure_ascii=False))
