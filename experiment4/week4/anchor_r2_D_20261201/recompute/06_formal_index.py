"""D：把 C 正式归档的模型键整理成复算用的索引（roster, arm, repeat, seed, model, file）。
量匹配：matched_pairs.csv 给出每个 (名单, 重复) 的 matched_B / matched_D 任务名；matched_D 为 'D' 时沿用原 D 模型。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(sys.argv[1])
out = Path(sys.argv[2])
mp = pd.read_csv(root / "matched_pairs.csv")
rows = []
for f in sorted((root / "predictions").glob("roster_*.npz")):
    r = int(f.stem.split("_")[1])
    keys = set(np.load(f, allow_pickle=False).files)
    for s in range(10):
        for k in range(10):
            for arm in "AB":
                rows.append((r, arm, k, s, f"r{r:02d}_{arm}{k}_{s}", f.name))
        for arm in "CDE":
            rows.append((r, arm, -1, s, f"r{r:02d}_{arm}_{s}", f.name))
    for m in mp[mp.roster == r].itertuples():
        for s in range(10):
            rows.append((r, "matched_B", m.repeat, s, f"r{r:02d}_{m.matched_B}_{s}", f.name))
            rows.append((r, "matched_D", m.repeat, s, f"r{r:02d}_{m.matched_D}_{s}", f.name))
    miss = [x[4] for x in rows if x[0] == r and x[4] not in keys]
    if miss:
        print(f"ERROR: roster {r} missing {len(miss)} keys e.g. {miss[:3]}")
        sys.exit(1)
d = pd.DataFrame(rows, columns=["roster", "arm", "repeat", "seed", "model", "file"])
d.to_csv(out, index=False)
print(d.groupby("arm").size().to_dict(), "unique model keys", d.model.nunique(), "rows", len(d))
