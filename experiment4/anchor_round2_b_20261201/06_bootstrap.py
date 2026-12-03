"""Round two, B step 6: subject-bootstrap intervals for the QC group differences (development only).

Unit: new subject (all rosters it appears in are kept together). Per draw, subjects are resampled
with replacement; the statistic is the mean over resampled subjects of that subject's mean
(over its rosters) per-pair difference. 10,000 draws, PCG64(SeedSequence([20261201, 6])).
Writes results/qc_bootstrap.csv.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b2_common import RESULTS, rng_for  # noqa: E402

pp = pd.read_csv(RESULTS / "qc_per_pair.csv")
rows = []
g = rng_for(6)
for pool in ("full", "far"):
    for scope in ("qc", "common"):
        d = pp[pp.pool == pool]
        for a, b in (("coverage", "random"), ("random", "uncal"), ("coverage", "uncal"), ("entropy", "random"),
                     ("entropy", "coverage")):
            s = (100 * (d[f"f1_{scope}_{a}"] - d[f"f1_{scope}_{b}"])).groupby(d.subject_id).mean().to_numpy()
            idx = g.integers(len(s), size=(10000, len(s)))
            bs = s[idx].mean(1)
            rows.append({"pool": pool, "scope": scope, "comparison": f"{a} - {b}", "subjects": len(s),
                         "mean_pp": s.mean(), "ci95_lo": np.percentile(bs, 2.5), "ci95_hi": np.percentile(bs, 97.5),
                         "subjects_positive": int((s > 0).sum())})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / "qc_bootstrap.csv", index=False)
print(out.round(2).to_string())
