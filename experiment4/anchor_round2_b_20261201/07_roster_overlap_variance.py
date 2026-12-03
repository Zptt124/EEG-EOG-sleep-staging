"""Round two, B step 7: how much roster overlap could widen the interval (development QC evidence).

The 26 rosters share 45 new subjects (each in 4-5 rosters). If part of the between-roster spread
comes from the shared subjects, roster means are correlated and an interval that treats rosters
as independent is too narrow.

Model per (roster, new subject) pair: d = mu + s_subject + e_pair (one-way random effects,
unbalanced ANOVA with the n0 correction). For the grand mean of the 208 pairs,
  Var_true  = var_s * sum(n_i^2) / N^2 + var_e / N
  Var_indep = (var_s + var_e) / N                 (rosters / pairs treated as independent)
  width factor = sqrt(Var_true / Var_indep) = sqrt((var_s * sum(n_i^2)/N + var_e) / (var_s + var_e))
Upper bound (all variance from subjects): sqrt(sum(n_i^2)/N).

Caveat: d here is a within-night QC difference after single-block calibration, not the external
effect after global retraining; it is supporting evidence for the pre-registered 1.75x robust
interval, not a substitute for it.

Writes results/roster_overlap_variance.csv and prints the table.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b2_common import RESULTS  # noqa: E402

COMPARISONS = (("coverage", "random"), ("entropy", "random"), ("entropy", "coverage"))


def one_way(y, groups):
    g = y.groupby(groups)
    k, m = g.size(), g.mean()
    grand = y.mean()
    msw = ((y - groups.map(m)) ** 2).sum() / (len(y) - len(k))
    msb = (k * (m - grand) ** 2).sum() / (len(k) - 1)
    n0 = (len(y) - (k ** 2).sum() / len(y)) / (len(k) - 1)
    return max((msb - msw) / n0, 0.0), msw


def main():
    pp = pd.read_csv(RESULTS / "qc_per_pair.csv")
    use = pd.read_csv(RESULTS / "rosters.csv").subject_id.value_counts()
    n_pairs = int(use.sum())
    load = float((use ** 2).sum() / n_pairs)
    rows = []
    for pool in ("full", "far"):
        d = pp[pp.pool == pool]
        for scope in ("qc", "common"):
            for a, b in COMPARISONS:
                y = 100 * (d[f"f1_{scope}_{a}"] - d[f"f1_{scope}_{b}"])
                vs, ve = one_way(y.reset_index(drop=True), d.subject_id.reset_index(drop=True))
                ratio = (vs * load + ve) / (vs + ve)
                rows.append({"pool": pool, "scope": scope, "comparison": f"{a} - {b}",
                             "var_subject": vs, "var_residual": ve, "subject_share": vs / (vs + ve),
                             "variance_ratio": ratio, "width_factor": np.sqrt(ratio),
                             "width_factor_upper_bound": np.sqrt(load)})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "roster_overlap_variance.csv", index=False)
    print(f"pairs {n_pairs}, subjects {len(use)}, uses {sorted(use.unique())}, sum(n^2)/N = {load:.3f}, "
          f"upper bound x{np.sqrt(load):.2f}")
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()
