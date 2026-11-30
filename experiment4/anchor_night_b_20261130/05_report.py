"""Summarise calibration runs: per-person pooled gains, strength, stage recall.

Per (roster, subject, config): confusion counts on the reserved zones are summed
over that subject's debug nights, then five-class Macro-F1 (zero-denominator
class -> 0) is computed for uncal / mean single block (expected counts over the
night's legal blocks) / post-hoc best block / full legal labels. Gains are in
percentage points. Person results are averaged within roster, then rosters are
averaged with equal weight.

Usage: python 05_report.py --tag grid6 [--select]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_common import OUT, STAGES  # noqa: E402

KEYS = ["lr", "alpha", "lam", "eps", "steps"]
CMS = {"uncal": "cm_uncal", "mean_block": "cm_mean_block", "best_block": "cm_best_block", "full": "cm_full"}


def f1(cm):
    cm = np.asarray(cm, float).reshape(-1, 5, 5)
    tp = np.einsum("nii->ni", cm)
    den = cm.sum(2) + cm.sum(1)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0).mean(1)


def recall(cm):
    cm = np.asarray(cm, float).reshape(-1, 5, 5)
    tp = np.einsum("nii->ni", cm)
    sup = cm.sum(2)
    return np.where(sup > 0, tp / np.maximum(sup, 1e-12), np.nan)


def per_person(n):
    g = n.groupby(KEYS + ["roster", "subject_id"])
    agg = g.agg(nights=("record_id", "size"), dW_block=("dW_block_mean", "mean"), dW_full=("dW_full", "mean"),
                W0=("W0_norm", "first"), rec_abs=("recall_change_absent_mean", "mean"),
                rec_pres=("recall_change_present_mean", "mean")).reset_index()
    for name, col in CMS.items():
        s = g[col].apply(lambda v: np.sum(np.stack(v.to_numpy()), 0)).reset_index(drop=True)
        cm = np.stack(s.to_numpy())
        agg[f"f1_{name}"] = f1(cm) * 100
        agg[f"cm_{name}"] = list(cm)
    for name in ("mean_block", "best_block", "full"):
        agg[f"gain_{name}"] = agg[f"f1_{name}"] - agg["f1_uncal"]
    return agg


def summarise(pp):
    r = pp.groupby(KEYS + ["roster"]).agg(
        f1_uncal=("f1_uncal", "mean"), gain_mean_block=("gain_mean_block", "mean"),
        gain_best_block=("gain_best_block", "mean"), gain_full=("gain_full", "mean"),
        dW_block=("dW_block", "mean"), dW_full=("dW_full", "mean"), W0=("W0", "first"),
        rec_abs=("rec_abs", "mean"), rec_pres=("rec_pres", "mean"),
        persons=("subject_id", "nunique"),
        frac_persons_mean_block_pos=("gain_mean_block", lambda v: (v > 0).mean())).reset_index()
    s = r.groupby(KEYS).agg(
        rosters=("roster", "nunique"), f1_uncal=("f1_uncal", "mean"),
        gain_mean_block=("gain_mean_block", "mean"), gain_mean_block_sd_roster=("gain_mean_block", "std"),
        gain_best_block=("gain_best_block", "mean"), gain_full=("gain_full", "mean"),
        rel_dW_block=("dW_block", lambda v: float(np.mean(v / r.loc[v.index, "W0"]))),
        rel_dW_full=("dW_full", lambda v: float(np.mean(v / r.loc[v.index, "W0"]))),
        recall_absent=("rec_abs", "mean"), recall_present=("rec_pres", "mean"),
        frac_persons_pos=("frac_persons_mean_block_pos", "mean")).reset_index()
    return s


def stage_recall(pp):
    rows = []
    for name in ("mean_block", "best_block", "full"):
        d = recall(np.stack(pp[f"cm_{name}"].to_numpy())) - recall(np.stack(pp["cm_uncal"].to_numpy()))
        for k, st in enumerate(STAGES):
            rows.append({"config": name, "stage": st, "recall_change_pp": float(np.nanmean(d[:, k]) * 100)})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    d = OUT / "calib" / args.tag
    n = pd.read_pickle(d / "nights.pkl")
    pp = per_person(n)
    s = summarise(pp)
    s.round(4).to_csv(d / "grid_summary.csv", index=False)
    pp.drop(columns=[c for c in pp.columns if c.startswith("cm_")]).round(4).to_csv(d / "per_person.csv", index=False)
    print(s.sort_values("gain_mean_block", ascending=False).head(15).round(3).to_string(index=False))
    best = s.sort_values("gain_mean_block", ascending=False).iloc[0]
    sel = pp
    for k in KEYS:
        sel = sel[sel[k] == best[k]]
    sr = stage_recall(sel)
    sr.round(3).to_csv(d / "stage_recall_best.csv", index=False)
    (d / "best_by_mean_block.json").write_text(json.dumps({k: float(best[k]) for k in KEYS}, indent=2))
    print("\nstage recall change at top config (pp):\n", sr.pivot(index="stage", columns="config",
                                                                  values="recall_change_pp").round(2))


if __name__ == "__main__":
    main()
