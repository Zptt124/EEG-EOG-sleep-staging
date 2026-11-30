"""Write B's deliverable tables from the provisional final run and the grid.

results/
  three_config_table.csv      per roster + overall: uncal / mean single block / best block / full
  per_person_by_roster.csv    debug-night results per (roster, person), with stage support
  per_person_summary.csv      the same averaged over rosters per person
  stage_recall_change.csv     per stage: recall change for blocks with vs without that stage, best, full
  strength_grid.csv           26-roster grid: gains and relative final-layer change per setting
  label_smoothing_check.csv   eps 0 / 0.1 / 0.2 at the provisional setting
  calibration_config(_provisional).json
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b_common import HERE, OUT, STAGES  # noqa: E402



def f1(cm):
    cm = np.asarray(cm, float).reshape(-1, 5, 5)
    tp = np.einsum("nii->ni", cm)
    den = cm.sum(2) + cm.sum(1)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0).mean(1) * 100


def recall(cm):
    cm = np.asarray(cm, float).reshape(-1, 5, 5)
    tp = np.einsum("nii->ni", cm)
    sup = cm.sum(2)
    return np.where(sup > 0, tp / np.maximum(sup, 1e-12), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--final", default="final_provisional")
    ap.add_argument("--grid", default="grid26")
    ap.add_argument("--grid-coarse", default="grid6")
    ap.add_argument("--eps-tags", nargs="+", default=["eps0", "final_provisional", "eps0.2"])
    ap.add_argument("--out", default="results/provisional")
    ap.add_argument("--compare", default="", help="tag of an alternative final run for a per-person comparison")
    ap.add_argument("--config-name", default="calibration_config_provisional.json")
    ap.add_argument("--status", default="PROVISIONAL - tuned on B's provisional debug nights/zones built from the plan text")
    args = ap.parse_args()
    FINAL = OUT / "calib" / args.final
    RES = HERE / args.out
    RES.mkdir(parents=True, exist_ok=True)
    nights = pd.read_pickle(FINAL / "nights.pkl")
    blocks = pd.read_pickle(FINAL / "blocks.pkl")

    # per (roster, person): pooled zone counts over that person's nights
    rows = []
    for (r, s), g in nights.groupby(["roster", "subject_id"]):
        cms = {k: np.sum(np.stack(g[f"cm_{k}"].to_numpy()), 0) for k in ("uncal", "mean_block", "best_block", "full")}
        row = {"roster": r, "subject_id": s, "nights": len(g), "zone_centres": int(cms["uncal"].sum()),
               **{f"support_{st}": int(np.asarray(cms["uncal"]).reshape(5, 5)[i].sum()) for i, st in enumerate(STAGES)},
               "legal_blocks": int(g.n_blocks.sum())}
        for k, cm in cms.items():
            row[f"f1_{k}"] = float(f1(cm)[0])
        for k in ("mean_block", "best_block", "full"):
            row[f"gain_{k}_pp"] = row[f"f1_{k}"] - row["f1_uncal"]
        rows.append(row)
    pp = pd.DataFrame(rows)
    pp.round(3).to_csv(RES / "per_person_by_roster.csv", index=False)
    cols = ["f1_uncal", "f1_mean_block", "f1_best_block", "f1_full",
            "gain_mean_block_pp", "gain_best_block_pp", "gain_full_pp"]
    ps = pp.groupby("subject_id").agg(rosters=("roster", "nunique"), nights=("nights", "first"),
                                      **{c: (c, "mean") for c in cols}).reset_index()
    ps.round(3).to_csv(RES / "per_person_summary.csv", index=False)

    # three-config table: per roster (persons averaged), then overall (rosters averaged)
    rt = pp.groupby("roster").agg(persons=("subject_id", "nunique"), **{c: (c, "mean") for c in cols}).reset_index()
    ov = rt[cols].mean().to_frame().T
    ov.insert(0, "persons", pp.subject_id.nunique())
    ov.insert(0, "roster", "overall (rosters equal weight)")
    sd = rt[cols].std().to_frame().T
    sd.insert(0, "persons", np.nan)
    sd.insert(0, "roster", "SD across rosters")
    pd.concat([rt, ov, sd]).round(3).to_csv(RES / "three_config_table.csv", index=False)

    # stage recall change: blocks with / without each stage (block-level, zone recall), best, full
    nkey = nights.set_index(["roster", "record_id"])
    r0 = recall(np.stack(nkey.loc[list(zip(blocks.roster, blocks.record_id)), "cm_uncal"].to_numpy()))
    rb = recall(np.stack(blocks.cm_after.to_numpy()))
    d = (rb - r0) * 100
    srows = []
    for i, st in enumerate(STAGES):
        has = blocks.present_stages.str.contains(str(i)).to_numpy()
        srows.append({"stage": st,
                      "blocks_with_stage": int(has.sum()), "recall_change_with_pp": float(np.nanmean(d[has, i])),
                      "blocks_without_stage": int((~has).sum()),
                      "recall_change_without_pp": float(np.nanmean(d[~has, i])),
                      "recall_change_best_block_pp": float(np.nanmean(
                          (recall(np.stack(nights.cm_best_block.to_numpy())) - recall(np.stack(nights.cm_uncal.to_numpy())))[:, i]) * 100),
                      "recall_change_full_pp": float(np.nanmean(
                          (recall(np.stack(nights.cm_full.to_numpy())) - recall(np.stack(nights.cm_uncal.to_numpy())))[:, i]) * 100)})
    pd.DataFrame(srows).round(3).to_csv(RES / "stage_recall_change.csv", index=False)

    g = pd.read_csv(OUT / "calib" / args.grid / "grid_summary.csv")
    g.to_csv(RES / "strength_grid.csv", index=False)
    if args.grid_coarse:
        g6 = pd.read_csv(OUT / "calib" / args.grid_coarse / "grid_summary.csv")
        g6.to_csv(RES / "strength_grid_6rosters_coarse.csv", index=False)
    eps = pd.concat([pd.read_csv(OUT / "calib" / t / "grid_summary.csv") for t in args.eps_tags])
    eps.to_csv(RES / "label_smoothing_check.csv", index=False)

    # negative-gain blocks by number of stages present in the block (night-level zone Macro-F1)
    blocks["n_stages"] = blocks.present_stages.str.len()
    ng = blocks.groupby("n_stages").agg(blocks=("gain", "size"), mean_gain_pp=("gain", lambda v: v.mean() * 100),
                                        negative_fraction=("gain", lambda v: (v < 0).mean())).reset_index()
    ng.loc[len(ng)] = ["all", len(blocks), blocks.gain.mean() * 100, (blocks.gain < 0).mean()]
    ng.round(4).to_csv(RES / "negative_gain_by_stage_count.csv", index=False)

    if args.compare:
        alt = pd.read_pickle(OUT / "calib" / args.compare / "nights.pkl")
        alt_rows = []
        for (r, s_), g in alt.groupby(["roster", "subject_id"]):
            cu = np.sum(np.stack(g["cm_uncal"].to_numpy()), 0)
            cmb = np.sum(np.stack(g["cm_mean_block"].to_numpy()), 0)
            cf = np.sum(np.stack(g["cm_full"].to_numpy()), 0)
            alt_rows.append({"roster": r, "subject_id": s_, "alt_gain_mean_block_pp": float(f1(cmb)[0] - f1(cu)[0]),
                             "alt_gain_full_pp": float(f1(cf)[0] - f1(cu)[0]), "alt_dW_block": float(g.dW_block_mean.mean())})
        cmp_ = pp.merge(pd.DataFrame(alt_rows), on=["roster", "subject_id"])
        cmp_["dW_block"] = cmp_.apply(lambda x: float(nights[(nights.roster == x.roster) & (nights.subject_id == x.subject_id)]
                                                      .dW_block_mean.mean()), axis=1)
        cmp_["diff_mean_block_pp"] = cmp_.gain_mean_block_pp - cmp_.alt_gain_mean_block_pp
        cmp_[["roster", "subject_id", "gain_mean_block_pp", "alt_gain_mean_block_pp", "diff_mean_block_pp",
              "gain_full_pp", "alt_gain_full_pp", "dW_block", "alt_dW_block"]].round(3).to_csv(
            RES / f"compare_vs_{args.compare}_by_roster.csv", index=False)
        cmp_.groupby("subject_id").agg(rosters=("roster", "size"), selected=("gain_mean_block_pp", "mean"),
                                       alternative=("alt_gain_mean_block_pp", "mean"),
                                       diff_mean=("diff_mean_block_pp", "mean"), diff_min=("diff_mean_block_pp", "min"),
                                       diff_max=("diff_mean_block_pp", "max"), dW_selected=("dW_block", "mean"),
                                       dW_alternative=("alt_dW_block", "mean")).round(3).to_csv(
            RES / f"compare_vs_{args.compare}_by_person.csv")

    cfg = json.loads((FINAL / "config.json").read_text())
    locked = {
        "status": args.status,
        "model": "K1 BiGRU (ContextHead) trained on the roster's 20 anchor blocks; proj + GRU frozen; "
                 "final Linear(128,5) = 645 parameters updated",
        "optimizer": "Adam(betas=(0.9, 0.999), eps=1e-8), new state for every trial block",
        "learning_rate": cfg["lr"][0], "steps": max(cfg["checkpoints"]), "label_smoothing": cfg["eps"],
        "replay_weight_alpha": cfg["alpha"][0], "penalty_lambda": cfg["lam"][0],
        "reductions": {"block_ce": "mean over the block's scorable centres (label smoothing applied)",
                       "replay_ce": "mean over the step's replay batch (no smoothing)",
                       "penalty": "sum of squared differences over all 645 parameters (weight and bias)"},
        "replay": "outputs/replay/replay_index.csv.gz: 16 centres per present anchor stage per step, "
                  "PCG64(20261130 + roster), steps 0-299 (first `steps` used)",
        "start_point": "w0 = the roster base model's final layer; every block restarts from w0",
        "model_mode": "eval (dropout off)",
        "source_run": cfg,
    }
    (RES / args.config_name).write_text(json.dumps(locked, indent=2, ensure_ascii=False))
    shutil.copy(OUT / "replay" / "replay_meta.json", RES / "replay_meta.json")
    print(pd.read_csv(RES / "three_config_table.csv").tail(2).to_string(index=False))
    print(pd.read_csv(RES / "stage_recall_change.csv").to_string(index=False))


if __name__ == "__main__":
    main()
