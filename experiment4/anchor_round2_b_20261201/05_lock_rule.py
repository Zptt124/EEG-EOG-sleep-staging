"""Round two, B step 5: lock the pseudo-label rule shared by arms B, D, E and materialise it.

Rule derivation (development QC only: new-subject nights of this roster set; no final
evaluation subject is involved). The three calibrated groups that become training arms
(random -> B, coverage -> D, entropy -> E) are pooled with equal weight so the rule does
not favour any arm; the uncalibrated group is not used.
  1. threshold tau = 0.90 on the max calibrated probability (fixed grid value, chosen as the
     point where the pooled non-N1 precision first exceeds 0.87 while keeping > 3 h/night)
  2. a class is pseudo-labelled only if its pooled QC precision at tau >= 0.70 (N1 fails at
     every tau <= 0.95)
  3. pseudo-label weight of class k = its pooled QC precision at tau (2 decimals); truth = 1
  4. reduction: weighted mean over each mini-batch, sum(w_i * CE_i) / sum(w_i), hard labels,
     no label smoothing on pseudo labels; segments drawn uniformly from anchors + truth
     blocks + accepted pseudo-labels
Permitted range: same night, nominal window, available centres (full physical K1 support)
outside the 60-epoch calibration block; truth is never read.

Outputs:
  results/pseudo_label_rule.json      locked rule + derivation numbers + hashes
  results/pseudo_rule_by_group.csv    per class and group at tau: QC precision, support, h/night
  results/pseudo_block_counts.csv.gz  per (roster, record, legal block): accepted count per class
  results/pseudo_centres_DE.csv.gz    per out-of-block centre for D (coverage) and E (entropy)
                                      blocks: 5-class prob, predicted class, confidence, accepted
  results/pseudo_overlap_check.json   truth-block vs pseudo-label centre intersection (must be 0)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b2_common import OUT, RESULTS, STAGES, file_sha256  # noqa: E402

TAU = 0.90
CLASS_FLOOR = 0.70
ARM_GROUPS = ("random", "coverage", "entropy")


def accept(prob, rule):
    """prob [...,5] float -> (pred, conf, accepted bool, weight)."""
    pred = prob.argmax(-1)
    conf = prob.max(-1)
    ok_class = np.isin(pred, rule["accepted_class_index"])
    acc = (conf >= rule["tau"]) & ok_class
    w = np.where(acc, np.asarray(rule["weight_by_class_index"])[pred], 0.0)
    return pred, conf, acc, w


def main():
    curves = pd.read_csv(RESULTS / "qc_pseudo_curves.csv.gz")
    c = curves[(curves.pool == "full") & curves.group.isin(ARM_GROUPS)]
    at = c[np.isclose(c.threshold, TAU)].groupby("class")[["qc_accepted", "qc_correct"]].sum()
    prec = (at.qc_correct / at.qc_accepted).reindex(STAGES)
    accepted = [s for s in STAGES if prec[s] >= CLASS_FLOOR]
    weights = {s: round(float(prec[s]), 2) if s in accepted else 0.0 for s in STAGES}
    max_n1 = float((c[c["class"] == "N1"].groupby("threshold")[["qc_correct", "qc_accepted"]].sum()
                    .pipe(lambda d: d.qc_correct / d.qc_accepted))[lambda s: s.index <= 0.95].max())
    rule = {"tau": TAU, "confidence": "max softmax probability of the individually calibrated model "
                                      "(B v02 single-block calibration on the arm's selected block)",
            "class_floor_precision": CLASS_FLOOR, "accepted_classes": accepted,
            "accepted_class_index": [STAGES.index(s) for s in accepted],
            "weight_by_class": weights, "weight_by_class_index": [weights[s] for s in STAGES],
            "truth_weight": 1.0,
            "reduction": "per mini-batch weighted mean sum(w_i*CE_i)/sum(w_i) over anchors (w=1), truth-block "
                         "centres (w=1) and accepted pseudo-labelled centres (w=class weight); hard labels; "
                         "no label smoothing on pseudo labels; segments sampled uniformly from the union",
            "permitted_range": "same night, nominal 9-h window, centres with full physical K1 feature support, "
                               "outside the 60-epoch calibration block; QC zones included; truth never read",
            "individual_calibration": "B v02: last Linear(128,5), Adam 3e-3, 200 steps, eps 0.1, alpha 1, "
                                      "lambda 0.1, round-one replay index; same for B, D, E",
            "derivation": {"pool": "full legal pool; groups random+coverage+entropy pooled with equal weight",
                           "precision_at_tau": prec.round(4).to_dict(),
                           "n1_max_precision_tau_le_0.95": round(max_n1, 4),
                           "qc_accepted_at_tau": at.qc_accepted.round(1).to_dict()},
            "quantity_match_trigger_proposal": (
                "run the quantity-matched control when the mean accepted-segment count per (roster, subject) of "
                "arm D differs from arm B (averaged over its random repeats) by more than 10% relative; "
                "C/D lock the final trigger with the statistics config")}
    # --- materialise
    keys = pd.read_csv(RESULTS / "selection_keys.csv")
    cand = pd.read_csv(RESULTS / "candidates.csv").set_index(["record_id", "block_id"])
    blk_rows, cen_rows = [], []
    overlap = {"blocks_checked": 0, "truth_pseudo_intersection": 0}
    for roster, kg in keys.groupby("roster"):
        z = np.load(OUT / "calib" / f"roster_{roster:02d}.npz")
        for k in kg.itertuples():
            rec = k.record_id
            ep = z[f"{rec}_epoch"]
            after = z[f"{rec}_after_prob"].astype(np.float32)
            bids = z[f"{rec}_block_id"]
            starts = np.array([cand.loc[(rec, b), "start_epoch"] for b in bids])
            inb = (ep[None] >= starts[:, None]) & (ep[None] < starts[:, None] + 60)
            pred, conf, acc, w = accept(after, rule)
            acc &= ~inb                                       # permitted range: outside the block
            overlap["blocks_checked"] += len(bids)
            overlap["truth_pseudo_intersection"] += int((acc & inb).sum())
            for i, b in enumerate(bids):
                cnt = np.bincount(pred[i][acc[i]], minlength=5)
                blk_rows.append({"roster": roster, "subject_id": k.subject_id, "record_id": rec, "block_id": int(b),
                                 "range_centres": int((~inb[i]).sum()),
                                 **{f"n_{s}": int(cnt[j]) for j, s in enumerate(STAGES)},
                                 "n_accepted": int(cnt.sum()), "accepted_h": cnt.sum() * 30 / 3600,
                                 "weight_sum": float(w[i][acc[i]].sum())})
            for arm, b in (("D_coverage", k.coverage_block), ("E_entropy", k.entropy_block)):
                i = int(np.flatnonzero(bids == b)[0])
                m = ~inb[i]
                cen_rows.append(pd.DataFrame({
                    "arm": arm, "roster": roster, "subject_id": k.subject_id, "record_id": rec, "block_id": int(b),
                    "epoch_index": ep[m], **{f"p_{s}": np.round(after[i][m][:, j], 4) for j, s in enumerate(STAGES)},
                    "pred": np.array(STAGES)[pred[i][m]], "confidence": np.round(conf[i][m], 4),
                    "accepted": acc[i][m], "weight": w[i][m] * acc[i][m]}))
    blk = pd.DataFrame(blk_rows)
    blk.to_csv(RESULTS / "pseudo_block_counts.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    pd.concat(cen_rows).to_csv(RESULTS / "pseudo_centres_DE.csv.gz", index=False,
                               compression={"method": "gzip", "mtime": 0})
    (RESULTS / "pseudo_overlap_check.json").write_text(json.dumps(overlap, indent=2))
    assert overlap["truth_pseudo_intersection"] == 0

    # per-group table at tau (all groups incl. uncal), using the locked class set
    fixed = curves[np.isclose(curves.threshold, TAU)]
    rows = []
    for (pool, g), d in fixed.groupby(["pool", "group"]):
        d = d.set_index("class").reindex(STAGES)
        for s in STAGES:
            rows.append({"pool": pool, "group": g, "class": s, "accepted_by_rule": s in accepted,
                         "qc_accepted": d.qc_accepted[s], "precision": d.qc_correct[s] / d.qc_accepted[s]
                         if d.qc_accepted[s] > 0 else np.nan, "accepted_h_per_night": d.accepted_h_per_night[s]})
        a = d.loc[accepted]
        rows.append({"pool": pool, "group": g, "class": "accepted classes", "accepted_by_rule": True,
                     "qc_accepted": a.qc_accepted.sum(), "precision": a.qc_correct.sum() / a.qc_accepted.sum(),
                     "accepted_h_per_night": a.accepted_h_per_night.sum()})
    tab = pd.DataFrame(rows)
    tab.to_csv(RESULTS / "pseudo_rule_by_group.csv", index=False)

    # expected quantity per arm under the rule (block counts; B = uniform expectation over legal blocks)
    sel = keys.set_index(["roster", "record_id"])
    blk_i = blk.set_index(["roster", "record_id", "block_id"])
    qB = blk.groupby(["roster", "record_id"]).n_accepted.mean()
    qD = pd.Series({ix: blk_i.loc[(*ix, sel.loc[ix, "coverage_block"]), "n_accepted"] for ix in sel.index})
    qE = pd.Series({ix: blk_i.loc[(*ix, sel.loc[ix, "entropy_block"]), "n_accepted"] for ix in sel.index})
    rule["expected_quantity_dev"] = {
        "mean_accepted_per_pair": {"B_random_expectation": float(qB.mean()), "D_coverage": float(qD.mean()),
                                   "E_entropy": float(qE.mean())},
        "D_vs_B_relative": float(qD.mean() / qB.mean() - 1)}
    rule["hashes"] = {f: file_sha256(RESULTS / f) for f in
                      ("qc_pseudo_curves.csv.gz", "selection_keys.csv", "candidates.csv", "pseudo_block_counts.csv.gz")}
    (RESULTS / "pseudo_label_rule.json").write_text(json.dumps(rule, indent=2, ensure_ascii=False))
    pd.set_option("display.width", 200)
    print(json.dumps(rule, indent=2, ensure_ascii=False))
    print(tab[tab.pool == "full"].round(3).to_string())


if __name__ == "__main__":
    main()
