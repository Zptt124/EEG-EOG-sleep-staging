"""Round two, B step 4: three-group development QC of same-night pseudo-labels.

Groups, on the same night and the same QC centres:
  uncal     base model (before individual calibration)
  random    uniform random legal block: exact expectation over the night's legal pool
  coverage  highest-coverage block (02_select.py)
  entropy   highest mean base-model entropy block (E arm, interpretive)
Pools: full legal pool, and the distance-reduced pool (legal, >= 30 min from every QC zone);
in the reduced pool both rules re-select inside the same pool.

Scopes:
  qc       the night's QC scoring centres (zone centres that are available and truth-scorable).
           Every legal block's K1 inputs miss them, so they are out-of-block for every group.
  common   truth-scorable available window centres outside BOTH the coverage block and the
           random block (per random block, then averaged), i.e. the same centres for all groups.

Pseudo-label quality (per predicted class): a centre is accepted at threshold t when its
max calibrated probability >= t. On the qc scope we count accepted centres (support) and
correct ones (precision = correct / accepted; "n/e" when nothing is accepted). Acceptance
duration is counted over the permitted pseudo-label range: available window centres of the
same night outside the calibration block, irrespective of truth (30 s each).
Random-block counts are expectations over the pool; precision is the ratio of the pooled
expected counts. Units are (roster, new subject) pairs, pooled with equal weight.

Writes results/qc_*.csv and results/qc_summary.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b2_common import DIST_MIN, OUT, RESULTS, STAGES  # noqa: E402

FIXED_T = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
FINE_T = np.round(np.arange(0.30, 0.9951, 0.005), 3)
TARGET_P = (0.80, 0.85, 0.90, 0.95)
GROUPS = ("uncal", "random", "coverage", "entropy")


def macro_f1(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(-1) + cm.sum(-2)
    return np.where(den > 0, 2 * tp / np.maximum(den, 1e-12), 0).mean(-1)


def cm_of(pred, truth, w):
    """pred [..., N], truth [N], w [..., N] weights -> [..., 5, 5]."""
    idx = truth.clip(0) * 5 + pred
    out = np.zeros(pred.shape[:-1] + (25,))
    flat_idx = idx.reshape(-1, idx.shape[-1])
    flat_w = np.broadcast_to(w, idx.shape).reshape(-1, idx.shape[-1])
    o = out.reshape(-1, 25)
    for i in range(len(flat_idx)):
        o[i] = np.bincount(flat_idx[i], weights=flat_w[i], minlength=25)
    return out.reshape(pred.shape[:-1] + (5, 5))


def accept_counts(prob, truth, score_mask, range_mask, thresholds):
    """prob [B,N,5]. Returns acc[B,T,5], tp[B,T,5] on score_mask, hrs[B,T,5] on range_mask."""
    conf = prob.max(-1)
    pred = prob.argmax(-1)
    T = len(thresholds)
    acc = np.zeros((prob.shape[0], T, 5))
    tp = np.zeros_like(acc)
    rng = np.zeros_like(acc)
    correct = pred == truth[None]
    for j, t in enumerate(thresholds):
        a = conf >= t
        for k in range(5):
            ak = a & (pred == k)
            acc[:, j, k] = (ak & score_mask).sum(-1)
            tp[:, j, k] = (ak & score_mask & correct).sum(-1)
            rng[:, j, k] = (ak & range_mask).sum(-1)
    return acc, tp, rng * 30 / 3600


def main():
    keys = pd.read_csv(RESULTS / "selection_keys.csv")
    qcm = pd.read_csv(RESULTS / "qc_masks.csv")
    qcm = qcm[qcm.qc_scoring]
    qc_set = qcm.groupby("record_id").epoch_index.apply(set).to_dict()
    cand = pd.read_csv(RESULTS / "candidates.csv").set_index(["record_id", "block_id"])
    thr = np.concatenate([FIXED_T, FINE_T])
    units = []          # one dict per (pool, roster, subject)
    overlap_checks = 0
    for roster, kg in keys.groupby("roster"):
        z = np.load(OUT / "calib" / f"roster_{roster:02d}.npz")
        for k in kg.itertuples():
            rec = k.record_id
            ep, truth = z[f"{rec}_epoch"], z[f"{rec}_truth"].astype(int)
            before = z[f"{rec}_before_prob"][None].astype(np.float32)
            after = z[f"{rec}_after_prob"].astype(np.float32)
            bids = z[f"{rec}_block_id"]
            starts = np.array([cand.loc[(rec, b), "start_epoch"] for b in bids])
            gaps = np.array([cand.loc[(rec, b), "gap_to_qc_epochs"] for b in bids])
            inb = (ep[None] >= starts[:, None]) & (ep[None] < starts[:, None] + 60)       # [B,N]
            qc = np.isin(ep, list(qc_set[rec]))
            assert not (inb & qc[None]).any()            # QC centres never inside a legal block
            sc = truth >= 0
            for pool in ("full", "far"):
                sel = np.ones(len(bids), bool) if pool == "full" else gaps >= DIST_MIN
                if not sel.any():
                    continue
                cb = k.coverage_block if pool == "full" else k.coverage_block_far
                eb = k.entropy_block if pool == "full" else k.entropy_block_far
                ic, ie = int(np.flatnonzero(bids == cb)[0]), int(np.flatnonzero(bids == eb)[0])
                ir = np.flatnonzero(sel)
                # pseudo-label range = available window centres outside the calibration block
                rng_mask = {"uncal": np.ones((1, len(ep)), bool), "random": ~inb[ir],
                            "coverage": ~inb[[ic]], "entropy": ~inb[[ie]]}
                probs = {"uncal": before, "random": after[ir], "coverage": after[[ic]], "entropy": after[[ie]]}
                overlap_checks += int(sum(m.sum() for m in rng_mask.values()))
                assert not (inb[[ic]] & rng_mask["coverage"]).any() and not (inb[ir] & rng_mask["random"]).any()
                u = {"pool": pool, "roster": roster, "subject_id": k.subject_id, "record_id": rec,
                     "n_pool": int(sel.sum()), "n_qc": int(qc.sum())}
                # common scope: outside coverage block and the random block b (per b)
                common = sc[None] & ~inb[ir] & ~inb[[ic]]                                  # [R,N]
                for g in GROUPS:
                    p = probs[g]
                    pred = p.argmax(-1)
                    cmq = cm_of(pred, truth, qc[None] & np.ones_like(pred, bool)).mean(0)
                    if g == "random":
                        cmc = cm_of(pred, truth, common).mean(0)
                    else:
                        cmc = cm_of(np.broadcast_to(pred, common.shape), truth, common).mean(0)
                    acc, tp, hrs = accept_counts(p, truth, qc[None], rng_mask[g], thr)
                    u[g] = {"cm_qc": cmq, "cm_common": cmc, "acc": acc.mean(0), "tp": tp.mean(0),
                            "hrs": hrs.mean(0), "range_h": rng_mask[g].sum(-1).mean() * 30 / 3600}
                if pool == "full":
                    u["neg_qc_random"] = float((macro_f1(cm_of(after[ir].argmax(-1), truth,
                                                               np.broadcast_to(qc, (len(ir), len(ep)))))
                                                < macro_f1(u["uncal"]["cm_qc"])).mean())
                units.append(u)
        print("roster", roster, flush=True)

    rows_f1, rows_fixed, rows_match, retained = [], [], [], {}
    for pool in ("full", "far"):
        us = [u for u in units if u["pool"] == pool]
        retained[pool] = {"pairs": len(us), "subjects": len({u["subject_id"] for u in us}),
                          "nights": len({u["record_id"] for u in us}),
                          "rosters": len({u["roster"] for u in us}),
                          "candidates_per_pair_mean": float(np.mean([u["n_pool"] for u in us])),
                          "candidates_unique": None}
        for scope in ("qc", "common"):
            f1 = {g: np.array([macro_f1(u[g][f"cm_{scope}"]) for u in us]) for g in GROUPS}
            ros = np.array([u["roster"] for u in us])
            for g in GROUPS:
                per_roster = pd.Series(f1[g]).groupby(ros).mean()
                d = pd.Series(f1[g] - f1["uncal"]).groupby(ros).mean()
                rows_f1.append({"pool": pool, "scope": scope, "group": g, "macro_f1": 100 * per_roster.mean(),
                                "gain_vs_uncal_pp": 100 * d.mean(), "roster_sd_pp": 100 * per_roster.std(),
                                "n_pairs": len(us)})
            dcr = pd.Series(f1["coverage"] - f1["random"]).groupby(ros).mean()
            rows_f1.append({"pool": pool, "scope": scope, "group": "coverage_minus_random",
                            "macro_f1": np.nan, "gain_vs_uncal_pp": 100 * dcr.mean(),
                            "roster_sd_pp": 100 * dcr.std(), "n_pairs": len(us)})
        for g in GROUPS:
            acc = sum(u[g]["acc"] for u in us)
            tp = sum(u[g]["tp"] for u in us)
            hrs = sum(u[g]["hrs"] for u in us) / len(us)                  # per new-subject night
            rng_h = np.mean([u[g]["range_h"] for u in us])
            nT = len(FIXED_T)
            for j, t in enumerate(FIXED_T):
                for k in range(6):
                    a = acc[j].sum() if k == 5 else acc[j, k]
                    c = tp[j].sum() if k == 5 else tp[j, k]
                    h = hrs[j].sum() if k == 5 else hrs[j, k]
                    rows_fixed.append({"pool": pool, "group": g, "threshold": t,
                                       "class": "all" if k == 5 else STAGES[k],
                                       "qc_accepted": a, "qc_correct": c,
                                       "precision": c / a if a > 0 else np.nan,
                                       "accepted_h_per_night": h, "range_h_per_night": rng_h})
            for k in range(6):
                a = acc[nT:].sum(-1) if k == 5 else acc[nT:, k]
                c = tp[nT:].sum(-1) if k == 5 else tp[nT:, k]
                h = hrs[nT:].sum(-1) if k == 5 else hrs[nT:, k]
                prec = np.where(a > 0, c / np.maximum(a, 1e-12), np.nan)
                for p in TARGET_P:
                    ok = np.flatnonzero(prec >= p)
                    j = ok[0] if len(ok) else None
                    rows_match.append({"pool": pool, "group": g, "class": "all" if k == 5 else STAGES[k],
                                       "target_precision": p,
                                       "threshold": FINE_T[j] if j is not None else np.nan,
                                       "precision": prec[j] if j is not None else np.nan,
                                       "accepted_h_per_night": h[j] if j is not None else 0.0,
                                       "reachable": j is not None})
    f1 = pd.DataFrame(rows_f1)
    fixed = pd.DataFrame(rows_fixed)
    match = pd.DataFrame(rows_match)
    f1.to_csv(RESULTS / "qc_macro_f1.csv", index=False)
    fixed.to_csv(RESULTS / "qc_pseudo_fixed_threshold.csv", index=False)
    match.to_csv(RESULTS / "qc_pseudo_matched_precision.csv", index=False)
    # full fine-grid curves (pooled), used to lock the rule in 05
    curves = []
    for pool in ("full", "far"):
        us = [u for u in units if u["pool"] == pool]
        for g in GROUPS:
            acc = sum(u[g]["acc"] for u in us)[len(FIXED_T):]
            tp = sum(u[g]["tp"] for u in us)[len(FIXED_T):]
            hrs = (sum(u[g]["hrs"] for u in us) / len(us))[len(FIXED_T):]
            for j, t in enumerate(FINE_T):
                for k in range(5):
                    curves.append({"pool": pool, "group": g, "threshold": t, "class": STAGES[k],
                                   "qc_accepted": acc[j, k], "qc_correct": tp[j, k], "accepted_h_per_night": hrs[j, k]})
    pd.DataFrame(curves).to_csv(RESULTS / "qc_pseudo_curves.csv.gz", index=False,
                                compression={"method": "gzip", "mtime": 0})
    # per-unit records for downstream checks
    pd.DataFrame([{"pool": u["pool"], "roster": u["roster"], "subject_id": u["subject_id"], "record_id": u["record_id"],
                   "n_pool": u["n_pool"], "n_qc": u["n_qc"],
                   **{f"f1_qc_{g}": macro_f1(u[g]["cm_qc"]) for g in GROUPS},
                   **{f"f1_common_{g}": macro_f1(u[g]["cm_common"]) for g in GROUPS},
                   **{f"cm_qc_{g}": json.dumps(np.round(u[g]["cm_qc"], 4).tolist()) for g in GROUPS}}
                  for u in units]).to_csv(RESULTS / "qc_per_pair.csv", index=False)
    cfar = pd.read_csv(RESULTS / "candidates.csv")
    retained["far"]["candidates_unique"] = int((cfar.legal & (cfar.gap_to_qc_epochs >= DIST_MIN)).sum())
    retained["full"]["candidates_unique"] = int(cfar.legal.sum())
    summary = {"retained": retained, "pseudo_range_centres_checked": overlap_checks,
               "neg_gain_share_random_qc": float(np.mean([u["neg_qc_random"] for u in units if u["pool"] == "full"]))}
    (RESULTS / "qc_summary.json").write_text(json.dumps(summary, indent=2))
    pd.set_option("display.width", 200)
    print(f1.round(2).to_string())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
