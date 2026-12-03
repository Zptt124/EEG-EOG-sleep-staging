"""Round two, B step 8: independent check of C's quantity-matched pseudo-label lists (B vs D arms).

Agreed rule (12-01, B/C/D): a group is (roster, random repeat). Within a group, for every new subject
take m = min(n_B, n_D) accepted pseudo-labels; the arm with more keeps its m most confident centres
(descending confidence, ties by ascending physical epoch index); subjects with n_B == n_D are not
trimmed. Pseudo-labels do not depend on the training seed, so one list serves all 10 seeds of the
group. An arm whose 8 subjects all have n <= the other arm's is not trimmed at all and reuses its
original fits. Acceptance follows results/pseudo_label_rule.json (tau 0.90, N1 excluded, outside the
calibration block). B arm block = random_draws.csv.gz repeat r, column block_id (full pool); D arm
block = selection_keys.csv coverage_block.

Expected lists are rebuilt here from B's calibration outputs (outputs/calib/roster_RR.npz).

Usage
  python 08_check_quantity_match.py --expected-only               # write expected lists + refit count
  python 08_check_quantity_match.py --c-kept  <csv>                # compare C's kept centres
  python 08_check_quantity_match.py --c-counts <csv>               # compare C's per-subject counts only
C's kept-centre file: one row per kept pseudo-labelled centre after matching, columns
  roster, repeat, arm (B|D), subject_id, epoch_index   [record_id, label optional]
C's count file: roster, repeat, arm, subject_id, n_accepted, n_kept.
Repeats default to 0-9 (--repeats).

B's probabilities are stored as float16, so confidences within 2e-3 of tau, or ties at the trimming
boundary, can legitimately fall on the other side in C's float32 run. Such mismatches are reported
separately as "precision-level" and do not fail the check; any other difference does.

Writes results/qm_expected_counts.csv.gz, results/qm_refit_count.json and, when comparing,
results/qm_check_report.json (+ qm_check_mismatches.csv when there are any).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from b2_common import OUT, RESULTS, STAGES  # noqa: E402

TOL = 2e-3
N_SEEDS = 10


def accepted_lists(roster, keys, cand, rule):
    """record -> block_id -> (epochs, conf, pred) of accepted centres, sorted by (-conf, epoch)."""
    z = np.load(OUT / "calib" / f"roster_{roster:02d}.npz")
    out = {}
    for rec in keys.loc[keys.roster == roster, "record_id"]:
        ep = z[f"{rec}_epoch"]
        prob = z[f"{rec}_after_prob"].astype(np.float32)
        conf, pred = prob.max(-1), prob.argmax(-1)
        ok = (conf >= rule["tau"]) & np.isin(pred, rule["accepted_class_index"])
        near = np.abs(conf - rule["tau"]) <= TOL
        bl = {}
        for i, b in enumerate(z[f"{rec}_block_id"]):
            s = int(cand.loc[(rec, int(b)), "start_epoch"])
            m = ok[i] & ~((ep >= s) & (ep < s + 60))
            e, c = ep[m], conf[i][m]
            order = np.lexsort((e, -c))
            bl[int(b)] = {"epoch": e[order], "conf": c[order], "pred": pred[i][m][order],
                          "near_tau": set(ep[near[i] & ~((ep >= s) & (ep < s + 60))].tolist())}
        out[rec] = bl
    return out


def expected(repeats):
    rule = json.loads((RESULTS / "pseudo_label_rule.json").read_text())
    keys = pd.read_csv(RESULTS / "selection_keys.csv")
    cand = pd.read_csv(RESULTS / "candidates.csv").set_index(["record_id", "block_id"])
    draws = pd.read_csv(RESULTS / "random_draws.csv.gz")
    draws = draws[draws.repeat.isin(repeats)]
    cov = keys.set_index(["roster", "subject_id"]).coverage_block
    rows, kept, info = [], {}, {}
    for roster, dg in draws.groupby("roster"):
        acc = accepted_lists(int(roster), keys, cand, rule)
        for r in dg.itertuples():
            lists = {"B": acc[r.record_id][r.block_id], "D": acc[r.record_id][int(cov[(roster, r.subject_id)])]}
            n = {a: len(v["epoch"]) for a, v in lists.items()}
            m = min(n.values())
            for a, v in lists.items():
                key = (int(roster), int(r.repeat), a, r.subject_id)
                kept[key] = set(v["epoch"][:m].tolist())
                # boundary: confidence at the cut ties within TOL, or centres near tau
                cut = v["conf"][m - 1] if 0 < m < n[a] else None
                info[key] = {"near_tau": v["near_tau"],
                             "boundary": set(v["epoch"][np.abs(v["conf"] - cut) <= TOL].tolist()) if cut is not None
                             else set()}
                rows.append({"roster": int(roster), "repeat": int(r.repeat), "arm": a, "subject_id": r.subject_id,
                             "record_id": r.record_id, "block_id": int(r.block_id if a == "B" else cov[(roster, r.subject_id)]),
                             "n_accepted": n[a], "n_kept": m, "trimmed": n[a] > m,
                             **{f"kept_{s}": int((v["pred"][:m] == j).sum()) for j, s in enumerate(STAGES)}})
    cnt = pd.DataFrame(rows)
    g = cnt.groupby(["roster", "repeat", "arm"]).trimmed.any().unstack()
    groups = len(g)
    refit_arms = int(g.sum().sum())
    base = 2 * 26 * N_SEEDS * len(repeats) + 3 * 26 * N_SEEDS
    refit = {"repeats": list(map(int, repeats)), "groups": groups, "seeds": N_SEEDS,
             "arms_untrimmed": {"B": int((~g["B"]).sum()), "D": int((~g["D"]).sum())},
             "subject_ties": int((cnt[cnt.arm == "B"].set_index(["roster", "repeat", "subject_id"]).n_accepted ==
                                  cnt[cnt.arm == "D"].set_index(["roster", "repeat", "subject_id"]).n_accepted).sum()),
             "fits_without_qm": base, "qm_refits": refit_arms * N_SEEDS, "fits_total": base + refit_arms * N_SEEDS,
             "mean_kept_per_subject": float(cnt[cnt.arm == "B"].n_kept.mean()),
             "mean_accepted_per_subject": cnt.groupby("arm").n_accepted.mean().to_dict()}
    return cnt, kept, info, refit


def compare_kept(path, kept, info):
    c = pd.read_csv(path)
    need = {"roster", "repeat", "arm", "subject_id", "epoch_index"}
    assert need <= set(c.columns), f"missing columns {need - set(c.columns)}"
    theirs = {k: set(g.epoch_index.astype(int)) for k, g in c.groupby(["roster", "repeat", "arm", "subject_id"])}
    mism, prec_level = [], 0
    for key in sorted(set(kept) | set(theirs)):
        a, b = kept.get(key, set()), theirs.get(key, set())
        if a == b:
            continue
        diff = a ^ b
        excusable = diff <= (info.get(key, {}).get("near_tau", set()) | info.get(key, {}).get("boundary", set()))
        prec_level += excusable
        mism.append({"roster": key[0], "repeat": key[1], "arm": key[2], "subject_id": key[3],
                     "n_b": len(a), "n_c": len(b), "only_b": len(a - b), "only_c": len(b - a),
                     "precision_level": bool(excusable), "missing_on_one_side": key not in kept or key not in theirs})
    return mism, prec_level, len(set(kept) | set(theirs))


def compare_counts(path, cnt):
    c = pd.read_csv(path)
    m = cnt.merge(c, on=["roster", "repeat", "arm", "subject_id"], how="outer", suffixes=("_b", "_c"), indicator=True)
    bad = m[(m._merge != "both") | (m.n_accepted_b != m.n_accepted_c) | (m.n_kept_b != m.n_kept_c)]
    return bad, len(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--c-kept", type=Path)
    ap.add_argument("--c-counts", type=Path)
    ap.add_argument("--expected-only", action="store_true")
    args = ap.parse_args()
    cnt, kept, info, refit = expected(args.repeats)
    cnt.to_csv(RESULTS / "qm_expected_counts.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    (RESULTS / "qm_refit_count.json").write_text(json.dumps(refit, indent=2))
    print(json.dumps(refit, indent=2))
    report = None
    if args.c_kept:
        mism, prec, n = compare_kept(args.c_kept, kept, info)
        hard = [x for x in mism if not x["precision_level"]]
        report = {"input": str(args.c_kept), "units": n, "identical": n - len(mism),
                  "precision_level_mismatches": prec, "hard_mismatches": len(hard), "pass": not hard}
        if mism:
            pd.DataFrame(mism).to_csv(RESULTS / "qm_check_mismatches.csv", index=False)
    elif args.c_counts:
        bad, n = compare_counts(args.c_counts, cnt)
        report = {"input": str(args.c_counts), "units": n, "mismatches": len(bad), "pass": bad.empty,
                  "note": "counts only; float16 vs float32 confidence near tau may shift a few counts by 1"}
        if not bad.empty:
            bad.to_csv(RESULTS / "qm_check_mismatches.csv", index=False)
    if report:
        (RESULTS / "qm_check_report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["pass"] else 1)


if __name__ == "__main__":
    main()
