"""Rebuild independent HMC counts from frozen predictions and score the locked contrasts."""
import csv
import json
import os

import numpy as np
import pandas as pd

from fetch_hmc import cohort
from hmc_formal import freeze, stage_truth
from run_formal import FORMAL, HANDOFF, json_save, sha

ARMS = ("A", "B", "C", "D", "E", "matched_B", "matched_D")
SENSITIVITY_EXCLUSIONS = {"SN032", "SN033", "SN115"}
CONTRASTS = {
    "D-B": {"D": 1, "B": -1}, "C-A": {"C": 1, "A": -1},
    "B-A": {"B": 1, "A": -1}, "D-C": {"D": 1, "C": -1},
    "interaction": {"D": 1, "C": -1, "B": -1, "A": 1},
    "E-B": {"E": 1, "B": -1}, "E-D": {"E": 1, "D": -1},
    "matched_D-matched_B": {"matched_D": 1, "matched_B": -1},
}


def macro(counts):
    tp = np.diagonal(counts, axis1=-2, axis2=-1).astype(float)
    denom = counts.sum(-1) + counts.sum(-2)
    return 100 * np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0).mean(-1)


def scores_and_counts(manifest, truth, names, groups):
    pairs = pd.read_csv(FORMAL / "matched_pairs.csv").set_index(["roster", "repeat"])
    score = {}
    all_counts = {}
    for roster in range(1, 31):
        items = [row for row in manifest if row["roster"] == roster]
        if not items:
            continue
        with np.load(FORMAL / "predictions" / f"roster_{roster:02d}.npz", allow_pickle=False) as pred:
            expected = {item["model"].split("/")[-1].removesuffix(".pt") for item in items}
            assert set(pred.files) == expected
            cnt = {}
            for key in pred.files:
                p = pred[key]
                assert p.shape == truth.shape and (p < 5).all()
                matrix = np.bincount(25 * groups + 5 * truth + p,
                                     minlength=len(names) * 25).reshape(len(names), 5, 5)
                cnt[key] = matrix
            all_counts.update(cnt)
        for arm in ARMS:
            rows = []
            for seed in range(10):
                row = []
                for repeat in range(10 if arm not in "CDE" else 1):
                    task = f"{arm}{repeat}" if arm in "AB" else arm
                    if arm.startswith("matched"):
                        task = pairs.loc[(roster, repeat), arm]
                    row.append(macro(cnt[f"r{roster:02d}_{task}_{seed}"]))
                rows.append(row)
            score.setdefault(arm, []).append(rows)
        print(f"Rebuilt counts for roster {roster:02d}", flush=True)
    return {arm: np.asarray(x) for arm, x in score.items()}, all_counts


def intervals(samples):
    return np.quantile(samples, [0.025, 0.975]).tolist()


def bootstrap(design, seed, n_boot):
    nr, ns, nk, nperson = design["B"].shape
    rng = np.random.default_rng(seed)
    ro = rng.integers(nr, size=(n_boot, nr))
    se = rng.integers(ns, size=(n_boot, nr, ns))
    re = rng.integers(nk, size=(n_boot, nr, nk))
    people = rng.multinomial(nperson, np.full(nperson, 1 / nperson), size=n_boot) / nperson
    arm_draws = {}
    for arm, values in design.items():
        estimates = []
        for start in range(0, n_boot, 250):
            section = slice(start, min(start + 250, n_boot))
            collapsed = (people[section] @ values.reshape(-1, nperson).T).reshape(
                -1, *values.shape[:-1])
            batch = np.arange(len(collapsed))
            if values.shape[2] == 1:
                selected = collapsed[batch[:, None, None], ro[section, :, None], se[section], 0]
            else:
                selected = collapsed[batch[:, None, None, None], ro[section, :, None, None],
                                     se[section, :, :, None], re[section, :, None, :]]
            estimates.extend(selected.reshape(len(collapsed), -1).mean(1))
        arm_draws[arm] = np.asarray(estimates)
    return arm_draws, people


def summarize(design, seed, n_boot):
    arm_draws, people = bootstrap(design, seed, n_boot)
    by_person = {arm: arr.mean((0, 1, 2)) for arm, arr in design.items()}
    comparisons = {}
    for name, contrast in CONTRASTS.items():
        draws = sum(coef * arm_draws[arm] for arm, coef in contrast.items())
        person = sum(coef * by_person[arm] for arm, coef in contrast.items())
        comparisons[name] = dict(delta_pp=float(person.mean()), multilayer_95_pp=intervals(draws),
                                 subjects_only_95_pp=intervals(people @ person))
    lo, hi = comparisons["D-B"]["multilayer_95_pp"]
    midpoint, width = (lo + hi) / 2, (hi - lo) / 2
    widened = [midpoint - 1.75 * width, midpoint + 1.75 * width]
    if lo > 0:
        direction = "正向，但对名单重叠敏感" if widened[0] <= 0 <= widened[1] else "主区间支持正向效应"
    elif hi < 0:
        direction = "主区间支持负向效应"
    else:
        direction = "主区间包含零"
    interpretation = dict(direction=direction, positive_beyond_practical_margin=lo > 1,
                          wholly_within_practical_margin=(lo >= -1 and hi <= 1))
    return dict(absolute_macro_f1_pct={arm: float(x.mean()) for arm, x in by_person.items()},
                comparisons=comparisons, overlap_sensitivity_95_pp=widened, **interpretation), by_person


def main():
    selection = json.loads((FORMAL / "scoring_scope_lock.json").read_bytes())
    assert selection["main"] == "all 101 D-qualified HMC records"
    assert set(selection["sensitivity_exclude"]) == SENSITIVITY_EXCLUSIONS
    manifest = freeze()
    protocol = json.loads((FORMAL / "formal_protocol.json").read_bytes())
    rows = cohort()
    names = [row["record_id"] for row in rows]
    groups = np.repeat(np.arange(len(names)), [int(row["n_scoring_epochs"]) for row in rows])
    truth = stage_truth()
    with (FORMAL / "predictions/centers.csv").open(newline="") as stream:
        keys = [(key["record_id"], int(key["epoch"])) for key in csv.DictReader(stream)]
    assert keys == [(row["record_id"], e) for row in rows
                    for e in range(int(row["start_epoch"]), int(row["stop_epoch"]))]
    assert len(truth) == len(keys) == 91053
    design, counts = scores_and_counts(manifest, truth, names, groups)
    assert len(counts) == 11090 and design["B"].shape == (26, 10, 10, 101)
    out = FORMAL / "scoring"
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / "subject_counts.npz", records=np.asarray(names), **counts)
    stats = protocol["statistics"]
    main_result, by_person = summarize(design, stats["seed"], stats["bootstrap"])
    keep = [name not in SENSITIVITY_EXCLUSIONS for name in names]
    sensitivity, _ = summarize({arm: values[..., keep] for arm, values in design.items()},
                               stats["seed"], stats["bootstrap"])
    people = pd.DataFrame({"record_id": names, **by_person})
    people["D_minus_B_pp"] = people["D"] - people["B"]
    for j, stage in enumerate(("W", "N1", "N2", "N3", "REM")):
        people["support_" + stage] = np.bincount(
            groups[truth == j], minlength=len(names))
    people.to_csv(out / "subject_scores.csv", index=False)
    locked_rosters = pd.read_csv(HANDOFF / "results/rosters.csv")
    frequency = locked_rosters.groupby("subject_id").roster.nunique()
    per_roster = design["D"].mean((1, 2, 3)) - design["B"].mean((1, 2, 3))
    chosen = locked_rosters[locked_rosters.subject_id.isin(frequency[frequency == frequency.max()].index)]
    drop = []
    for subject, records in chosen.groupby("subject_id"):
        retained = [r not in set(records.roster) for r in protocol["rosters"]]
        drop.append(dict(subject_id=subject, removed_rosters=sorted(records.roster.to_list()),
                         delta_pp=float(per_roster[retained].mean())))
    pd.DataFrame(drop).to_csv(out / "overlap_leave_one_subject_out.csv", index=False)
    all_files = ["subject_counts.npz", "subject_scores.csv", "overlap_leave_one_subject_out.csv"]
    result = dict(primary_cohort=main_result, quality_sensitivity_98=sensitivity,
                  high_repeat_added_subject_exclusion_range_pp=[min(x["delta_pp"] for x in drop),
                                                               max(x["delta_pp"] for x in drop)],
                  overlap_exclusion_method="One max-repeat added subject at a time; remove all of their rosters.",
                  overlap_halfwidth_factors=dict(prespecified=1.75, high_variance_reference=2.0),
                  counts=dict(subjects=101, nights=101, scored_epochs=91053, rosters=26,
                              fits_main=5980, fits_matched_additional=5110),
                  freeze_sha256=sha(FORMAL / "model_freeze.json"),
                  sha256={name: sha(out / name) for name in all_files})
    json_save(out / "primary_results.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()

