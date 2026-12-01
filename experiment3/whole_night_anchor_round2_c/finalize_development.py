"""Rebuild the development counts and report paired contrasts and planning variance."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from run_development import OUT, STAGES, W6, json_save, sha


def macro_f1(counts):
    tp = np.diagonal(counts, axis1=-2, axis2=-1).astype(float)
    den = counts.sum(-1) + counts.sum(-2)
    return np.divide(2 * tp, den, out=np.zeros_like(tp), where=den > 0).mean(-1)


def score_arrays(frame, config):
    by_arm = {}
    for arm in "ABCDE":
        repeats = range(config["repeats"]) if arm in "AB" else [-1]
        grid = pd.MultiIndex.from_product(
            [config["rosters"], config["seeds"], repeats, config["subjects"]],
            names=["roster", "seed", "repeat", "subject"],
        )
        scores = frame[frame.arm == arm].set_index(grid.names).macro_f1.reindex(grid)
        assert scores.notna().all()
        by_arm[arm] = scores.to_numpy().reshape(
            len(config["rosters"]), len(config["seeds"]), len(repeats), len(config["subjects"])
        ) * 100
    return by_arm


def bootstrap(by_arm, rng, n):
    nr, ns, nk, nperson = by_arm["B"].shape
    rosters = rng.integers(nr, size=(n, nr))
    seeds = rng.integers(ns, size=(n, nr, ns))
    draws = rng.integers(nk, size=(n, nr, nk))
    people = rng.integers(nperson, size=(n, nperson))
    estimates = {}
    for arm, values in by_arm.items():
        if arm in "AB":
            picked = values[rosters[:, :, None, None], seeds[:, :, :, None], draws[:, :, None, :]]
            per_person = picked.mean(axis=(1, 2, 3))
        else:
            picked = values[rosters[:, :, None], seeds, 0]
            per_person = picked.mean(axis=(1, 2))
        estimates[arm] = np.take_along_axis(per_person, people, axis=1).mean(1)
    return estimates, people


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def two_way_variances(matrix):
    """Balanced, crossed seed and random-draw components, score units squared."""
    n_seed, n_draw = matrix.shape
    seed_mean = matrix.mean(1)
    draw_mean = matrix.mean(0)
    residual = matrix - seed_mean[:, None] - draw_mean[None, :] + matrix.mean()
    interaction = np.square(residual).sum() / ((n_seed - 1) * (n_draw - 1))
    return np.array([seed_mean.var(ddof=1) - interaction / n_draw,
                     draw_mean.var(ddof=1) - interaction / n_seed,
                     interaction])


def main():
    out = OUT / "development"
    config = json.loads((out / "pilot_protocol.json").read_bytes())
    fits = pd.read_csv(out / "fits.csv")
    scored = pd.read_csv(out / "subject_counts.csv")
    assert len(fits) == len(config["rosters"]) * len(config["seeds"]) * (2 * config["repeats"] + 3)
    assert len(scored) == len(fits) * len(config["subjects"])
    assert sha(W6 / "index.csv") == config["w6_index_sha256"]
    centers = pd.read_csv(W6 / "index.csv").set_index(["record_id", "epoch_index"])
    expected_centers = centers[centers.subject_id.isin(config["subjects"]) & centers.y_true.between(0, 4)].sort_index()
    scored = scored.set_index(["roster", "arm", "repeat", "seed"]).sort_index()
    with np.load(out / "development_predictions.npz", allow_pickle=False) as predictions:
        keys = pd.MultiIndex.from_arrays([predictions["record"], predictions["epoch"]], names=centers.index.names)
        assert keys.is_unique and keys.sort_values().equals(expected_centers.index)
        assert len(keys) == config["scoring_centres"]
        truth = centers.loc[keys].y_true.to_numpy()
        groups = centers.loc[keys].subject_id.to_numpy()
        assert len(predictions.files) == len(fits) + 2
        for row in fits.itertuples():
            assert sha(out / row.model) == row.model_sha256
            counts = scored.loc[(row.roster, row.arm, row.repeat, row.seed)]
            assert len(counts) == len(config["subjects"])
            pred = predictions[Path(row.model).stem]
            assert len(pred) == len(truth) and ((pred >= 0) & (pred < len(STAGES))).all()
            for subject in counts.itertuples():
                keep = groups == subject.subject
                mat = np.histogram2d(truth[keep], pred[keep], bins=(np.arange(6), np.arange(6)))[0]
                np.testing.assert_array_equal(mat, json.loads(subject.counts))
                np.testing.assert_allclose(macro_f1(mat), subject.macro_f1)
            np.testing.assert_allclose(counts.macro_f1.mean(), row.macro_f1)
    scored = scored.reset_index()
    scores = score_arrays(scored, config)
    boot_seed = 2026120102
    n_boot = 10000
    estimates, people = bootstrap(scores, np.random.default_rng(boot_seed), n_boot)
    absolute = {arm: float(x.mean()) for arm, x in scores.items()}
    mean_by_subject = {arm: x.mean(axis=(0, 1, 2)) for arm, x in scores.items()}
    contrasts = {
        "D-B": dict(D=1, B=-1), "C-A": dict(C=1, A=-1), "B-A": dict(B=1, A=-1),
        "D-C": dict(D=1, C=-1), "(D-C)-(B-A)": dict(D=1, C=-1, B=-1, A=1),
        "E-B": dict(E=1, B=-1), "E-D": dict(E=1, D=-1),
    }
    comparisons = {}
    for name, weights in contrasts.items():
        diff = sum(weights[arm] * estimates[arm] for arm in weights)
        per_subject = sum(weights[arm] * mean_by_subject[arm] for arm in weights)
        comparisons[name] = dict(point_pp=float(per_subject.mean()), multilayer_95_pp=interval(diff),
                                 subject_only_95_pp=interval(per_subject[people].mean(1)))
    differences = scores["D"] - scores["B"]
    pooled_variance = np.mean([two_way_variances(matrix) for matrix in differences.mean(-1)], axis=0)
    person_variance = np.mean(
        [two_way_variances(matrix) for roster in differences for matrix in roster.transpose(2, 0, 1)], axis=0
    )
    roster_subject = differences.mean((1, 2))
    interaction = (roster_subject - roster_subject.mean(0) - roster_subject.mean(1, keepdims=True)
                   + roster_subject.mean())
    variance = dict(
        definition="Pilot D-B contrasts in percentage points. Seed/draw crossed within each roster. "
                   "Negative method-of-moments components are retained before truncation. "
                   "Between-roster/subject values are observed marginal spread and contain fit noise.",
        component_order=["seed", "random_draw", "seed_x_random_draw"],
        pooled_seed_draw_variance_pp2=pooled_variance.tolist(),
        pooled_seed_draw_sd_pp=np.sqrt(np.maximum(pooled_variance, 0)).tolist(),
        mean_subject_level_seed_draw_variance_pp2=person_variance.tolist(),
        mean_subject_level_seed_draw_sd_pp=np.sqrt(np.maximum(person_variance, 0)).tolist(),
        observed_roster_mean_sd_pp=float(roster_subject.mean(1).std(ddof=1)),
        observed_subject_mean_sd_pp=float(roster_subject.mean(0).std(ddof=1)),
        observed_roster_subject_interaction_sd_pp=float(
            np.sqrt(np.square(interaction).sum() / ((len(config["rosters"]) - 1) * (len(config["subjects"]) - 1)))),
    )
    ledger = pd.read_csv(out / "selection_and_acceptance.csv")
    for arm in "AB":
        shared = ["roster", "repeat", "record_id", "block_id", "n_truth"]
        a = ledger[ledger.arm == arm][shared].sort_values(shared).reset_index(drop=True)
        if arm == "A":
            random_keys = a
        else:
            pd.testing.assert_frame_equal(random_keys, a)
    shared = ["roster", "record_id", "block_id", "n_truth"]
    pd.testing.assert_frame_equal(*(ledger[ledger.arm == arm][shared].sort_values(shared).reset_index(drop=True)
                                    for arm in "CD"))
    pseudo_columns = [f"n_pseudo_{s}" for s in STAGES]
    qty = ledger.groupby("arm")[pseudo_columns].mean().round(6)
    relative = float(qty.loc["D"].sum() / qty.loc["B"].sum() - 1)
    assert (ledger.n_pseudo_N1 == 0).all()
    assert (ledger.groupby(["arm", "roster", "repeat"]).record_id.nunique() == 8).all()
    receipt = dict(
        phase="development only", checked_models=len(fits), verified_subject_matrices=len(scored),
        bootstrap_repetitions=n_boot, bootstrap_seed=boot_seed, absolute_macro_f1_pct=absolute,
        comparisons=comparisons, variance_for_D=variance,
        mean_pseudo_epochs_per_night_by_class=qty.to_dict(orient="index"),
        relative_D_vs_B_pseudo_count=relative,
        timing_seconds=dict(fit_plus_development_predictions_sum=float(fits.seconds.sum()),
                            steady_median=float(fits.seconds.iloc[1:].median()),
                            steady_p90=float(fits.seconds.iloc[1:].quantile(0.9))),
        sha256={p.name: sha(p) for p in (
            out / "pilot_protocol.json", out / "fits.csv", out / "subject_counts.csv",
            out / "selection_and_acceptance.csv", out / "development_predictions.npz", Path(__file__),
        )},
    )
    json_save(out / "developer_receipt.json", receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
