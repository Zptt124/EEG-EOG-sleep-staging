"""Independently recompute ISRUC results from the published confusion counts."""

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


RELEASE_SHA = "70220ac1c4a28da39d51dc023fe7ec1e663b05f4e7f926ce4b840c138cf06868"
ARMS = ("coverage", "kcenter", "random")
CONTRASTS = (("V_minus_R", 2), ("V_minus_kcenter", 1))


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def macro_f1(cm):
    true_positive = np.einsum("...ii->...i", cm)
    denominator = cm.sum(-1) + cm.sum(-2)
    per_stage = np.zeros(denominator.shape, dtype=np.float64)
    np.divide(2 * true_positive, denominator, where=denominator != 0, out=per_stage)
    return 100 * per_stage.mean(-1)


def interval(data):
    # Draw evaluator IDs explicitly and convert them to multiplicities.
    # Axis order here is evaluator, roster, repeat, arm, true, predicted.
    arms, rosters, repeats, subjects, _, _ = data.shape
    flat = data.transpose(3, 1, 2, 0, 4, 5).reshape(subjects, -1).astype(np.float64)
    rng = np.random.Generator(np.random.PCG64(0))
    estimates = np.empty(10000)
    for start in range(0, 10000, 100):
        n = min(100, 10000 - start)
        evaluator_draws = rng.integers(subjects, size=(n, subjects))
        evaluator_weights = np.stack([np.bincount(row, minlength=subjects) for row in evaluator_draws])
        roster_draws = rng.integers(rosters, size=(n, rosters))
        repeat_draws = rng.integers(repeats, size=(n, rosters, repeats, arms))
        pooled = (evaluator_weights @ flat).reshape(n, rosters, repeats, arms, 5, 5)
        scores = macro_f1(pooled)
        b = np.arange(n)[:, None, None]
        left = scores[b, roster_draws[:, :, None], repeat_draws[..., 0], 0]
        right = scores[b, roster_draws[:, :, None], repeat_draws[..., 1], 1]
        estimates[start:start + n] = left.mean(axis=(1, 2)) - right.mean(axis=(1, 2))
    return np.quantile(estimates, [.025, .975]).tolist()


def groups(counts, roles, reference):
    result = {}
    for nights, keep in ((41, roles == "main_evaluation"), (17, roles == "small_range_evaluation"),
                         (58, np.ones(len(roles), dtype=bool))):
        pooled_counts = counts[:, :, :, keep].sum(axis=3)
        centers = np.unique(pooled_counts.sum(axis=(-1, -2)))
        key = str(nights)
        published = reference["sensitivity_groups"][key]
        if keep.sum() != nights or centers.tolist() != [published["evaluated_centers"]]:
            raise ValueError(f"Wrong count totals for the {nights}-night group")
        scores = macro_f1(pooled_counts).mean(axis=(1, 2))
        means = dict(zip(ARMS, scores.tolist()))
        differences = {name: float(scores[0] - scores[i]) for name, i in CONTRASTS}
        for measured, prior in ((means, published["macro_f1_pp"]), (differences, published["contrasts_pp"])):
            if any(not np.isclose(value, prior[name], atol=1e-10, rtol=0) for name, value in measured.items()):
                raise ValueError(f"Point estimates differ for the {nights}-night group")
        result[key] = dict(evaluated_centers=int(centers[0]), macro_f1_pp=means,
                           contrasts_pp=differences, matches_published_point_estimates=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("counts", "published", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    published = json.loads(args.published.read_bytes())
    count_hash = digest(args.counts)
    if count_hash != RELEASE_SHA or count_hash != published["output_sha256"]["isruc_three_arm_counts_v01.npz"]:
        raise ValueError("Input archive is not the published ISRUC count package")
    with np.load(args.counts, allow_pickle=False) as source:
        counts = source["counts"]
        roles = source["evaluation_roles"]
        if (counts.shape != (3, 26, 10, 58, 5, 5) or not np.issubdtype(counts.dtype, np.integer)
                or (counts < 0).any() or tuple(source["arms"]) != ARMS or len(np.unique(source["subjects"])) != 58
                or source["evaluation_index_sha256"].item() != published["evaluation_index_sha256"]
                or source["fit_input_sha256"].item() != published["fit_input_sha256"]):
            raise ValueError("Published count axes or provenance differ")
    group_check = groups(counts, roles, published)
    main_counts = counts[:, :, :, roles == "main_evaluation"]
    checks = {}
    for key, other in CONTRASTS:
        observed = interval(main_counts[[0, other]])
        prior = published["main_contrasts"][key]["ci95_pp"]
        checks[key] = dict(mean_pp=group_check["41"]["contrasts_pp"][key], ci95_pp=observed,
                           published_ci95_pp=prior,
                           endpoint_difference_pp=[a - b for a, b in zip(observed, prior)])
    r_ok = checks["V_minus_R"]["ci95_pp"][0] > 0
    k_ok = checks["V_minus_kcenter"]["ci95_pp"][0] > 0
    decisions = dict(V_minus_R="pass" if r_ok else "does_not_pass",
                     V_minus_kcenter=("pass" if k_ok else "does_not_pass") if r_ok else "descriptive_only")
    output = dict(
        status="independent_implementation_recomputed_by_C_side",
        review_scope="Computational cross-check by the C side. D signoff pending.",
        run_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        counts_sha256=count_hash, published_results_sha256=digest(args.published),
        script_sha256=digest(Path(__file__)), numpy=np.__version__, bootstrap_seed=0, resamples=10000,
        bootstrap="Shared roster and evaluator draws; independent repeat draws per arm and roster occurrence",
        interval_comparison="Equivalent sampling scheme with a different sequence from the published implementation",
        main_contrasts=checks, gate=decisions, gate_matches_published=decisions == published["gate"],
        sensitivity_groups=group_check,
    )
    args.out.write_bytes((json.dumps(output, indent=2) + "\n").encode())
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    main()
