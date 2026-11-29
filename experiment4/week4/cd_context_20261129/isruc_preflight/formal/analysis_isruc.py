"""One-pool paired bootstrap and fixed-order decisions for ISRUC confusion counts."""

from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np


def macro(counts):
    denominator = counts.sum(axis=-2) + counts.sum(axis=-1)
    numerator = 200.0 * np.diagonal(counts, axis1=-2, axis2=-1)
    return np.divide(numerator, denominator, where=denominator > 0,
                     out=np.zeros_like(numerator)).mean(axis=-1)


def compare(counts, members=None, seed=0, repeats=10000):
    """Shape: 2 arms (V first), 26 rosters, 10 draws, 41 evaluators, 5 true, 5 predicted."""
    if counts.shape != (2, 26, 10, 41, 5, 5) or not np.issubdtype(counts.dtype, np.integer) or np.any(counts < 0):
        raise ValueError("Expected nonnegative integer counts for the signed 41-person main evaluation pool")
    n_arm, n_roster, n_draw, n_subject = counts.shape[:4]
    subject_first = np.moveaxis(counts, 3, 0).reshape(n_subject, -1).astype(np.float64)
    by_fit = macro(counts.sum(axis=3))
    arm_means = by_fit.mean(axis=(1, 2))
    rng = np.random.default_rng(seed)
    overlap_rng = np.random.default_rng([seed, 1])
    samples = np.empty(repeats)
    if members is not None:
        if len(members) != n_roster or any(len(set(row)) != 5 for row in members):
            raise ValueError("Each roster needs five distinct signed start participants")
        people = sorted(set().union(*map(set, members)))
        membership = np.array([[p in row for p in people] for row in members], dtype=float) / 5
        overlap = np.empty(repeats)
    for first in range(0, repeats, 64):
        b = min(64, repeats - first)
        selector = np.arange(b)[:, None, None]
        subject_weights = rng.multinomial(n_subject, np.full(n_subject, 1 / n_subject), size=b)
        scores = macro((subject_weights @ subject_first).reshape(b, n_arm, n_roster, n_draw, 5, 5))
        pooled_rosters = rng.integers(n_roster, size=(b, n_roster, 1))
        arm_repeats = rng.integers(n_draw, size=(n_arm, b, n_roster, n_draw))
        diff = scores[selector, 0, pooled_rosters, arm_repeats[0]] - scores[selector, 1, pooled_rosters, arm_repeats[1]]
        samples[first:first + b] = diff.mean(axis=(1, 2))
        if members is not None:
            weights = overlap_rng.exponential(size=(b, len(people))) @ membership.T
            weights /= weights.sum(axis=1, keepdims=True)
            roster = np.arange(n_roster)[None, :, None]
            diff = scores[selector, 0, roster, arm_repeats[0]] - scores[selector, 1, roster, arm_repeats[1]]
            overlap[first:first + b] = (diff.mean(axis=2) * weights).sum(axis=1)
    result = dict(mean_pp=float(arm_means[0] - arm_means[1]), arm_means_pp=arm_means.tolist(),
                  ci95_pp=np.percentile(samples, [2.5, 97.5]).tolist(), repeats=repeats, seed=seed)
    result["ci_inside_practical_band"] = result["ci95_pp"][0] >= -1 and result["ci95_pp"][1] <= 1
    if members is not None:
        per_roster = (by_fit[0] - by_fit[1]).mean(axis=1)
        result["multi_membership_ci95_pp"] = np.percentile(overlap, [2.5, 97.5]).tolist()
        result["leave_one_start_person_pp"] = {
            str(p): float(per_roster[membership[:, j] == 0].mean()) for j, p in enumerate(people)
        }
    return result


def gate(v_random_interval, v_kcenter_interval):
    step_one = v_random_interval[0] > 0
    return dict(V_minus_R="pass" if step_one else "does_not_pass",
                V_minus_kcenter=("pass" if v_kcenter_interval[0] > 0 else "does_not_pass")
                if step_one else "descriptive_only")


def simulate(count, boot, seed, arm_roster_sd=0.0):
    """Exchangeable arms with shared roster/evaluator effects and arm-specific repeats."""
    rng = np.random.default_rng(seed)
    intervals = []
    point = []
    for _ in range(count):
        stage = np.arange(5)
        true_counts = rng.integers(12, 180, size=(41, 5))
        subject = rng.normal(0, .06, size=(41, 5))
        roster = rng.normal(0, .02, size=(1, 26, 1, 1, 1))
        interaction = rng.normal(0, arm_roster_sd, size=(2, 26, 1, 1, 1)) if arm_roster_sd else 0
        draw = rng.normal(0, .035, size=(2, 26, 10, 1, 1))
        predicted_correct = rng.binomial(true_counts, np.clip(.68 + subject + roster + interaction + draw, .05, .95))
        confusion = np.zeros((2, 26, 10, 41, 5, 5), dtype=np.int32)
        confusion[..., stage, stage] = predicted_correct
        confusion[..., stage, (stage + 1) % 5] = true_counts - predicted_correct
        result = compare(confusion, repeats=boot)
        intervals.append(result["ci95_pp"])
        point.append(result["mean_pp"])
    interval = np.asarray(intervals)
    return dict(simulations=count, bootstrap_draws_per_simulation=boot, generator_seed=seed, arm_roster_sd=arm_roster_sd,
                null_mean_pp=float(np.mean(point)), null_coverage=float(np.mean((interval[:, 0] <= 0) & (interval[:, 1] >= 0))),
                one_sided_false_pass_rate=float(np.mean(interval[:, 0] > 0)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", type=int, default=128)
    parser.add_argument("--bootstrap-draws", type=int, default=1000)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    assert gate([0, 1], [1, 2]) == dict(V_minus_R="does_not_pass", V_minus_kcenter="descriptive_only")
    assert gate([0.1, 1], [0, 2]) == dict(V_minus_R="pass", V_minus_kcenter="does_not_pass")
    assert gate([0.1, 1], [0.1, 2]) == dict(V_minus_R="pass", V_minus_kcenter="pass")
    result = dict(
        shared_roster_effects=simulate(args.simulate, args.bootstrap_draws, 20261129),
        additional_arm_by_roster_effects=simulate(args.simulate, args.bootstrap_draws, 20261129, .035),
        gate_boundary_checks_passed=True, real_counts_read=False,
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.out.write_bytes((json.dumps(result, indent=2) + "\n").encode())
    print(json.dumps(result), flush=True)
