"""Summarize Experiment C candidate confusion matrices in percentage points.

Input columns: roster_id, subject_id, record_id, block_id, start_epoch,
coverage, reserved_before, reserved_after, all_outside_before, all_outside_after.
The four count fields are JSON 5x5 matrices with truth rows and prediction
columns in W, N1, N2, N3, REM order. Include every legal candidate once.
"""

import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path

import numpy as np


STAGES = ("W", "N1", "N2", "N3", "REM")
SCOPES = ("reserved", "all_outside")
DRAWS = 10_000


def read_candidates(path):
    groups = defaultdict(list)
    unique = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[name] for name in ("roster_id", "subject_id", "record_id"))
            candidate = (*key, row["block_id"])
            start = int(row["start_epoch"])
            coverage = float(row["coverage"])
            if candidate in unique or not all(candidate) or start < 0 or not np.isfinite(coverage):
                raise ValueError(f"Invalid or duplicate candidate {candidate}")
            unique.add(candidate)
            counts = {}
            for scope in SCOPES:
                pair = np.asarray([json.loads(row[f"{scope}_{when}"]) for when in ("before", "after")])
                if (pair.shape != (2, 5, 5) or not np.issubdtype(pair.dtype, np.integer)
                        or np.any(pair < 0) or not pair.sum() or not np.array_equal(
                            pair[0].sum(axis=-1), pair[1].sum(axis=-1))):
                    raise ValueError(f"Invalid or mismatched {scope} counts for {candidate}")
                counts[scope] = pair.astype(np.int64)
            groups[key].append((start, row["block_id"], coverage, counts))
    if not groups:
        raise ValueError("No candidate counts")
    return groups


def f1(counts):
    denominator = counts.sum(axis=-1) + counts.sum(axis=-2)
    numerator = 200.0 * np.diagonal(counts, axis1=-2, axis2=-1)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def gains(counts):
    scores = f1(counts)
    return scores[..., 1, :] - scores[..., 0, :]


def summary(groups, random_seed, bootstrap_seed):
    by_person = defaultdict(list)
    for (roster, subject, record), candidates in sorted(groups.items()):
        ranked = sorted(candidates, key=lambda c: (c[0], c[1]))
        if len(ranked) < 2 or len({c[0] for c in ranked}) != len(ranked):
            raise ValueError(f"Expected at least two distinct candidate starts for {roster}/{record}")
        by_person[roster, subject].append((record, ranked))

    rosters = defaultdict(set)
    for roster, subject in by_person:
        rosters[roster].add(subject)
    subjects = sorted(set.union(*rosters.values()))
    if len(subjects) != 16 or any(set(subjects) != people for people in rosters.values()):
        raise ValueError("Expected the same 16 development subjects in every roster")

    selection_rng = np.random.default_rng(random_seed)
    roster_rows = []
    for (roster, subject), nights in sorted(by_person.items()):
        selected = {scope: np.zeros((2, 5, 5), dtype=np.int64) for scope in SCOPES}
        random = {scope: np.zeros((DRAWS, 2, 5, 5), dtype=np.int64) for scope in SCOPES}
        selections = {}
        for record, candidates in nights:
            best = max(range(len(candidates)), key=lambda i: candidates[i][2])
            selections[record] = candidates[best][1]
            draws = selection_rng.integers(len(candidates), size=DRAWS)
            for scope in SCOPES:
                counts = np.stack([candidate[3][scope] for candidate in candidates])
                if scope == "reserved" and np.any(counts[:, 0] != counts[0, 0]):
                    raise ValueError(f"Fixed scoring counts changed across candidates in {roster}/{record}")
                selected[scope] += counts[best]
                random[scope] += counts[draws]
        for scope in SCOPES:
            cover_gain = gains(selected[scope])
            random_gain = gains(random[scope]).mean(axis=0)
            roster_rows.append({
                "roster_id": roster, "subject_id": subject, "scope": scope,
                "selected_blocks": selections, "coverage_support": selected[scope][0].sum(axis=-1).tolist(),
                "random_expected_support": random[scope][:, 0].sum(axis=-1).mean(axis=0).tolist(),
                "coverage_stage_gain_pp": cover_gain.tolist(), "random_stage_gain_pp": random_gain.tolist(),
                "coverage_gain_pp": float(cover_gain.mean()), "random_gain_pp": float(random_gain.mean()),
                "paired_difference_pp": float((cover_gain - random_gain).mean()),
            })

    sampled = np.random.default_rng(bootstrap_seed).integers(len(subjects), size=(DRAWS, len(subjects)))
    subject_rows = []
    overall = {}
    for scope in SCOPES:
        by_subject = defaultdict(list)
        for row in roster_rows:
            if row["scope"] == scope:
                by_subject[row["subject_id"]].append(row)
        values = []
        for subject in subjects:
            rows = by_subject[subject]
            effect = float(np.mean([row["paired_difference_pp"] for row in rows]))
            subject_rows.append({"subject_id": subject, "scope": scope, "paired_difference_pp": effect})
            values.append(effect)
        overall[scope] = {
            "mean_pp": float(np.mean(values)),
            "ci95_pp": np.percentile(np.asarray(values)[sampled].mean(axis=1), [2.5, 97.5]).tolist(),
        }
    return {
        "stages": STAGES, "draws": DRAWS, "selection_seed": random_seed, "bootstrap_seed": bootstrap_seed,
        "roster_aggregation": "equal weight per roster within subject",
        "roster_subject_results": roster_rows, "subject_results": subject_rows, "overall": overall,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="CSV with one row per roster, subject, night and candidate")
    parser.add_argument("output", type=Path)
    parser.add_argument("--selection-seed", type=int, required=True)
    parser.add_argument("--bootstrap-seed", type=int, required=True)
    args = parser.parse_args()
    results = summary(read_candidates(args.input), args.selection_seed, args.bootstrap_seed)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
