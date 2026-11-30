"""Verify the ISRUC III budget comparison from the published participant counts."""

import csv
import hashlib
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "isruc_sleep_edf_external_20261129"
spec = spec_from_file_location("isruc_archive_verifier", SOURCE / "verify_results.py")
archive = module_from_spec(spec)
spec.loader.exec_module(archive)
np = archive.np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def interval(counts, seed, samples):
    rosters, repeats, arms, subjects = counts.shape[:4]
    rng = np.random.Generator(np.random.PCG64(seed))
    differences = np.empty(samples)
    for start in range(0, samples, 64):
        count = min(64, samples - start)
        chosen_subjects = rng.integers(subjects, size=(count, subjects))
        frequencies = np.stack([np.bincount(row, minlength=subjects) for row in chosen_subjects])
        pooled = np.tensordot(frequencies.astype(float), counts, axes=(1, 3))
        stage_scores = archive.class_f1(pooled)
        chosen_rosters = rng.integers(rosters, size=(count, rosters, 1))
        chosen_repeats = rng.integers(repeats, size=(count, rosters, repeats, arms))
        batches = np.arange(count)[:, None, None]
        left = stage_scores[batches, chosen_rosters, chosen_repeats[..., 0], 0]
        right = stage_scores[batches, chosen_rosters, chosen_repeats[..., 1], 1]
        differences[start:start + count] = (left - right).mean(axis=(1, 2)).mean(axis=-1)
    return np.percentile(differences, [2.5, 97.5])


def main():
    lock_path = ROOT / "cohort_lock.json"
    lock = read_json(lock_path)
    result = read_json(ROOT / "cohort_iii_results.json")
    frozen_path = SOURCE / "frozen_weights.json"
    frozen = read_json(frozen_path)
    assert result["scoring_lock_sha256"] == digest(lock_path)
    assert lock["source_weights_receipt"] == digest(frozen_path)
    assert lock["source_digests"]["this_script"] == digest(ROOT / "cohort.py")
    expected_names = {name for name in frozen["weights"]
                      if "_coverage_b08_" in name or "_kcenter_b10_" in name}
    assert lock["weights"] == {name: frozen["weights"][name]["sha256"] for name in expected_names}
    with np.load(ROOT / "cohort_iii_counts.npz", allow_pickle=False) as saved:
        counts, truth = saved["counts"], saved["truth_counts"]
        subjects = saved["subjects"].tolist()
        previous = read_json(SOURCE / "config.json")
        assert saved["rosters"].tolist() == previous["rosters"]
        assert saved["draws"].tolist() == previous["draws"]
        assert saved["arms"].tolist() == ["8V", "10k"]
        assert saved["stage_order"].tolist() == lock["class_order"]
    assert subjects == [row["subject"] for row in lock["records"] if row["included"]]
    assert counts.shape == (26, 3, 2, len(subjects), 5, 5)
    assert np.issubdtype(counts.dtype, np.integer) and (counts >= 0).all()
    assert result["units_per_arm"] == 78 and len(lock["weights"]) == 156
    assert result["participants"] == len(subjects) == 7
    assert result["centers"] == truth.sum() == 6284
    np.testing.assert_array_equal(counts.sum(-1), np.broadcast_to(truth, counts.shape[:-1]))
    with (ROOT / "cohort_iii_truth.csv").open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["subject"] for row in rows] == subjects
    np.testing.assert_array_equal([[int(row[stage]) for stage in lock["class_order"]] for row in rows], truth)
    left, right = archive.class_f1(counts.sum(axis=3)).mean(axis=(0, 1, 3))
    bootstrap = lock["bootstrap"]
    assert bootstrap["generator"] == "PCG64" and bootstrap["interval"] == [2.5, 97.5]
    low, high = interval(counts, bootstrap["seed"], bootstrap["draws"])
    keys = ("V8_macro_f1_pct", "kcenter10_macro_f1_pct", "delta_pp",
            "ci_low_pp", "ci_high_pp", "width_pp")
    np.testing.assert_allclose([result[key] for key in keys],
                               [left, right, left - right, low, high, high - low],
                               atol=1e-10, rtol=0)
    assert result["threshold_met"] == (low > bootstrap["threshold_pp"])
    print(f"{len(subjects)} participants, {truth.sum()} centers, 156 frozen models")
    print(f"8V {left:.6f}%, 10k {right:.6f}%, difference {left-right:+.6f} pp")
    print(f"95% interval [{low:+.6f}, {high:+.6f}] pp")


if __name__ == "__main__":
    main()
