"""Audit all result axes and independently recover the three reported contrasts."""
import argparse
import csv
from hashlib import file_digest
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "4"
import numpy as np

ARMS = ("8V", "8k", "10k", "5V")
STAGES = ("W", "N1", "N2", "N3", "REM")
PAIRS = ((0, 2, "8V-10k"), (0, 1, "8V-8k"), (3, 2, "5V-10k"))
UNIT_ARMS = (("coverage", 8), ("kcenter", 8), ("kcenter", 10), ("coverage", 5))


def read_json(path):
    return json.loads(path.read_bytes())


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def class_f1(matrix):
    diagonal = np.diagonal(matrix, axis1=-2, axis2=-1)
    total = matrix.sum(-2) + matrix.sum(-1)
    return np.divide(diagonal * 200, total, out=np.zeros(total.shape, dtype=float), where=total > 0)


def bootstrap(counts, draw_size):
    subjects = counts.shape[3]
    rng = np.random.Generator(np.random.PCG64(20261129))
    delta = np.empty((10000, 3, 6))
    for start in range(0, 10000, 64):
        size = min(64, 10000 - start)
        subject_samples = rng.integers(subjects, size=(size, subjects))
        freq = np.stack([np.bincount(sample, minlength=subjects) for sample in subject_samples])
        pooled = np.tensordot(freq.astype(float), counts.astype(float), axes=(1, 3))
        f1 = class_f1(pooled)
        roster_indices = rng.integers(26, size=(size, 26, 1))
        repeat = rng.integers(draw_size, size=(size, 26, draw_size, 4))
        for i, (left, right, _) in enumerate(PAIRS):
            which = np.arange(size)[:, None, None]
            left_scores = f1[which, roster_indices, repeat[..., left], left]
            right_scores = f1[which, roster_indices, repeat[..., right], right]
            group = (left_scores - right_scores).mean((1, 2))
            delta[start:start + size, i, :5] = group
            delta[start:start + size, i, -1] = group.mean(-1)
    return np.quantile(delta, [0.025, 0.975], axis=0)


def verify(root):
    config = read_json(root / "config.json")
    scorer = read_json(root / "scoring_config.json")
    receipt = read_json(root / "evaluation_receipt.json")
    frozen = read_json(root / "frozen_weights.json")
    report = read_json(root / "summary.json")
    assert scorer["config_sha256"] == frozen["config_sha256"] == sha(root / "config.json")
    assert scorer["frozen_weights_sha256"] == sha(root / "frozen_weights.json")
    assert scorer["scorer_sha256"] == sha(root / "score_external.py")
    assert report["configuration_sha256"] == sha(root / "scoring_config.json")
    with np.load(root / "participant_counts.npz", allow_pickle=False) as data:
        counts, truth, main = (data[k] for k in ("counts", "truth_counts", "primary"))
        subjects, rosters, draws = (data[k].tolist() for k in ("subjects", "rosters", "draws"))
        assert data["arms"].tolist() == list(ARMS) and data["stage_order"].tolist() == list(STAGES)
    assert counts.shape == (26, 3, 4, 58, 5, 5) and np.issubdtype(counts.dtype, np.integer)
    assert (counts >= 0).all() and len(set(subjects)) == 58 and subjects == receipt["participants"]
    assert rosters == config["rosters"] and draws == config["draws"] == [1, 2, 3]
    np.testing.assert_array_equal(counts.sum(-1), np.broadcast_to(truth, counts.shape[:-1]))
    with (root / "units.csv").open(newline="", encoding="utf-8") as stream:
        unit_rows = list(csv.DictReader(stream))
    unit_names = [f"{r:02d}_{d:02d}_{arm}_b{b:02d}_k1_seed0"
                  for r in rosters for d in draws for arm, b in UNIT_ARMS]
    assert len(unit_rows) == len(frozen["weights"]) == 312 and sorted(unit_names) == config["units"]
    assert set(unit_names) == set(frozen["weights"])
    assert sum(r["development_replay_exact"] is True for r in frozen["weights"].values()) == 4
    for row, expected in zip(unit_rows, unit_names, strict=True):
        assert row["unit"] == expected
        assert row["scoring_sha256"] == report["configuration_sha256"]
        assert row["evaluation_sha256"] == sha(root / "evaluation_receipt.json")
        assert row["weight_sha256"] == frozen["weights"][expected]["sha256"]
        assert int(row["effective_total"]) == 1200 + int(row["effective_additions"])
        assert 0 <= int(row["effective_additions"]) <= int(row["attempted_additions"])

    for cohort, mask, nights, centers in (
        ("main", main, 41, 36197), ("small_range", ~main, 17, 15381),
        ("combined", np.ones(58, dtype=bool), 58, 51578),
    ):
        assert int(mask.sum()) == nights and int(truth[mask].sum()) == centers
        group = counts[:, :, :, mask]
        f1 = class_f1(group.sum(3)).mean((0, 1))
        macro = f1.mean(-1)
        ci = bootstrap(group, len(draws))
        for arm, row in enumerate(r for r in report["arms"] if r["cohort"] == cohort):
            assert row["arm"] == ARMS[arm] and row["units"] == 78 and row["centers"] == centers
            np.testing.assert_allclose([row["macro_f1_pct"], *[row[s] for s in STAGES]],
                                       [macro[arm], *f1[arm]], atol=1e-10, rtol=0)
        for j, (left, right, name) in enumerate(PAIRS):
            row, = [r for r in report["contrasts"] if r["cohort"] == cohort and r["comparison"] == name]
            np.testing.assert_allclose([row["left_pct"], row["right_pct"], row["delta_pp"],
                                        row["lower_95_pp"], row["upper_95_pp"]],
                                       [macro[left], macro[right], macro[left]-macro[right], *ci[:, j, -1]],
                                       atol=1e-10, rtol=0)
            for s in (1, 3, 4):
                stage, = [r for r in report["stages"] if r["cohort"] == cohort and
                          r["comparison"] == name and r["stage"] == STAGES[s]]
                assert stage["truth_centers"] == truth[mask, s].sum()
                assert stage["participants_with_stage"] == (truth[mask, s] > 0).sum()
                np.testing.assert_allclose([stage["left_f1_pct"], stage["right_f1_pct"], stage["delta_pp"],
                                            stage["lower_95_pp"], stage["upper_95_pp"]],
                                           [f1[left, s], f1[right, s], f1[left, s]-f1[right, s], *ci[:, j, s]],
                                           atol=1e-10, rtol=0)
        print(f"{cohort}: {nights} participants, {centers} centers per unit, point estimates and CIs reproduced")
    print("312 scored models, four exact development replays, all unit hashes and confusion axes verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="?", default=Path(__file__).resolve().parent)
    verify(parser.parse_args().results)
