"""Recompute published point estimates from participant confusion counts."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def scores(folder, counts, summary):
    root = ROOT / folder
    report = json.loads((root / summary).read_text(encoding="utf-8"))
    arms = report["arms"]
    if isinstance(arms, list):
        arms = {row["arm"]: row for row in arms}
    values = {}
    with np.load(root / counts, allow_pickle=False) as archive:
        for arm, row in arms.items():
            cube = archive[arm]
            assert cube.ndim == 5 and cube.shape[-2:] == (5, 5)
            assert np.prod(cube.shape[:2]) == row.get("fits", row.get("units"))
            matrix = cube.sum(2)
            denominator = matrix.sum(-1) + matrix.sum(-2)
            f1 = np.divide(200.0 * matrix.diagonal(axis1=-2, axis2=-1), denominator,
                           out=np.zeros_like(denominator, dtype=float), where=denominator > 0)
            values[arm] = f1.mean()
            np.testing.assert_allclose(values[arm], row["macro_f1_pct"], rtol=0, atol=1e-10)
    print(f"{folder}/{summary}: verified {len(values)} arms")
    return report, values


def main():
    report, v = scores("sleep_edf_strong_control_20261130", "participant_counts.npz", "summary.json")
    np.testing.assert_allclose(v["coverage"] - v["upass_block"], report["primary"]["delta_pp"])
    for folder in ("sleep_edf_allocation_control_20261130", "sleep_edf_hmc_confirmation_20261130"):
        report, v = scores(folder, "allocation_counts.npz", "allocation_summary.json")
        np.testing.assert_allclose(v["spread"] - (v["concentrated_a"] + v["concentrated_b"]) / 2,
                                   report["contrasts"]["spread_minus_concentrated"]["delta_pp"])
        report, v = scores(folder, "selection_counts.npz", "selection_summary.json")
        for arm, name in (("random", "coverage_minus_random"), ("upass_block", "coverage_minus_upass")):
            np.testing.assert_allclose(v["coverage"] - v[arm], report["contrasts"][name]["delta_pp"])


if __name__ == "__main__":
    main()
