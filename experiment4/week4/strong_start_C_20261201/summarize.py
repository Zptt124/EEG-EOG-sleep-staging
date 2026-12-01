"""Aggregate the full factorial and crossed bootstrap in percentage points."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from evaluate import CLASS_NAMES, PILOT, ROSTERS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    records = sorted((PILOT / "dev50_records.txt").read_text().split())
    frame = pd.concat([
        pd.read_csv(args.results / f"r{roster:02}_{night}.csv")
        for roster in ROSTERS for night in records
    ], ignore_index=True)
    if len(frame) != 1600 or frame.duplicated(["record", "roster", "cell"]).any():
        raise ValueError("Expected 50 nights × 8 rosters × 4 cells")
    raw = frame[frame.cell == "C0"]
    if raw.groupby("roster").n_blocks.sum().ne(4300).any() or raw.groupby("roster").n_epochs.sum().ne(45723).any():
        raise ValueError("Raw window/candidate counts do not match D's audit")

    rng = np.random.default_rng(20261201)
    nights = rng.integers(len(records), size=(10000, len(records), 1))
    rosters = rng.integers(len(ROSTERS), size=(10000, 1, len(ROSTERS)))

    def matrix(cell, column):
        return frame[frame.cell == cell].pivot(index="record", columns="roster", values=column).loc[records, list(ROSTERS)].to_numpy()

    def summary(x):
        samples = x[nights, rosters].mean(axis=(1, 2))
        return {"estimate": float(x.mean()), "ci95": np.quantile(samples, [.025, .975]).tolist(),
                "roster_means": dict(zip(map(str, ROSTERS), x.mean(axis=0).tolist()))}

    out = {"nights": len(records), "rosters": len(ROSTERS), "cells": {}}
    for cell in ("C0", "C1", "C2", "C3"):
        out["cells"][cell] = {arm: {"macro": float(matrix(cell, arm).mean()),
                                  "class_f1": {s: float(matrix(cell, f"{arm}_{s}").mean()) for s in CLASS_NAMES}}
                              for arm in ("zero", "random", "cover", "fixed_cover")}
        out["cells"][cell]["cover_minus_random_delta30"] = summary(matrix(cell, "delta30"))
        out["cells"][cell]["median_common_epochs"] = float(frame.loc[frame.cell == cell, "mask_median"].median())
    out["primary_change"] = summary(matrix("C3", "delta30") - matrix("C0", "delta30"))
    out["main_effects_and_interaction"] = {}
    for column in ("zero", "random", "cover", "delta30"):
        c0, c1, c2, c3 = (matrix(f"C{i}", column) for i in range(4))
        out["main_effects_and_interaction"][column] = {
            "scaling": summary(((c2 - c0) + (c3 - c1)) / 2),
            "hmm": summary(((c1 - c0) + (c3 - c2)) / 2),
            "interaction": summary((c3 - c2) - (c1 - c0)),
        }
    out["fixed_raw_cover_C2_minus_C0"] = summary(matrix("C2", "fixed_cover") - matrix("C0", "fixed_cover"))
    out["fixed_raw_cover_C3_minus_C0"] = summary(matrix("C3", "fixed_cover") - matrix("C0", "fixed_cover"))
    out["n_cover_changed_after_scaling"] = int((matrix("C2", "cover_start") != matrix("C0", "cover_start")).sum())
    out["raw_baseline_drift_from_D_pp"] = out["cells"]["C0"]["cover_minus_random_delta30"]["estimate"] - 2.88
    scales = []
    for record in records:
        with np.load(args.features / f"{record}.npz", allow_pickle=False) as data:
            scales.append({"record": record, "target_eeg_uv": data["target_uv"][0], "target_eog_uv": data["target_uv"][1],
                           "eeg_factor": data["factor"][0], "eog_factor": data["factor"][1]})
    frame.to_csv(args.results / "per_night_roster.csv", index=False)
    pd.DataFrame(scales).to_csv(args.results / "scales.csv", index=False)
    (args.results / "summary.json").write_text(json.dumps(out, indent=2, allow_nan=False))
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
