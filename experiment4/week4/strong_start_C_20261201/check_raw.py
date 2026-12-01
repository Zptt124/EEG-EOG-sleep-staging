"""Verify that a rebuilt raw control matches the archived experiment."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import PILOT


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    rows = sorted(args.results.glob("r??_SN*.csv"))
    frame = pd.concat([pd.read_csv(path) for path in rows], ignore_index=True)
    source = pd.read_csv(PILOT.parent / "results/pilot/per_roster_subject_raw.csv")
    compared = frame[frame.cell == "C0"].merge(source, on=["record", "roster"], validate="one_to_one")
    if len(compared) * 4 != len(frame):
        raise ValueError("Incomplete raw audit")
    if not np.isfinite(frame[["zero", "random", "cover", "delta30"]]).all().all():
        raise ValueError("Nonfinite score")
    if not compared.n_epochs.eq(compared.n_centres).all() or not compared.n_blocks_x.eq(compared.n_blocks_y).all():
        raise ValueError("C0 time grid differs from archived D pilot")
    print(f"Compared {len(compared)} raw roster-night pairs", flush=True)
    for new, old in (("zero", "base"), ("random", "calib_random"), ("cover", "calib_cover")):
        abs_error = (compared[new] - compared[old]).abs()
        print(f"{new}: mean absolute drift={abs_error.mean():.6f} pp, max={abs_error.max():.6f} pp", flush=True)
        if abs_error.mean() > 0.02 or abs_error.max() > 0.5:
            raise ValueError("Raw score drift exceeds numerical reproduction tolerance")


if __name__ == "__main__":
    main()
