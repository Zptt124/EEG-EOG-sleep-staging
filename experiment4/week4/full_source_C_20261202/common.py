"""Shared local inputs and the locked D replay helpers."""
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["EEG_PROJECT"])
OUT = Path(os.environ["EEG_RUN"])
DATA = ROOT / "experiment3/deliveries/d-w6-shared-cache-v01-20261126/full"
ASSETS = ROOT / "output/whole_night_anchor_c_20261201/assets"
FEATURES = ROOT / "output/c_strong_start_20261201/features"
D = ROOT / "output/c_full_source_20261202/d_lock"
spec = importlib.util.spec_from_file_location("validity", D / "05_validity.py")
V = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V)
ROSTERS = (1, 5, 9, 13, 17, 21, 26, 30)


def load_source():
    idx = pd.read_csv(DATA / "index.csv")
    x = np.concatenate([np.load(DATA / f"{mod}_std.npy", mmap_mode="r")
                        for mod in ("eeg", "eog")], axis=1)
    pos = {(r, e): i for i, (r, e) in enumerate(zip(idx.record_id, idx.epoch_index))}
    return idx, x, pos


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
