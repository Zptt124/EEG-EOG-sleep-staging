"""Frozen inputs and 30-second indexing shared by source and external cohorts."""
import hashlib
import json
import os
from pathlib import Path

import mne
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["EEG_PROJECT"])
WORK = Path(os.environ["EEG_SEQ_RUN"])
CFG = json.loads((HERE / "config.json").read_text())
K1 = ROOT / "output/c_full_source_20261202"
HMC_FEATURE = ROOT / "output/c_strong_start_20261201/features"
HMC_RAW = ROOT / "output/sleep_edf_hmc_confirmation_20261130/raw"
HMC_OLD = ROOT / "output/c_strong_layout_20261203"
DOD = ROOT / "output/c_dod_external_20261203"
INDEX = ROOT / "experiment3/deliveries/d-w6-shared-cache-v01-20261126/full/index.csv"
SOURCE = ROOT / "output/budget_unlabeled_window_c_20261128/source"
SOURCE_FILES = ROOT / "tmp/c_w4_xmodal_review_20261119/manifests/dataset_manifest.csv"
REPLAY = ROOT / "output/whole_night_anchor_c_20261201/assets/replay_index.csv.gz"
EDF_MAP = {f"Sleep stage {name}": y for name, y in zip("W1234R", (0, 1, 2, 3, 3, 4))}
HMC_MAP = {f"Sleep stage {name}": y for y, name in enumerate(("W", "N1", "N2", "N3", "R"))}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf8")
    pending.replace(path)


def source_tables():
    archive = HERE.parent / "full_source_C_20261202/results/source_pool.json"
    pool = json.loads(archive.read_text())
    assert pool == json.loads((K1 / "source_pool.json").read_text())
    groups = [set(pool[key]) for key in ("subjects", "development", "test")]
    train, dev, test = groups
    assert list(map(len, groups)) == [46, 16, 16]
    assert len(train | dev | test) == 78
    data = pd.read_csv(INDEX)
    assert not data.duplicated(["record_id", "epoch_index"]).any()
    kept = data[data.subject_id.isin(train) & (data.y_true >= 0)]
    nights = [(r, g.subject_id.iloc[0], len(g)) for r, g in kept.groupby("record_id")]
    assert nights == [(n["record"], n["subject"], n["labels"]) for n in pool["nights"]]
    assert len(nights) == 90 and len(kept) == 112626
    assert np.bincount(kept.y_true, minlength=5).tolist() == pool["class_counts"]
    find = pd.read_csv(SOURCE_FILES).set_index("record_id", verify_integrity=True)
    data = data[data.subject_id.isin(train | dev)].copy()
    assert set(data.subject_id) == train | dev
    assert all(find.at[r, "subject_id"] == s for r, s in data[["record_id", "subject_id"]].drop_duplicates().itertuples(index=False, name=None))
    return data, find, pool, digest(archive)


def derived_edf(path, kind, lo=0, hi=None):
    if kind == "source":
        channels = ("EEG Fpz-Cz", "EOG horizontal")
        fs = 100
    else:
        channels = ("EEG F4-M1", "EOG E1-M2", "EOG E2-M2")
        fs = 256
    with mne.io.read_raw_edf(path, preload=False, verbose="ERROR") as raw:
        names = {n.upper().replace(" ", "").replace("/", "-"): n for n in raw.ch_names}
        selected = [names[n.upper().replace(" ", "")] for n in channels]
        assert raw.info["sfreq"] == fs
        units = [raw._orig_units[n] for n in selected]
        assert all(u in {"µV", "uV", "μV"} for u in units), units
        per = fs * 30
        hi = raw.n_times // per if hi is None else hi
        assert hi * per <= raw.n_times and 0 <= lo < hi
        volts = raw.get_data(picks=selected, start=lo * per, stop=hi * per)
        clock = raw.info["meas_date"]
    if kind == "hmc":
        volts = np.stack((volts[0], volts[1] - volts[2]))
    return volts, fs, clock, units


def annotations(path, n, clock, classes):
    ann = mne.read_annotations(path)
    assert ann.orig_time is None or clock == ann.orig_time, path.name
    y = np.full(n, -1, dtype=np.int8)
    for onset, duration, label in zip(ann.onset, ann.duration, ann.description):
        key = label.split("@@")[0].strip()
        if key not in classes:
            continue
        start, finish = np.rint(np.asarray([onset, onset + duration]) / 30).astype(int)
        assert abs(onset - 30 * start) < .02 and abs(onset + duration - 30 * finish) < .02, (path, onset, duration)
        assert start >= 0 and (y[start:finish] == -1).all()
        y[start:finish] = classes[key]
    return y


def signal_mask(volts, fs):
    epochs = volts.reshape(2, -1, fs * 30)
    return np.isfinite(epochs).all(axis=(0, 2)) & (np.ptp(epochs, axis=2) > 0).all(axis=0)


def runs(mask):
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return zip(edges[::2], edges[1::2])


def window_positions(valid):
    """Return contextual inputs and absolute positions owned by each window."""
    length = CFG["sequence_epochs"]
    inputs, owned = [], []
    for lo, hi in runs(valid):
        for first in range(lo, hi, length):
            start = min(first, max(lo, hi - length))
            idx = np.minimum(np.arange(start, start + length), hi - 1)
            owner = np.where((np.arange(start, start + length) >= first)
                             & (np.arange(start, start + length) < hi), idx, -1)
            inputs.append(idx)
            owned.append(owner)
    if not inputs:
        raise ValueError("No valid continuous signal positions")
    assert np.array_equal(np.concatenate(owned)[np.concatenate(owned) >= 0], np.flatnonzero(valid))
    return np.stack(inputs), np.stack(owned)


def spectrogram(volts, fs, valid):
    from physioex.data.presets import seqsleepnet_pipeline

    filt, resample, stft = seqsleepnet_pipeline().compile(fs).steps
    assert resample.fs_out == 100
    per = fs * 30
    spectra = np.zeros((len(valid), 2, 29, 129), dtype=np.float16)
    for lo, hi in runs(valid):
        for ch, channel in enumerate(volts):
            uv = channel[lo * per:hi * per] * 1e6
            epochs = resample.apply(filt.apply(uv)).reshape(hi - lo, 3000)
            spectra[lo:hi, ch] = stft.apply(epochs)
    assert np.isfinite(spectra).all()
    return spectra
