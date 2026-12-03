"""Audit physical inputs and prepare unchanged external time axes."""
import argparse
from collections import Counter
import importlib.metadata
import json
from pathlib import Path
import sys

import h5py
import mne
import numpy as np
from scipy.signal import resample_poly
import torch
import yasa

from inputs import (CFG, DOD, HERE, HMC_FEATURE, HMC_MAP, HMC_RAW, INDEX, K1, REPLAY,
                    WORK, annotations, derived_edf, digest, signal_mask, source_tables, write)

sys.path.insert(0, str(HERE.parent / "dod_external_C_20261203"))
from prepare import inspect, signals

YASA_MODEL = yasa.__path__[0] + "/classifiers/clf_eeg+eog_lgb_0.5.0.joblib"


def to_raw(volts, fs):
    return mne.io.RawArray(volts, mne.create_info(["EEG", "EOG"], fs, ["eeg", "eog"]),
                          verbose="ERROR")


def dod_signal(path):
    cohort = path.name.split("_", 1)[0]
    with h5py.File(path) as record:
        paths, samples = inspect(record, cohort)
        descriptors = {r["path"]: r for r in json.loads(record.attrs["description"])}
        per = 250 * 30
        n = samples // per
        ch = [record[key][:n * per].astype(np.float64) for key in paths]
        volts = np.stack((sum(ch[:-2]), ch[-2] - ch[-1])) * 1e-6
        valid = signal_mask(volts, 250)
        units = [descriptors[key]["unit"] for key in paths]
    return volts, 250, valid, units


def hmc_signal(record, old):
    volts, fs, clock, units = derived_edf(HMC_RAW / f"{record}.edf", "hmc")
    n = volts.shape[1] // (fs * 30)
    y = annotations(HMC_RAW / f"{record}_sleepscoring.edf", n, clock, HMC_MAP)
    valid = signal_mask(volts, fs)
    lo, hi = old["window"]
    assert len(old["raw"]) == n
    np.testing.assert_array_equal(y[lo:hi], old["labels"][lo:hi])
    assert valid[lo:hi].all(), record
    return volts, fs, valid, units


def yasa_predict(volts, fs, valid):
    # Keep native samples on the full timeline. Only invalid epochs become zero placeholders.
    used = volts.copy()
    used.reshape(2, -1, fs * 30)[:, ~valid] = 0
    stager = yasa.SleepStaging(to_raw(used, fs), eeg_name="EEG", eog_name="EOG")
    path = Path(YASA_MODEL)
    locked = json.loads((HERE / "acceptance.json").read_text())
    assert digest(path) == locked["yasa"]["sha256"]
    pred = stager.predict(path_to_model=str(path)).as_int().to_numpy(dtype=np.int8)
    assert len(pred) == len(valid) and np.isin(pred, range(5)).all()
    pred[~valid] = -1
    return pred


def amplitude(volts, fs):
    raw = to_raw(volts, fs)
    mne_volts = raw.get_data(start=0, stop=fs * 10)
    internal_uv = raw.get_data(start=0, stop=fs * 10, units={"eeg": "uV", "eog": "uV"})
    np.testing.assert_allclose(internal_uv, mne_volts * 1e6, rtol=1e-13)
    return dict(mne_v_p01_p99=np.percentile(mne_volts, (1, 99), axis=1).T.tolist(),
                mne_uv_p01_p99=np.percentile(internal_uv, (1, 99), axis=1).T.tolist())


def preflight():
    data, _, pool, sha = source_tables()
    parent = HERE.parent / "strong_kmeans_C_20261202"
    references = json.loads((parent / "inputs.json").read_text())
    assert references["checkpoints"] == {str(s): digest(K1 / f"seed_{s}.pt") for s in CFG["seeds"]}
    for path in (INDEX, REPLAY, K1 / "d_lock/04_calibrate.py", K1 / "d_lock/dev50_records.txt"):
        assert digest(path) == references[str(path.relative_to(K1.parents[1]))], path
    hmc_checks = []
    for record in (K1 / "d_lock/dev50_records.txt").read_text().split():
        path = HMC_FEATURE / f"{record}.npz"
        assert digest(path) == references[str(path.relative_to(K1.parents[1]))]
        with np.load(path) as old:
            volts, fs, valid, units = hmc_signal(record, old)
            lo, hi = map(int, old["window"])
            hmc_checks.append((len(valid), hi - lo))
    dod = {}
    for cohort in ("dodo", "dodh"):
        path = sorted((DOD / "local_h5").glob(cohort + "_*.h5"))[0]
        volts, fs, valid, units = dod_signal(path)
        with h5py.File(path) as record:
            orig, orig_valid = signals(record, cohort)
        verify = volts.copy()
        verify.reshape(2, -1, fs * 30)[:, ~valid] = 0
        legacy = resample_poly(verify * 1e6, 2, 5, axis=-1).reshape(2, len(valid), 3000).transpose(1, 0, 2)
        np.testing.assert_array_equal(valid, orig_valid)
        np.testing.assert_allclose(legacy, orig, rtol=1e-6, atol=1e-8)
        dod[cohort] = dict(hdf5_units=units, sampling_hz=fs, complete_epochs=len(valid),
                           valid_epochs=int(valid.sum()), **amplitude(volts, fs))
    packages = {pkg: importlib.metadata.version(pkg) for pkg in
                ("numpy", "pandas", "scipy", "h5py", "mne", "yasa", "lightgbm", "torch")}
    assert yasa.__version__ == CFG["yasa"]
    local_smoke = json.loads((WORK / "engineering/seed_0.json").read_text())[0]
    smoke = {field: local_smoke[field] for field in
             ("train_seconds", "validation_seconds", "labels", "sequences", "peak_gpu_mib")}
    write(WORK / "acceptance.json", dict(source=dict(manifest_sha256=sha, index_sha256=digest(INDEX),
          split_subjects=[len(pool[key]) for key in ("subjects", "development", "test")],
          train_nights=90, train_labels=112626, dev_nights=32,
          dev_labels=int((data[data.subject_id.isin(pool["development"])].y_true >= 0).sum()),
          smoke_nights=2), smoke=smoke,
          hmc=dict(nights=len(hmc_checks), full_signal_epochs=sum(n for n, _ in hmc_checks),
                   common_protocol_window_epochs=sum(n for _, n in hmc_checks),
                   checked_physical_channels=3, sampling_hz=256, source_unit="µV"),
          dod_blind_inputs=dod, replay_sha256=digest(REPLAY), gpu=torch.cuda.get_device_name(0),
          k1_checkpoints=references["checkpoints"], runtime=packages,
          yasa=dict(filename=Path(YASA_MODEL).name, sha256=digest(Path(YASA_MODEL)))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["preflight"])
    parser.parse_args()
    preflight()
