"""D（12-08）：ISRUC-I 82 晚的 YASA 逐段 5 类概率（评分者风格可行性检验 B 部分）。

在 conda 环境 `yasa` 里运行。YASA 调用方式与 ../yasa_start/01_yasa_proba.py::yasa_proba 相同（整晚输入、单位 V、无效段置 0、
proba 的 argmax 必须与 predict() 一致）。信号取 B 的 npz：signal (n,2,3000) µV，100 Hz，通道 0 = F4-A1，通道 1 = (LOC-A2)-(ROC-A1)。
"""
import argparse
import glob
import hashlib
import io
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
import yasa

YASA_MODEL = Path(yasa.__path__[0]) / "classifiers/clf_eeg+eog_lgb_0.5.0.joblib"
YASA_SHA = "86d726a3e6aa6195197ffbc9765f5e194c74358295ef331998c21f8badcebcc3"
COLS = {"WAKE": 0, "W": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4, "R": 4}
LOW_AMP = {1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 15, 16, 18, 22, 24, 26, 40}
FS = 100


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def job(args):
    zp, nm, out = args
    sid = int(Path(nm).stem.split("_")[-1])
    target = out / f"ISRUC_I_{sid:03d}.npz"
    if target.exists():
        return sid, "cached"
    with zipfile.ZipFile(zp) as z:
        d = np.load(io.BytesIO(z.read(nm)))
        sig = d["signal"].astype(np.float64)                     # (n,2,3000) µV
        y1, y2 = d["labels"].astype(np.int8), d["labels_scorer2"].astype(np.int8)
        lo, hi = int(d["lights_off_epoch"]), int(d["lights_on_epoch"])
    valid = np.isfinite(sig).all(axis=(1, 2)) & (np.ptp(sig, axis=2) > 0).all(axis=1)
    volts = sig.transpose(1, 0, 2).reshape(2, -1) * 1e-6
    used = volts.copy()
    used.reshape(2, -1, FS * 30)[:, ~valid] = 0
    raw = mne.io.RawArray(used, mne.create_info(["EEG", "EOG"], FS, ["eeg", "eog"]), verbose="ERROR")
    hyp = yasa.SleepStaging(raw, eeg_name="EEG", eog_name="EOG").predict(path_to_model=str(YASA_MODEL))
    pred = hyp.as_int().to_numpy(dtype=np.int8)
    P = np.zeros((len(hyp.proba), 5))
    for c in hyp.proba.columns:
        P[:, COLS[str(c).upper()]] = hyp.proba[c].to_numpy()
    if len(pred) != len(valid) or not np.array_equal(P.argmax(1), pred):
        raise RuntimeError(f"{sid}: YASA output length or argmax mismatch")
    np.savez(target.with_suffix(".tmp.npz"), proba=P, pred=pred, valid=valid, y1=y1, y2=y2, lo=lo, hi=hi)
    target.with_suffix(".tmp.npz").replace(target)
    return sid, f"{len(pred)} epochs, invalid {int((~valid).sum())}, window [{lo},{hi})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--isruc-release", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    if hashlib.sha256(YASA_MODEL.read_bytes()).hexdigest() != YASA_SHA:
        fail("YASA model sha256 mismatch")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for zp in sorted(glob.glob(str(Path(a.isruc_release) / "ISRUC_I_npz_*.zip"))):
        with zipfile.ZipFile(zp) as z:
            for nm in sorted(n for n in z.namelist() if n.endswith(".npz")):
                sid = int(Path(nm).stem.split("_")[-1])
                if sid != 8 and sid not in LOW_AMP:
                    jobs.append((zp, nm, out))
    if len(jobs) != 82:
        fail(f"{len(jobs)} nights, expected 82")
    with ProcessPoolExecutor(a.workers) as ex:
        for sid, msg in ex.map(job, jobs):
            print(f"ISRUC_I_{sid:03d}: {msg}", flush=True)
    print("DONE 82 nights", flush=True)


if __name__ == "__main__":
    main()
