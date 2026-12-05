"""D（12-05）：YASA 固定 EEG+EOG 分类器的逐段 5 类概率（HMC-50 + 回放用的 Sleep-EDF 夜）。

在独立的 conda 环境 `yasa` 里运行（yasa 0.8.1、lightgbm 4.7.0、numpy 2.4.6、pandas 3.1.2、mne 1.13.2，与 C 的 acceptance.json 一致）。
输入处理逐行照搬 C 的 exp/seqsleepnet-yasa-20261204（inputs.py::derived_edf / signal_mask，external.py::yasa_predict）：
  HMC：F4-M1 / (E1-M2)-(E2-M2)，256 Hz，整段记录，单位 V，不预滤波；无效段置 0 占位，预测后记为 -1。
  Sleep-EDF：Fpz-Cz / 水平 EOG，100 Hz，只取 K1 索引的 [首段, 末段+1) 区间（与 C 的 source.py 相同），YASA 的逐晚标准化在这个区间上做。
唯一的改动：除 argmax 外，同时保存 predict() 返回的 Hypnogram.proba（列顺序统一为 W,N1,N2,N3,REM）。
自检：proba 的 argmax 必须与 predict() 的整数标签逐段一致。
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import yasa

HOME = Path.home()
HMC_RAW = HOME / "sleep_project/week4/big/hmc_v11_raw_dev50"
SEDF_RAW = HOME / "sleep_project/week4/big/sleepedf_raw"
W6_INDEX = HOME / "sleep_project/week4/big/shared_cache/W6_D_main30k_l10_12_v01/index.csv"
REPLAY = HOME / "sleep_project/week4/big/b_anchor_v02/replay_index.csv.gz"
DEV50 = HOME / "sleep_project/week6/tta_pilot/meta/dev50_records.txt"
ROSTERS = (1, 5, 9, 13, 17, 21, 26, 30)
STEPS = 200
YASA_MODEL = Path(yasa.__path__[0]) / "classifiers/clf_eeg+eog_lgb_0.5.0.joblib"
YASA_SHA = "86d726a3e6aa6195197ffbc9765f5e194c74358295ef331998c21f8badcebcc3"
RUNTIME = {"numpy": "2.4.6", "pandas": "3.1.2", "mne": "1.13.2", "yasa": "0.8.1", "lightgbm": "4.7.0"}
COLS = {"WAKE": 0, "W": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4, "R": 4}
INT_MAP = {"WAKE": 0, "W": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4, "R": 4}


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def derived_edf(path, kind, lo=0, hi=None):
    # 照搬 C 的 inputs.py::derived_edf
    if kind == "source":
        channels, fs = ("EEG Fpz-Cz", "EOG horizontal"), 100
    else:
        channels, fs = ("EEG F4-M1", "EOG E1-M2", "EOG E2-M2"), 256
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
    if kind == "hmc":
        volts = np.stack((volts[0], volts[1] - volts[2]))
    return volts, fs


def signal_mask(volts, fs):
    epochs = volts.reshape(2, -1, fs * 30)
    return np.isfinite(epochs).all(axis=(0, 2)) & (np.ptp(epochs, axis=2) > 0).all(axis=0)


def yasa_proba(volts, fs, valid):
    # 照搬 C 的 external.py::yasa_predict，另取 proba
    used = volts.copy()
    used.reshape(2, -1, fs * 30)[:, ~valid] = 0
    raw = mne.io.RawArray(used, mne.create_info(["EEG", "EOG"], fs, ["eeg", "eog"]), verbose="ERROR")
    hyp = yasa.SleepStaging(raw, eeg_name="EEG", eog_name="EOG").predict(path_to_model=str(YASA_MODEL))
    pred = hyp.as_int().to_numpy(dtype=np.int8)
    pr = hyp.proba
    P = np.zeros((len(pr), 5))
    for c in pr.columns:
        P[:, COLS[str(c).upper()]] = pr[c].to_numpy()
    if len(pred) != len(valid) or not np.isin(pred, range(5)).all():
        raise RuntimeError("unexpected YASA output length or labels")
    # 自检：as_int 的编码与 proba 的 argmax 一致（W,N1,N2,N3,REM = 0..4）
    if not np.array_equal(P.argmax(1), pred):
        raise RuntimeError(f"proba argmax != predict on {(P.argmax(1) != pred).sum()} epochs")
    pred = pred.copy()
    pred[~valid] = -1
    return P.astype(np.float64), pred


def job_hmc(args):
    rec, out = args
    target = out / "hmc" / f"{rec}.npz"
    if target.exists():
        return rec, "cached"
    volts, fs = derived_edf(HMC_RAW / f"{rec}.edf", "hmc")
    valid = signal_mask(volts, fs)
    P, pred = yasa_proba(volts, fs, valid)
    np.savez(target.with_suffix(".tmp.npz"), proba=P, pred=pred, valid=valid)
    target.with_suffix(".tmp.npz").replace(target)
    return rec, f"{len(pred)} epochs, invalid {int((~valid).sum())}"


def job_sedf(args):
    rec, lo, hi, psg, out = args
    target = out / "sleepedf" / f"{rec}.npz"
    if target.exists():
        return rec, "cached"
    volts, fs = derived_edf(SEDF_RAW / psg, "source", lo, hi)
    valid = signal_mask(volts, fs)
    P, pred = yasa_proba(volts, fs, valid)
    np.savez(target.with_suffix(".tmp.npz"), proba=P, pred=pred, valid=valid, lo=lo)
    target.with_suffix(".tmp.npz").replace(target)
    return rec, f"span [{lo},{hi}), invalid {int((~valid).sum())}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", default="", help="pilot: comma list of HMC records (Sleep-EDF nights skipped)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    import importlib.metadata as md
    import lightgbm
    have = {"numpy": np.__version__, "pandas": pd.__version__, "mne": mne.__version__,
            "yasa": yasa.__version__, "lightgbm": lightgbm.__version__}
    if have != RUNTIME:
        fail(f"runtime mismatch vs C's acceptance.json: {have}")
    if digest(YASA_MODEL) != YASA_SHA:
        fail("YASA classifier sha256 mismatch")
    out = Path(a.out)
    (out / "hmc").mkdir(parents=True, exist_ok=True)
    (out / "sleepedf").mkdir(parents=True, exist_ok=True)

    recs = DEV50.read_text().split()
    if len(recs) != 50:
        fail("dev50 list must have 50 records")
    if a.records:
        recs = [r for r in recs if r in a.records.split(",")]
    jobs_h = [(r, out) for r in recs]

    jobs_s = []
    if not a.records:
        sums = {Path(n).name: h for h, n in (l.split() for l in (SEDF_RAW / "SHA256SUMS.txt").read_text().splitlines())}
        rp = pd.read_csv(REPLAY)
        rp = rp[rp.roster.isin(ROSTERS) & (rp.step < STEPS)]
        idx = pd.read_csv(W6_INDEX, usecols=["record_id", "epoch_index"])
        span = idx[idx.record_id.isin(rp.record_id.unique())].groupby("record_id").epoch_index.agg(["min", "max"])
        for rec, (lo, hi) in span.iterrows():
            psg = [n for n in sums if n.startswith(rec) and n.endswith("-PSG.edf")]
            if len(psg) != 1 or not (SEDF_RAW / psg[0]).exists():
                fail(f"missing Sleep-EDF PSG for {rec}")
            if digest(SEDF_RAW / psg[0]) != sums[psg[0]]:
                fail(f"sha256 mismatch for {psg[0]}")
            jobs_s.append((rec, int(lo), int(hi) + 1, psg[0], out))
        print(f"Sleep-EDF replay nights: {len(jobs_s)}", flush=True)

    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for rec, msg in ex.map(job_hmc, jobs_h):
            print(f"HMC {rec}: {msg}", flush=True)
        for rec, msg in ex.map(job_sedf, jobs_s):
            print(f"Sleep-EDF {rec}: {msg}", flush=True)
    (out / "receipt.json").write_text(json.dumps(dict(runtime=have, yasa_model_sha256=YASA_SHA,
                                                      hmc=len(jobs_h), sleepedf=len(jobs_s)), indent=1) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
