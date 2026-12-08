"""D（12-08）：DOD 80 晚的 YASA 逐段 5 类概率 + 五位专家标签（评分者风格适配，DOD 版；由 C 执行）。

在 conda 环境 `yasa` 里运行（yasa 0.8.1、h5py）。
- 信号：照搬 C 的 seqsleepnet_yasa_20261204/external.py::dod_signal 与 dod_external_C_20261203/prepare.py::inspect
  （DOD-H：F4_M1；DOD-O：F4_O2 + O2_M1 = F4-M1；EOG = EOG1 − EOG2；250 Hz；µV → V）。
- YASA：clf_eeg+eog_lgb_0.5.0（sha256 86d726a3…），整晚输入，无效段置 0；proba 的 argmax 必须与 predict() 一致。
- 专家标签：dreem-learning-evaluation（commit 1e4c142d）scorers/<cohort>/scorer_{1..5}/<record>.json。
  与信号对齐用作者的居中补齐规则（信号段数 − 标签长度为非负偶数时，两侧各补一半 −1；与 C 的 README 相同）。
- 门槛（不过就 exit 1）：每晚 5 位专家长度相同；h5 内共识 hypnogram 与专家标签长度相同；
  用 Dreem 规则（多数票，平票取本组 soft agreement 最高者）重建的共识与 h5 共识逐段一致率 ≥ 99%（全组合计）。
输出：<out>/<cohort>_<record>.npz，含 proba、pred、valid、Y [5,n]、consensus [n]、y [n]（= h5 共识，供 run_external.py 的
  DOD 锁定确认直接使用）、lo = 0、hi = n；另写 <out>/../dod_subgroups.csv（record,subgroup = DOD-H / DOD-O）。
"""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import mne
import numpy as np
import yasa

YASA_MODEL = Path(yasa.__path__[0]) / "classifiers/clf_eeg+eog_lgb_0.5.0.joblib"
YASA_SHA = "86d726a3e6aa6195197ffbc9765f5e194c74358295ef331998c21f8badcebcc3"
COLS = {"WAKE": 0, "W": 0, "N1": 1, "N2": 2, "N3": 3, "REM": 4, "R": 4}
COHORTS = {"dodo": 55, "dodh": 25}
NO_CONSENSUS = "5d8e93a5-d26a-436d-bc2c-e9527dc92cbf"
EOG = ("signals/eog/EOG1", "signals/eog/EOG2")
DERIVATIONS = {"dodo": ("F4_O2", "O2_M1"), "dodh": ("F4_M1",)}
FS = 250


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def inspect(record, cohort):
    # 照搬 C 的 prepare.py::inspect
    paths = tuple("signals/eeg/" + key for key in DERIVATIONS[cohort]) + EOG
    descriptors = {row["path"]: row for row in json.loads(record.attrs["description"])}
    for path in paths:
        d = descriptors[path]
        if d["fs"] != 250 or d["unit"].lower() not in {"mv", "uv", "µv", "μv"}:
            raise ValueError(f"Unsupported acquisition description for {path}: {d}")
        channel = path.rsplit("/", 1)[-1]
        electrode = {"EOG1": "e1", "EOG2": "e2"}.get(channel, channel.lower().replace("_", ""))
        if d["source_path"].rsplit("/", 1)[-1].lower() != electrode:
            raise ValueError(f"Unexpected polarity or source for {path}: {d}")
    lengths = [record[p].shape for p in paths]
    if any(len(s) != 1 for s in lengths) or len(set(lengths)) != 1:
        raise ValueError(f"Required signals have unequal shape: {lengths}")
    return paths, lengths[0][0]


def build_consensus(ranked):
    # 照搬 dreem-learning-evaluation/evaluation.py::build_consensus_hypnogram
    arr = np.array(ranked) + 1
    n = arr.shape[1]
    prob = np.zeros((6, n))
    for h in arr:
        prob[h, range(n)] += 1
    cons = np.argmax(prob, 0)
    ties = (prob == prob[cons, range(n)]).sum(0) > 1
    cons[ties] = arr[0][ties]
    return cons - 1


def soft_agreement(h, others):
    prob = np.zeros((6, len(h)))
    for o in others:
        prob[np.array(o) + 1, range(len(h))] += 1
    prob = prob / prob.max(0)
    return prob[np.array(h) + 1, range(len(h))].mean()


def job(args):
    path, cohort, Ysc, rank, out = args
    rec = path.stem.removeprefix(cohort + "_")          # 本地文件名可能已带 dodo_/dodh_ 前缀（C 的 local_h5）
    target = out / f"{cohort}_{rec}.npz"
    with h5py.File(path, "r") as record:
        paths, samples = inspect(record, cohort)
        per = FS * 30
        n = samples // per
        ch = [record[k][:n * per].astype(np.float64) for k in paths]
        cons = np.array(record["hypnogram"][:], dtype=int)
    def centre(x, rows):
        d = n - x.shape[-1]
        if d < 0 or d % 2:
            raise RuntimeError(f"{rec}: signal epochs {n} vs label length {x.shape[-1]} cannot be centred")
        z = np.full((rows, n), -1, dtype=np.int8)
        z[:, d // 2: d // 2 + x.shape[-1]] = x
        return z, d

    Y, d = centre(Ysc, 5)
    C = centre(cons[None], 1)[0][0]
    rebuilt = build_consensus([Y[s].astype(int) for s in rank])
    m = (C >= 0) & (rebuilt >= 0)
    agree = (int((rebuilt[m] == C[m]).sum()), int(m.sum()))
    if target.exists():
        return rec, agree, "cached"
    volts = np.stack((sum(ch[:-2]), ch[-2] - ch[-1])) * 1e-6
    ep = volts.reshape(2, -1, per)
    valid = np.isfinite(ep).all(axis=(0, 2)) & (np.ptp(ep, axis=2) > 0).all(axis=0)
    used = volts.copy()
    used.reshape(2, -1, per)[:, ~valid] = 0
    raw = mne.io.RawArray(used, mne.create_info(["EEG", "EOG"], FS, ["eeg", "eog"]), verbose="ERROR")
    hyp = yasa.SleepStaging(raw, eeg_name="EEG", eog_name="EOG").predict(path_to_model=str(YASA_MODEL))
    pred = hyp.as_int().to_numpy(dtype=np.int8)
    P = np.zeros((len(hyp.proba), 5))
    for c in hyp.proba.columns:
        P[:, COLS[str(c).upper()]] = hyp.proba[c].to_numpy()
    if len(pred) != n or not np.array_equal(P.argmax(1), pred):
        raise RuntimeError(f"{rec}: YASA output length or argmax mismatch")
    pred = pred.copy()
    pred[~valid] = -1
    np.savez(target.with_suffix(".tmp.npz"), proba=P, pred=pred, valid=valid, Y=Y, consensus=C, y=C, lo=0, hi=n)
    target.with_suffix(".tmp.npz").replace(target)
    return rec, agree, f"{n} epochs, invalid {int((~valid).sum())}, pad {d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5-dir", required=True, help="folder with <cohort>/<record>.h5 or <cohort>_<record>.h5")
    ap.add_argument("--scorers", required=True, help="dreem-learning-evaluation/scorers")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--records", type=int, default=0, help="smoke test: first N nights per cohort")
    a = ap.parse_args()
    if hashlib.sha256(YASA_MODEL.read_bytes()).hexdigest() != YASA_SHA:
        fail("YASA model sha256 mismatch")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tot_agree, tot_n = 0, 0
    sub_rows = []
    for cohort, expect in COHORTS.items():
        h5 = sorted(p for p in Path(a.h5_dir).rglob("*.h5")
                    if (p.parent.name == cohort or p.name.startswith(cohort + "_")) and NO_CONSENSUS not in p.name)
        recs = {p.stem.removeprefix(cohort + "_"): p for p in h5}
        if len(recs) != expect:
            fail(f"{cohort}: {len(recs)} h5 files, expected {expect}")
        sdir = Path(a.scorers) / cohort
        Ys = {}
        for r in recs:
            hs = [np.array(json.loads((sdir / f"scorer_{s}" / f"{r}.json").read_text()), dtype=int) for s in range(1, 6)]
            if len({len(h) for h in hs}) != 1:
                fail(f"{cohort}/{r}: scorer lengths differ")
            Ys[r] = np.stack(hs)
        sa = {s: np.mean([soft_agreement(Y[s], [Y[t] for t in range(5) if t != s]) for Y in Ys.values()]) for s in range(5)}
        rank = sorted(range(5), key=lambda s: -sa[s])
        print(f"{cohort}: soft-agreement rank {[s + 1 for s in rank]}", flush=True)
        jobs = [(p, cohort, Ys[r], rank, out) for r, p in sorted(recs.items())]
        sub_rows += [f"{cohort}_{r},{'DOD-H' if cohort == 'dodh' else 'DOD-O'}" for r in sorted(recs)]
        if a.records:
            jobs = jobs[: a.records]
        with ProcessPoolExecutor(a.workers) as ex:
            for rec, (ag, nn), msg in ex.map(job, jobs):
                tot_agree, tot_n = tot_agree + ag, tot_n + nn
                print(f"{cohort}_{rec}: {msg}; rebuilt-consensus agreement {ag}/{nn}", flush=True)
    rate = tot_agree / max(tot_n, 1)
    print(f"rebuilt consensus vs h5 consensus: {rate:.5f} ({tot_agree}/{tot_n})", flush=True)
    if rate < 0.99:
        fail("rebuilt consensus agrees < 99% with h5 consensus; check scorer alignment")
    if not a.records:
        (out.parent / "dod_subgroups.csv").write_text("record,subgroup\n" + "\n".join(sub_rows) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
