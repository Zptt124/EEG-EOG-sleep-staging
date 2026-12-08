"""D（12-08）：DOD 80 晚的 YASA 逐段 5 类概率 + 五位专家标签（评分者风格适配，DOD 版；由 C 执行）。

在 conda 环境 `yasa` 里运行（yasa 0.8.1、h5py）。
- 信号：照搬 C 的 seqsleepnet_yasa_20261204/external.py::dod_signal 与 dod_external_C_20261203/prepare.py::inspect
  （DOD-H：F4_M1；DOD-O：F4_O2 + O2_M1 = F4-M1；EOG = EOG1 − EOG2；250 Hz；µV → V）。
- YASA：clf_eeg+eog_lgb_0.5.0（sha256 86d726a3…），整晚输入，无效段置 0；proba 的 argmax 必须与 predict() 一致。
- 专家标签：dreem-learning-evaluation（commit 1e4c142d）scorers/<cohort>/scorer_{1..5}/<record>.json。
  12-09 修订：Zenodo 版 h5 的 hypnogram 只覆盖专家标注中的一段（C 报告首晚：信号与 h5 共识 861 段，专家标注 1012 段；
  D 取同一晚核对，h5 共识 = 专家标注第 150–1010 段的官方共识，100% 一致）。对齐分两步：
  (1) 官方共识：照搬 evaluation.py::ResultsEvaluation，在“所有专家都 >= 0”的窗口内，本晚按 soft agreement 排名，
      取前 4 位（去掉最不一致的一位）多数票，平票取排名第一者；
  (2) 在窗口内滑动；每个候选偏移都在截取段上重新排名、建共识（官方对 3 晚 DOD-H 另按关灯/开灯裁剪，排名在裁剪后的段上做），
      找与 h5 hypnogram 最一致的偏移，再按作者的居中补齐规则对齐到信号段数（与 C 的 README 相同）。
- 门槛（不过就 exit 1）：每晚 5 位专家长度相同；每晚最佳偏移的一致率 >= 0.99 且比次佳高 >= 0.02；
  全部晚合计一致率 >= 99%。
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


def dreem_window(Ysc):
    # 照搬 evaluation.py::ResultsEvaluation 的裁剪：所有专家都 >= 0 的首末段之间
    lo = max(int(np.flatnonzero(h >= 0)[0]) for h in Ysc)
    hi = len(Ysc[0]) - max(int(np.flatnonzero(h[::-1] >= 0)[0]) for h in Ysc)
    return lo, hi


def official_consensus(Yw):
    # 照搬 ResultsEvaluation：本晚按 soft agreement 给 5 位专家排名，取前 N−1 位（去掉最不一致的一位）建共识，平票取排名第一者
    rank = sorted(range(len(Yw)), key=lambda s: -soft_agreement(Yw[s], [Yw[t] for t in range(len(Yw)) if t != s]))
    return build_consensus([Yw[s] for s in rank[:-1]]), rank


def align(Ysc, cons, n, rec):
    """Zenodo 版 h5 的 hypnogram 只覆盖专家标注的一段（例：开头少 150 段）。在 Dreem 裁剪窗口内滑动，
    找与 h5 共识最一致的偏移；要求最佳一致率 >= 0.99，且比次佳高 >= 0.02。之后再按作者的居中补齐规则对齐到信号段数 n。"""
    lo, hi = dreem_window(Ysc)
    Yw = Ysc[:, lo:hi]
    L = len(cons)
    if L > Yw.shape[1]:
        raise RuntimeError(f"{rec}: h5 hypnogram {L} longer than scorer window {Yw.shape[1]}")
    # 官方在最终裁剪段上排名（README 里有 3 晚 DOD-H 另按关灯/开灯裁剪），所以每个候选偏移都在该段上重新排名、建共识
    scores, cands = [], []
    for o in range(Yw.shape[1] - L + 1):
        oc, rank = official_consensus(Yw[:, o:o + L])
        m = (cons >= 0) & (oc >= 0)
        scores.append(float((oc[m] == cons[m]).mean()) if m.any() else 0.0)
        cands.append((oc, rank, int(m.sum()), int((oc[m] == cons[m]).sum())))
    order = np.argsort(scores)[::-1]
    best, o = scores[order[0]], int(order[0])
    second = scores[order[1]] if len(order) > 1 else 0.0
    if best < 0.99 or best - second < 0.02:
        raise RuntimeError(f"{rec}: label offset not identifiable (best {best:.4f} at {o}, second {second:.4f})")
    oc, rank, n_m, n_ok = cands[o]
    Yc = Yw[:, o:o + L]
    d = n - L
    if d < 0 or d % 2:
        raise RuntimeError(f"{rec}: signal epochs {n} vs hypnogram {L} cannot be centred")
    Y = np.full((5, n), -1, dtype=np.int8)
    Y[:, d // 2: d // 2 + L] = Yc
    C = np.full(n, -1, dtype=np.int8)
    C[d // 2: d // 2 + L] = cons
    agree = (n_ok, n_m)
    info = dict(window=(lo, hi), offset=o, best=best, second=second, pad=d, excluded_scorer=rank[-1] + 1)
    return Y, C, agree, info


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
    Y, C, agree, info = align(Ysc, cons, n, rec)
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
    return rec, agree, (f"{n} epochs, invalid {int((~valid).sum())}, scorer window {info['window']}, offset {info['offset']}, "
                        f"match {info['best']:.4f} (second {info['second']:.4f}), pad {info['pad']}, excluded scorer {info['excluded_scorer']}")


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
        jobs = [(p, cohort, Ys[r], None, out) for r, p in sorted(recs.items())]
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
