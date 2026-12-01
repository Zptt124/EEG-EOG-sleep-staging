"""D 小试验：HMC 原 50 人（开发用）两版特征——原始 / 测试时频谱对齐（Temporal Monge Alignment, TMA）。

信号：EEG = F4-M1，EOG = E1-M2 − E2-M2，µV，256 Hz → resample_poly(25,64) 到 100 Hz（与 C 的 HMC 处理一致）。
TMA（逐晚、逐通道，不用标签）：
  源参考 = Sleep-EDF 训练池记录的 Welch PSD（nperseg=256 @100 Hz）的 Wasserstein 质心：P_bar = (mean_i sqrt(P_i))^2
  目标 PSD = 该晚关灯–开灯窗口内连续信号的 Welch PSD
  滤波器 H(f) = sqrt(P_bar / P_target)，冲激响应 = fftshift(irfft(H, 256))，对整晚连续信号卷积（same）
特征：W4 主实验 30k EMA、t=1、第 10–12 层、1 秒 std 池化（与共享缓存 09_extract_shared_cache.py 完全相同）。
输出 <out>/<variant>.npz：<rec>_x [n,384] float32、<rec>_y [n] int8（-1 未评分）、<rec>_win [start, stop)。
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, resample_poly, welch

SRC = Path.home() / "sleep_project/week4/exp_d_pretrain/src"
sys.path.insert(0, str(SRC))
import w4d_common as C  # noqa: E402

_spec = importlib.util.spec_from_file_location("w4_extract", SRC / "04_extract_features.py")
X = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(X)

STAGES = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3, "Sleep stage R": 4}
NPERSEG = 256
LAYERS = (10, 11, 12)
CKPT_SHA = "21c8514ea7761ef383d70b3e26ac19ea33ad0e7ccacfe690812ad359b0118e5b"


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def psd(x):
    f, p = welch(x, fs=100, nperseg=NPERSEG, noverlap=NPERSEG // 2, window="hann")
    return p


def source_barycenter(records):
    roots = [[], []]
    for rec in records:
        z = np.load(C.DATA / f"{rec}.npz", allow_pickle=False)
        s = z["signal"]                         # [n, 2, 3000] µV @100 Hz（已裁剪的睡眠窗口）
        for m in range(2):
            roots[m].append(np.sqrt(psd(s[:, m, :].reshape(-1))))
    return np.stack([np.mean(r, 0) ** 2 for r in roots])          # [2, 129]


def tma_filter(p_bar, p_t):
    H = np.sqrt(p_bar / np.maximum(p_t, 1e-12))
    return np.fft.fftshift(np.fft.irfft(H, n=NPERSEG))


def load_hmc(raw, rec):
    import mne
    r = mne.io.read_raw_edf(raw / f"{rec}.edf", verbose="ERROR")
    names = {n.upper().replace(" ", "").replace("/", "-"): n for n in r.ch_names}
    pk = [names.get(k) for k in ("EEGF4-M1", "EOGE1-M2", "EOGE2-M2")]
    if None in pk or r.info["sfreq"] != 256:
        fail(f"{rec}: unexpected channels or sampling rate")
    n = r.n_times // (256 * 30)
    s = r.get_data(picks=pk, stop=n * 256 * 30) * 1e6
    sig = np.stack((s[0], s[1] - s[2]))
    sig100 = resample_poly(sig, 25, 64, axis=-1)                   # [2, n*3000]
    ann = mne.read_annotations(raw / f"{rec}_sleepscoring.edf")
    y = np.full(n, -1, np.int8)
    lo = ln = None
    for o, d, desc in zip(ann.onset, ann.duration, ann.description):
        key = desc.split("@@")[0].strip()
        if key in STAGES:
            f0, c = int(round(o / 30)), int(round(d / 30))
            y[f0:f0 + c] = STAGES[key]
        elif key.lower() == "lights off":
            lo = o
        elif key.lower() == "lights on":
            ln = o
    if lo is None or ln is None:
        fail(f"{rec}: missing lights markers")
    win = (int(np.ceil(lo / 30 - 1e-9)), min(int(np.floor(ln / 30 + 1e-9)), n))
    return sig100, y, win


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--records", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-epochs", type=int, default=32)
    a = ap.parse_args()
    import torch
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    recs = [r.strip() for r in open(a.records) if r.strip()]
    # 源参考：Sleep-EDF 训练池全部记录（不读测试集）
    split = C.split_records()
    src_recs = sorted(r for r, (s, sp) in split.items() if sp == "train" and (C.DATA / f"{r}.npz").exists())
    p_bar = source_barycenter(src_recs)
    np.save(out / "source_barycenter_psd.npy", p_bar)
    print(f"source barycenter from {len(src_recs)} Sleep-EDF train-pool records", flush=True)

    ckpt = C.RUNS_BIG / "W4_D_main_m64x12_seed0_v01" / "ckpt_step30000.pt"
    if C.sha256_file(ckpt) != CKPT_SHA:
        fail("checkpoint sha mismatch")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model, _, _ = X.load_model(ckpt, "ema_model")
    model = model.cuda()
    d = model.d_model
    cols = slice((LAYERS[0] - 1) * d, LAYERS[-1] * d)

    def extract(sig_mod, mi):
        xa = C.transform_uv(sig_mod)
        S = []
        for b in range(0, len(xa), a.batch_epochs):
            x = torch.from_numpy(xa[b:b + a.batch_epochs, None, :]).cuda()
            act, _ = X.gate_activations(model, x, mi, X.DIFFUSION_T)
            s, _ = X.pooled(act, 1)
            S.append(s[:, cols].cpu().numpy())
        return np.concatenate(S)

    res = {"raw": {}, "tma": {}}
    info = {}
    t0 = time.time()
    for i, rec in enumerate(recs):
        sig, y, win = load_hmc(Path(a.raw), rec)
        n = len(y)
        seg = sig[:, win[0] * 3000:win[1] * 3000]
        p_t = np.stack([psd(seg[m]) for m in range(2)])
        variants = {"raw": sig,
                    "tma": np.stack([fftconvolve(sig[m], tma_filter(p_bar[m], p_t[m]), mode="same") for m in range(2)])}
        for v, s in variants.items():
            ep = s.reshape(2, n, 3000).transpose(1, 0, 2).astype(np.float32)
            feats = [extract(ep[:, m, :], m) for m in range(2)]        # 0 = EEG, 1 = EOG
            res[v][f"{rec}_x"] = np.concatenate(feats, 1).astype(np.float32)
            res[v][f"{rec}_y"] = y
            res[v][f"{rec}_win"] = np.array(win)
        info[rec] = dict(n=n, window=list(win), span_raw_eeg=float(np.subtract(*np.percentile(seg[0], [95, 5]))),
                         span_tma_eeg=float(np.subtract(*np.percentile(variants["tma"][0, win[0] * 3000:win[1] * 3000], [95, 5]))))
        print(f"[{i + 1}/{len(recs)}] {rec} n={n} win={win} {time.time() - t0:.0f}s", flush=True)
    for v in res:
        np.savez(out / f"{v}.npz", **res[v])
    (out / "extract_info.json").write_text(json.dumps(dict(records=len(recs), source_records=len(src_recs),
                                                           nperseg=NPERSEG, per_record=info), indent=1))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
