"""D（12-08）：K 位专家的少量标签"评分者适配"（03_isruc_adapt.py 推广到 K 位专家；DOD 用 K = 5）。

输入：--proba-dir 下每晚一个 npz，含 proba [n,5]、pred [n]、valid [n]、lo、hi，以及
  Y [K,n]（各专家标签，−1 = 不可评分）；没有 Y 时读 y1、y2（ISRUC 旧格式，K = 2）。
规则与 03 相同：v02 引擎（Linear(5,6)）与 bias_only，超参不变；8 套回放名单；每 (名单, 晚) 10 组 60 段随机散点，
种子 SeedSequence([20261208, 51, roster, night_index])，各专家共用同一组位置；评分掩码 = 可评分段去掉标注段 ±1（d1）。
以目标专家 s 为真值：
  Y0、Lin_s、Bias_s；Lin_o / Bias_o / Human = 对其余 K−1 位专家 o 逐一计算后取平均。
K = 2 时与 03 的定义逐项相同（日志 210 用 ISRUC 核对）。
在 conda 环境 `eegdm` 里运行（需要 torch）。
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "yasa_start/external_pkg"))
sys.path.insert(0, str(Path(__file__).resolve().parent))      # 交付包里 yasa_ext_common.py 与本脚本同目录
from yasa_ext_common import CALIB, BUDGET, bias_only, calibrate, f1_batch, far_mask, kappa_batch, n1_batch  # noqa: E402

ROSTERS = (1, 5, 9, 13, 17, 21, 26, 30)
M_DRAW, NB = 10, 10000
REPLAY_SHA = "1932233d"
ARMS = ["Y0", "Lin_s", "Lin_o", "Bias_s", "Bias_o", "Human"]


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proba-dir", required=True)
    ap.add_argument("--pattern", default="*.npz")
    ap.add_argument("--expect-nights", type=int, required=True)
    ap.add_argument("--replay-dir", required=True)
    ap.add_argument("--replay-index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", type=int, default=0, help="smoke test: first N nights only")
    ap.add_argument("--rosters", default=",".join(map(str, ROSTERS)))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if not hashlib.sha256(Path(a.replay_index).read_bytes()).hexdigest().startswith(REPLAY_SHA):
        fail("replay_index sha256 mismatch")
    if not torch.cuda.is_available():
        fail("CUDA not available")
    dev = torch.device("cuda")
    rosters = [int(r) for r in a.rosters.split(",")]

    files = sorted(Path(a.proba_dir).glob(a.pattern))
    if len(files) != a.expect_nights:
        fail(f"{len(files)} proba files, expected {a.expect_nights}")
    if a.records:
        files = files[: a.records]
    nights, K = [], None
    for i, f in enumerate(files):
        q = np.load(f)
        lo, hi = int(q["lo"]), int(q["hi"])
        Y = q["Y"] if "Y" in q.files else np.stack([q["y1"], q["y2"]])
        Y = Y[:, lo:hi].astype(int)
        if K is None:
            K = len(Y)
        elif len(Y) != K:
            fail(f"{f.stem}: {len(Y)} scorers, expected {K}")
        lp = np.log(np.maximum(q["proba"][lo:hi], 1e-6))
        ok = q["valid"][lo:hi] & (Y >= 0).all(0)
        pool = np.flatnonzero(ok)
        if len(pool) < BUDGET + 100:
            fail(f"{f.stem}: only {len(pool)} scorable epochs")
        nights.append(dict(rec=f.stem, idx=i, lp=lp, Y=Y, ok=ok, pool=pool, y0=q["pred"][lo:hi].astype(int)))
    print(f"{len(nights)} nights loaded, K = {K} scorers", flush=True)

    sedf = {}
    for f in sorted(Path(a.replay_dir).glob("*.npz")):
        with np.load(f) as q:
            sedf[f.stem] = (int(q["lo"]), np.log(np.maximum(q["proba"], 1e-6)), q["valid"].copy())
    rep_all = pd.read_csv(a.replay_index)
    W0y = torch.cat([torch.eye(5), torch.zeros(5, 1)], 1).to(dev)
    S = CALIB["steps"]

    shape = (len(nights), len(rosters), M_DRAW, K)
    score = {arm: {m: np.full(shape, np.nan) for m in ("f1", "kappa", "n1")} for arm in ARMS}

    for ri, roster in enumerate(rosters):
        rp = rep_all[(rep_all.roster == roster) & (rep_all.step < S)].sort_values(["step", "slot"])
        lps = []
        for r, e in zip(rp.record_id, rp.epoch_index):
            if r not in sedf:
                fail(f"replay night {r} missing")
            lo, lp, ok = sedf[r]
            if not ok[e - lo]:
                fail(f"replay epoch {r}/{e} invalid")
            lps.append(lp[e - lo])
        rep_h = torch.cat([torch.tensor(np.stack(lps), dtype=torch.float32), torch.ones(len(lps), 1)], 1)
        rep_h = rep_h.view(S, -1, 6).to(dev)
        rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(S, -1).to(dev)

        Hs, Ys, keys, labs = [], [], [], {}
        for nt in nights:
            rng = np.random.default_rng(np.random.SeedSequence([20261208, 51, roster, nt["idx"]]))
            h6 = np.concatenate([nt["lp"], np.ones((len(nt["lp"]), 1))], 1)
            for k in range(M_DRAW):
                lab = np.sort(rng.choice(nt["pool"], BUDGET, replace=False))
                labs[(nt["idx"], k)] = lab
                for s in range(K):
                    Hs.append(h6[lab])
                    Ys.append(nt["Y"][s][lab])
                    keys.append((nt["idx"], k, s))
        H = torch.tensor(np.stack(Hs), dtype=torch.float32)
        Yt = torch.tensor(np.stack(Ys), dtype=torch.long)
        Pw = {}
        for ename, eng in (("Lin", calibrate), ("Bias", bias_only)):
            parts = []
            for i in range(0, len(H), 1200):
                h, y = H[i:i + 1200].to(dev), Yt[i:i + 1200].to(dev)
                parts.append(eng(W0y, h, y, torch.ones_like(y, dtype=torch.bool), rep_h, rep_y, CALIB["lr"],
                                 CALIB["alpha"], CALIB["lam"], CALIB["eps"], [S])[S].cpu().numpy())
            Pw[ename] = np.concatenate(parts)
        kidx = {kk: j for j, kk in enumerate(keys)}

        for ni, nt in enumerate(nights):
            N = len(nt["lp"])
            h6 = np.concatenate([nt["lp"], np.ones((N, 1))], 1)
            for k in range(M_DRAW):
                lab = labs[(nt["idx"], k)]
                M = nt["ok"] & far_mask(lab, N, 1)
                preds = {(e, s): (h6 @ Pw[e][kidx[(nt["idx"], k, s)]].T).argmax(1)
                         for e in ("Lin", "Bias") for s in range(K)}
                hum = [np.where(nt["Y"][o] >= 0, nt["Y"][o], 0) for o in range(K)]
                for s in range(K):
                    others = [o for o in range(K) if o != s]
                    ys = hum[s]
                    rows = ([nt["y0"], preds[("Lin", s)], preds[("Bias", s)]]
                            + [preds[("Lin", o)] for o in others] + [preds[("Bias", o)] for o in others]
                            + [hum[o] for o in others])
                    Pk = np.stack(rows)
                    Mk = np.repeat(M[None], len(rows), 0)
                    vals = {"f1": f1_batch(Pk, np.eye(5, dtype=np.float32)[ys], Mk)[0],
                            "kappa": 100 * kappa_batch(Pk, ys, Mk), "n1": n1_batch(Pk, ys, Mk)}
                    no = len(others)
                    for m, v in vals.items():
                        score["Y0"][m][ni, ri, k, s] = v[0]
                        score["Lin_s"][m][ni, ri, k, s] = v[1]
                        score["Bias_s"][m][ni, ri, k, s] = v[2]
                        score["Lin_o"][m][ni, ri, k, s] = np.nanmean(v[3:3 + no])
                        score["Bias_o"][m][ni, ri, k, s] = np.nanmean(v[3 + no:3 + 2 * no])
                        score["Human"][m][ni, ri, k, s] = np.nanmean(v[3 + 2 * no:3 + 3 * no])
        print(f"roster {roster} done", flush=True)

    np.savez(out / "scores.npz", **{f"{arm}_{m}": score[arm][m] for arm in ARMS for m in ("f1", "kappa", "n1")},
             records=np.array([nt["rec"] for nt in nights]))

    rng = np.random.Generator(np.random.PCG64(20261208))
    n = len(nights)
    _ = rng.integers(0, n, (NB, n))          # 与 03 保持相同的随机数消耗顺序

    def night_vec(arm, m, target=None):
        x = np.nanmean(score[arm][m], axis=(1, 2))           # [night, target]
        return np.nanmean(x, 1) if target is None else x[:, target]

    def ci(v):
        v = v[~np.isnan(v)] if np.isnan(v).any() else v
        b = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
        return dict(mean=round(float(v.mean()), 3), lo=round(float(np.percentile(b, 2.5)), 3),
                    hi=round(float(np.percentile(b, 97.5)), 3), n_nights=int(len(v)),
                    frac_nights_positive=round(float((v > 0).mean()), 3))

    summary = dict(nights=n, scorers=K, rosters=rosters, draws=M_DRAW, levels={}, contrasts={})
    targets = [("both", None)] + [(f"target{s + 1}", s) for s in range(K)]
    for m in ("f1", "kappa", "n1"):
        summary["levels"][m] = {arm: round(float(np.nanmean(night_vec(arm, m))), 3) for arm in ARMS}
        c = {}
        for tname, t in targets:
            c[tname] = {
                "B2_specificity_Lin_s_minus_Lin_o": ci(night_vec("Lin_s", m, t) - night_vec("Lin_o", m, t)),
                "B1_gain_Lin_s_minus_Y0": ci(night_vec("Lin_s", m, t) - night_vec("Y0", m, t)),
                "B3_Lin_s_minus_Human": ci(night_vec("Lin_s", m, t) - night_vec("Human", m, t)),
                "Bias_specificity": ci(night_vec("Bias_s", m, t) - night_vec("Bias_o", m, t)),
                "Bias_gain": ci(night_vec("Bias_s", m, t) - night_vec("Y0", m, t)),
                "Lin_o_minus_Y0": ci(night_vec("Lin_o", m, t) - night_vec("Y0", m, t)),
            }
        summary["contrasts"][m] = c
    b2 = summary["contrasts"]["f1"]["both"]["B2_specificity_Lin_s_minus_Lin_o"]
    summary["verdict_B2"] = ("promising" if b2["mean"] >= 1 and b2["lo"] > 0 else
                             "weak" if b2["lo"] > 0 else "not_supported")
    (out / "adapt_summary.json").write_text(json.dumps(summary, indent=1))
    print("LEVELS f1 " + json.dumps(summary["levels"]["f1"]), flush=True)
    print("B2 " + json.dumps(b2) + " -> " + summary["verdict_B2"], flush=True)


if __name__ == "__main__":
    main()
