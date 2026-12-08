"""D（12-08）：ISRUC-I 上的少量标签"评分者适配"（prelock_scorer_style.md 第 B 节）。

在 conda 环境 `eegdm` 里运行（需要 torch）。校准引擎、回放、超参与 YASA 困难夜晚各轮相同（导入 external_pkg/yasa_ext_common.py，未改动）。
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

    files = sorted(Path(a.proba_dir).glob("ISRUC_I_*.npz"))
    if len(files) != 82:
        fail(f"{len(files)} proba files, expected 82")
    if a.records:
        files = files[: a.records]
    nights = []
    for i, f in enumerate(files):
        q = np.load(f)
        lo, hi = int(q["lo"]), int(q["hi"])
        lp = np.log(np.maximum(q["proba"][lo:hi], 1e-6))
        y1, y2 = q["y1"][lo:hi].astype(int), q["y2"][lo:hi].astype(int)
        ok = q["valid"][lo:hi] & (y1 >= 0) & (y2 >= 0)
        pool = np.flatnonzero(ok)
        if len(pool) < BUDGET + 100:
            fail(f"{f.stem}: only {len(pool)} scorable epochs")
        nights.append(dict(rec=f.stem, idx=i, lp=lp, y=(y1, y2), ok=ok, pool=pool,
                           y0=q["pred"][lo:hi].astype(int)))
    print(f"{len(nights)} nights loaded", flush=True)

    sedf = {}
    for f in sorted(Path(a.replay_dir).glob("*.npz")):
        with np.load(f) as q:
            sedf[f.stem] = (int(q["lo"]), np.log(np.maximum(q["proba"], 1e-6)), q["valid"].copy())
    rep_all = pd.read_csv(a.replay_index)
    W0y = torch.cat([torch.eye(5), torch.zeros(5, 1)], 1).to(dev)
    S = CALIB["steps"]

    # 结果：score[arm][metric] -> [night, roster, draw, target]
    shape = (len(nights), len(rosters), M_DRAW, 2)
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
                for s in range(2):
                    Hs.append(h6[lab])
                    Ys.append(nt["y"][s][lab])
                    keys.append((nt["idx"], k, s))
        H = torch.tensor(np.stack(Hs), dtype=torch.float32)
        Y = torch.tensor(np.stack(Ys), dtype=torch.long)
        Pw = {}
        for ename, eng in (("Lin", calibrate), ("Bias", bias_only)):
            parts = []
            for i in range(0, len(H), 1200):
                h, y = H[i:i + 1200].to(dev), Y[i:i + 1200].to(dev)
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
                preds = {}
                for ename in ("Lin", "Bias"):
                    for s in range(2):
                        preds[(ename, s)] = (h6 @ Pw[ename][kidx[(nt["idx"], k, s)]].T).argmax(1)
                for s in range(2):
                    o = 1 - s
                    ys = np.where(nt["y"][s] >= 0, nt["y"][s], 0)
                    arm_pred = {"Y0": nt["y0"], "Lin_s": preds[("Lin", s)], "Lin_o": preds[("Lin", o)],
                                "Bias_s": preds[("Bias", s)], "Bias_o": preds[("Bias", o)],
                                "Human": np.where(nt["y"][o] >= 0, nt["y"][o], 0)}
                    Pk = np.stack([arm_pred[arm] for arm in ARMS])
                    Mk = np.repeat(M[None], len(ARMS), 0)
                    f1 = f1_batch(Pk, np.eye(5, dtype=np.float32)[ys], Mk)[0]
                    kap = kappa_batch(Pk, ys, Mk)
                    n1 = n1_batch(Pk, ys, Mk)
                    for j, arm in enumerate(ARMS):
                        score[arm]["f1"][ni, ri, k, s] = f1[j]
                        score[arm]["kappa"][ni, ri, k, s] = 100 * kap[j]
                        score[arm]["n1"][ni, ri, k, s] = n1[j]
        print(f"roster {roster} done", flush=True)

    np.savez(out / "scores.npz", **{f"{arm}_{m}": score[arm][m] for arm in ARMS for m in ("f1", "kappa", "n1")},
             records=np.array([nt["rec"] for nt in nights]))

    rng = np.random.Generator(np.random.PCG64(20261208))
    n = len(nights)
    bidx = rng.integers(0, n, (NB, n))

    def night_vec(arm, m, target=None):
        x = score[arm][m]
        x = np.nanmean(x, axis=(1, 2))                    # [night, target]
        return np.nanmean(x, 1) if target is None else x[:, target]

    def ci(v):
        v = v[~np.isnan(v)] if np.isnan(v).any() else v
        b = v[rng.integers(0, len(v), (NB, len(v)))].mean(1)
        return dict(mean=round(float(v.mean()), 3), lo=round(float(np.percentile(b, 2.5)), 3),
                    hi=round(float(np.percentile(b, 97.5)), 3), n_nights=int(len(v)),
                    frac_nights_positive=round(float((v > 0).mean()), 3))

    summary = dict(nights=n, rosters=rosters, draws=M_DRAW, levels={}, contrasts={})
    for m in ("f1", "kappa", "n1"):
        summary["levels"][m] = {arm: round(float(np.nanmean(night_vec(arm, m))), 3) for arm in ARMS}
        c = {}
        for tname, t in (("both", None), ("target1", 0), ("target2", 1)):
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
    del bidx
    (out / "adapt_summary.json").write_text(json.dumps(summary, indent=1))
    print("LEVELS f1 " + json.dumps(summary["levels"]["f1"]), flush=True)
    print("B2 " + json.dumps(b2) + " -> " + summary["verdict_B2"], flush=True)


if __name__ == "__main__":
    main()
