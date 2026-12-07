"""D（12-07，开发集，探索性）：YASA 上"不用目标标签"的对照。方案见 prelock_labelfree.md。

不用任何 HMC 标签的方法（每晚独立）：
  L_EMc      Saerens EM，π_s = 其余 49 晚 HMC 的 YASA 平均后验（留一）
  L_EMs      Saerens EM，π_s = 33 晚 Sleep-EDF 回放夜的 YASA 平均后验
  L_SRC      只调偏置，只用该名单的 Sleep-EDF 回放段（与 12-05 bias-only 引擎相同，目标标签项为 0）
  L_HMM      前向-后向平滑；转移矩阵 / 初始分布来自 33 晚 Sleep-EDF 标签；发射 ∝ p / π_s(EMc)
  L_SRC+HMM  先 L_SRC 偏置，再 L_HMM 平滑
  OR         解释性 oracle 先验：p · π_true / π_s(EMc)，不参与判读
标签校准（Y_D3 线性 / 只调偏置）复用 12-05 正式 pairs.csv：Y_D3 − L = (Y_D3 − Y0) − (L − Y0)，同一 d1 掩码。
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
BSN = HERE.parent.parent / "bsn_control"
sys.path.insert(0, str(BSN))
from bsn_common import V, FEATS, REPLAY, SELECTIONS, ROSTERS  # noqa: E402

BIG = Path.home() / "sleep_project/week4/big"
PROBA = BIG / "yasa_start/proba_v01"
SEDF_NPZ = Path.home() / "data/sleepedf_sc_processed"
CALIB_PAIRS = BIG / "yasa_start/calib_formal/pairs.csv"
BIAS_PAIRS = BIG / "yasa_start/bias_formal/pairs.csv"
CALIB_CLS = BIG / "yasa_start/calib_formal/perclass_primary_d1.csv"
BIAS_CLS = BIG / "yasa_start/bias_formal/perclass_primary_d1.csv"
CALIB_SUMMARY = BIG / "yasa_start/calib_formal/summary.json"

BUDGET, SUB = 60, 20
STEPS, LR, LAM = 200, 3e-3, 0.1
TAU, GATE_TOL = 1.0, 0.02
BOOT_SEED, NBOOT, N_SEEDS_02 = 20261207, 10000, 5
C_YASA_FULL = 68.28013429133522
ST = ["W", "N1", "N2", "N3", "REM"]
LF = ["L_EMc", "L_EMs", "L_SRC", "L_HMM", "L_SRC+HMM"]
ALL = LF + ["OR"]


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def far_mask(lab, N, d):
    m = np.ones(N, bool)
    for off in range(-d, d + 1):
        j = lab + off
        m[j[(j >= 0) & (j < N)]] = False
    return m


def kappa(p, y, m):
    p, y = p[m], y[m]
    cm = np.zeros((5, 5))
    np.add.at(cm, (y, p), 1)
    n = cm.sum()
    po = np.trace(cm) / n
    pe = (cm.sum(1) * cm.sum(0)).sum() / n ** 2
    return (po - pe) / (1 - pe) if 1 - pe > 0 else np.nan


def f1_class(p, y, m, c):
    # 与 12-05 一致：该类在掩码内没有真值时记缺失
    p, y = p[m], y[m]
    if (y == c).sum() == 0:
        return np.nan
    tp = ((p == c) & (y == c)).sum()
    return 200.0 * tp / ((y == c).sum() + (p == c).sum())


def em_prior(p, pi_s, tol=1e-8, it=1000):
    pi_t = pi_s.copy()
    for _ in range(it):
        q = p * (pi_t / pi_s)
        q /= q.sum(1, keepdims=True)
        new = q.mean(0)
        if np.abs(new - pi_t).max() < tol:
            pi_t = new
            break
        pi_t = new
    q = p * (pi_t / pi_s)
    return q / q.sum(1, keepdims=True)


def forward_backward(lik, A, pi0):
    """lik [N,5] 发射（未归一），A [5,5] 转移，pi0 [5] → 后验边缘 [N,5]。按步归一，数值稳定。"""
    N = len(lik)
    al = np.zeros((N, 5))
    a = pi0 * lik[0]
    al[0] = a / a.sum()
    for t in range(1, N):
        a = (al[t - 1] @ A) * lik[t]
        al[t] = a / a.sum()
    be = np.ones(5)
    post = np.zeros((N, 5))
    post[-1] = al[-1]
    for t in range(N - 2, -1, -1):
        be = A @ (lik[t + 1] * be)
        be /= be.sum()
        g = al[t] * be
        post[t] = g / g.sum()
    return post


def src_bias(rep_lp, rep_y):
    """与 12-05 bias-only 引擎相同（目标项为 0）：每步一个回放小批，CE + λ‖b‖²，Adam 3e-3，200 步。"""
    b = torch.zeros(5, requires_grad=True)
    opt = torch.optim.Adam([b], lr=LR)
    for t in range(STEPS):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(rep_lp[t] + b, rep_y[t]) + LAM * (b ** 2).sum()
        loss.backward()
        opt.step()
    return b.detach().numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", default="", help="pilot: comma list; gate + timing only")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)

    Z = np.load(FEATS, allow_pickle=False)
    all_recs = sorted({k[:-2] for k in Z.files if k.endswith("_x")})
    recs = all_recs if not a.records else [r for r in all_recs if r in a.records.split(",")]
    if a.records and len(recs) != len(a.records.split(",")):
        fail("some --records not in raw.npz")
    if len(all_recs) != 50:
        fail(f"expected 50 HMC dev nights, found {len(all_recs)}")
    formal = not a.records

    # ---------- HMC 夜（概率、真值）
    nights = {}
    for rec in all_recs:
        y, (w0, w1) = Z[f"{rec}_y"].astype(np.int64), Z[f"{rec}_win"]
        cent = np.arange(w0, w1)
        if (y[cent] < 0).any():
            fail(f"{rec}: unscored epochs in window")
        with np.load(PROBA / "hmc" / f"{rec}.npz") as q:
            if not q["valid"][cent].all():
                fail(f"{rec}: invalid YASA signal in window")
            p = q["proba"][cent].astype(np.float64)
            ypred = q["pred"][cent].astype(np.int64)
        p = np.maximum(p, 1e-6)
        p /= p.sum(1, keepdims=True)
        if not np.array_equal(p.argmax(1), ypred):
            fail(f"{rec}: proba argmax differs from YASA prediction")
        nights[rec] = dict(p=p, y=y[cent], ypred=ypred, w0=int(w0), N=len(cent),
                           Y1=np.eye(5, dtype=np.float32)[y[cent]])
    pi_mean = {r: nights[r]["p"].mean(0) for r in all_recs}

    # ---------- Sleep-EDF 源：平均后验、转移矩阵、回放 log 概率
    sedf_files = sorted((PROBA / "sleepedf").glob("*.npz"))
    if len(sedf_files) != 33:
        fail(f"expected 33 Sleep-EDF replay nights, found {len(sedf_files)}")
    sedf = {}
    acc, cnt = np.zeros(5), 0
    A_cnt, prior_cnt = np.ones((5, 5)), np.zeros(5)
    for f in sedf_files:
        with np.load(f) as q:
            pr, ok, lo = q["proba"].astype(np.float64), q["valid"].copy(), int(q["lo"])
        sedf[f.stem] = (lo, np.log(np.maximum(pr, 1e-6)), ok)
        acc += pr[ok].sum(0)
        cnt += int(ok.sum())
        with np.load(SEDF_NPZ / f"{f.stem}.npz") as q:
            lab, ei = q["labels"].astype(np.int64), q["epoch_index"].astype(np.int64)
        good = (lab >= 0) & (lab <= 4)
        prior_cnt += np.bincount(lab[good], minlength=5)
        tr = good[:-1] & good[1:] & (np.diff(ei) == 1)
        np.add.at(A_cnt, (lab[:-1][tr], lab[1:][tr]), 1)
    pi_sedf = acc / cnt
    A = A_cnt / A_cnt.sum(1, keepdims=True)
    pi0 = prior_cnt / prior_cnt.sum()

    rep_all = pd.read_csv(REPLAY)
    sel = pd.read_csv(SELECTIONS)
    bias_src = {}
    for roster in ROSTERS:
        rp = rep_all[(rep_all.roster == roster) & (rep_all.step < STEPS)].sort_values(["step", "slot"])
        lps = []
        for r, e in zip(rp.record_id, rp.epoch_index):
            lo, lp, ok = sedf[r]
            if not ok[e - lo]:
                fail(f"replay epoch {r}/{e} has invalid signal")
            lps.append(lp[e - lo])
        rep_lp = torch.tensor(np.stack(lps), dtype=torch.float32).view(STEPS, -1, 5)
        rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(STEPS, -1)
        bias_src[roster] = src_bias(rep_lp, rep_y)

    # ---------- 各方法的逐晚预测（L_SRC 系列随名单变化）
    def predictions(rec, roster):
        nt = nights[rec]
        p = nt["p"]
        pi_c = np.mean([pi_mean[r] for r in all_recs if r != rec], 0)
        q_src = p * np.exp(bias_src[roster])
        q_src /= q_src.sum(1, keepdims=True)
        pi_true = np.bincount(nt["y"], minlength=5) / nt["N"]
        q_or = p * (pi_true / pi_c)
        return {"L_EMc": em_prior(p, pi_c).argmax(1),
                "L_EMs": em_prior(p, pi_sedf).argmax(1),
                "L_SRC": q_src.argmax(1),
                "L_HMM": forward_backward(p / pi_c, A, pi0).argmax(1),
                "L_SRC+HMM": forward_backward(q_src / pi_c, A, pi0).argmax(1),
                "OR": q_or.argmax(1)}

    # ---------- 门槛 1：零样本整窗
    y0_full = float(np.mean([V.f1_batch(nights[r]["ypred"][None], nights[r]["Y1"], np.ones((1, nights[r]["N"]), bool))[0][0]
                             for r in all_recs]))
    gate = {"yasa_zero_full": dict(now=round(y0_full, 4), c=round(C_YASA_FULL, 4),
                                   ok=bool(abs(y0_full - C_YASA_FULL) <= GATE_TOL))}
    ok_all = gate["yasa_zero_full"]["ok"]

    cp = pd.read_csv(CALIB_PAIRS)
    cp = cp[(cp.pair == "Y_D3-Y0") & (cp["mask"] == "d1")].set_index(["roster", "record"])
    bp = pd.read_csv(BIAS_PAIRS)
    bp = bp[(bp.pair == "Y_D3-Y0") & (bp["mask"] == "d1")].set_index(["roster", "record"])
    cc = pd.read_csv(CALIB_CLS).set_index(["roster", "record"])
    bc = pd.read_csv(BIAS_CLS).set_index(["roster", "record"])

    rows, kept_err, pred_cache = [], 0, {}
    for roster in ROSTERS:
        for rec in recs:
            nt = nights[rec]
            g = sel[(sel.roster == roster) & (sel.record == rec) & (sel.arm == "D3")]
            d3 = np.sort(np.concatenate([np.arange(int(s) - nt["w0"], int(s) - nt["w0"] + SUB)
                                         for s in str(g.starts.iloc[0]).split(";")]))
            if len(d3) != BUDGET:
                fail(f"{rec} roster {roster}: D3 has {len(d3)} epochs")
            m = far_mask(d3, nt["N"], 1)
            kept_err = max(kept_err, abs(int(m.sum()) - int(cp.loc[(roster, rec), "kept"])))
            P = predictions(rec, roster)
            pred_cache[(roster, rec)] = P
            f_y0 = V.f1_batch(nt["ypred"][None], nt["Y1"], m[None])[0][0]
            k_y0 = kappa(nt["ypred"], nt["y"], m)
            n1_y0 = f1_class(nt["ypred"], nt["y"], m, 1)
            row = dict(roster=roster, record=rec,
                       Ylin=float(cp.loc[(roster, rec), "diff"]), Ylin_k=float(cp.loc[(roster, rec), "kappa_diff"]),
                       Ybias=float(bp.loc[(roster, rec), "diff"]), Ybias_k=float(bp.loc[(roster, rec), "kappa_diff"]),
                       Ylin_n1=float(cc.loc[(roster, rec), "N1"]), Ybias_n1=float(bc.loc[(roster, rec), "N1"]))
            for arm, pa in P.items():
                row[arm] = float(V.f1_batch(pa[None], nt["Y1"], m[None])[0][0] - f_y0)
                row[arm + "_k"] = float(kappa(pa, nt["y"], m) - k_y0)
                row[arm + "_n1"] = float(f1_class(pa, nt["y"], m, 1) - n1_y0)
            rows.append(row)
    gate["d3_d1_kept_max_err"] = kept_err
    ok_all &= kept_err == 0
    df = pd.DataFrame(rows)

    # 共用 12-05 的人重抽序列（先抽 seed 维，再抽人维）
    rng = np.random.default_rng(BOOT_SEED)
    rng.integers(N_SEEDS_02, size=(NBOOT, N_SEEDS_02))
    P_IDX = rng.integers(len(all_recs), size=(NBOOT, len(all_recs)))

    def boot(col):
        v = df.groupby("record")[col].mean().reindex(all_recs).to_numpy()
        bs = np.array([np.nanmean(v[P_IDX[b]]) for b in range(NBOOT)])
        return dict(mean=round(float(np.nanmean(v)), 3), ci95=[round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])],
                    subjects_positive=f"{int((v > 0).sum())}/{int(np.isfinite(v).sum())}")

    if formal:
        ref = json.loads(CALIB_SUMMARY.read_text())["pairs"]["Y_D3-Y0"]["d1"]
        now = boot("Ylin")
        gate["ylin_minus_y0_reproduced"] = dict(now=[now["mean"]] + now["ci95"], ref=[ref["mean"]] + ref["ci95"],
                                                ok=bool(np.allclose([now["mean"]] + now["ci95"], [ref["mean"]] + ref["ci95"], atol=0.002)))
        ok_all &= gate["ylin_minus_y0_reproduced"]["ok"]
    gate["passed"] = bool(ok_all)
    (out / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print("GATE " + json.dumps(gate), flush=True)
    if not ok_all:
        fail("reproduction gate failed; results are not written")
    if not formal:
        print(json.dumps(dict(rows=len(df), elapsed_s=round(time.time() - t0, 1),
                              all_finite=bool(np.isfinite(df[LF].to_numpy()).all()))), flush=True)
        print("PILOT (feasibility only): scores not summarised", flush=True)
        print("DONE", flush=True)
        return

    for arm in ALL:
        for y in ("Ylin", "Ybias"):
            df[f"{y}-{arm}"] = df[y] - df[arm]
            df[f"{y}-{arm}_k"] = df[y + "_k"] - df[arm + "_k"]
            df[f"{y}-{arm}_n1"] = df[y + "_n1"] - df[arm + "_n1"]
    df.to_csv(out / "per_roster_night.csv", index=False)

    def verdict(ci):
        lo, hi = ci
        if lo >= TAU:
            return "go"
        if lo >= -TAU and hi <= TAU:
            return "no_go_equivalent"
        if lo > 0:
            return "labels_help_below_tau"
        if hi < 0:
            return "label_free_better"
        return "unresolved"

    summ = dict(stage="development, HMC-50; YASA 0.8.1 eeg+eog; 8 fixed rosters; D3 d1 mask; exploratory",
                gate=gate, source=dict(pi_sedf=np.round(pi_sedf, 4).tolist(), pi0_sedf_labels=np.round(pi0, 4).tolist(),
                                       bias_src={int(k): np.round(v, 4).tolist() for k, v in bias_src.items()}),
                vs_Y0={}, Ylin_minus={}, Ybias_minus={})
    for arm in ALL:
        summ["vs_Y0"][arm] = dict(f1=boot(arm), kappa=boot(arm + "_k"), n1=boot(arm + "_n1"))
        summ["Ylin_minus"][arm] = dict(f1=boot(f"Ylin-{arm}"), kappa=boot(f"Ylin-{arm}_k"), n1=boot(f"Ylin-{arm}_n1"))
        summ["Ybias_minus"][arm] = dict(f1=boot(f"Ybias-{arm}"), kappa=boot(f"Ybias-{arm}_k"), n1=boot(f"Ybias-{arm}_n1"))
    summ["labelled_vs_Y0"] = dict(Ylin=dict(f1=boot("Ylin"), kappa=boot("Ylin_k"), n1=boot("Ylin_n1")),
                                  Ybias=dict(f1=boot("Ybias"), kappa=boot("Ybias_k"), n1=boot("Ybias_n1")))
    best = max(LF, key=lambda k: summ["vs_Y0"][k]["f1"]["mean"])
    summ["best_label_free"] = best
    summ["primary"] = dict(comparison=f"Ylin - {best}", **summ["Ylin_minus"][best]["f1"],
                           verdict=verdict(summ["Ylin_minus"][best]["f1"]["ci95"]))
    summ["sensitivity_bias_only"] = dict(comparison=f"Ybias - {best}", **summ["Ybias_minus"][best]["f1"],
                                         verdict=verdict(summ["Ybias_minus"][best]["f1"]["ci95"]))
    (out / "summary.json").write_text(json.dumps(summ, indent=1) + "\n")
    print(json.dumps(summ, indent=1), flush=True)
    print(f"elapsed {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
