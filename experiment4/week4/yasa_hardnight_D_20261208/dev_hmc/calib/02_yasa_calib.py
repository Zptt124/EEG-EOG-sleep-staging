"""D（12-05 轮，开发集，单人）：YASA 强起点上的 60 段逐晚校准。方案见 prelock.md。

固定设计（与 bsn_control/03_bsn_control.py 相同）
  HMC-50 开发集；8 套固定回放名单 01,05,09,13,17,21,26,30；校准器 v02 的引擎与超参（Adam 3e-3、200 步、平滑 0.1、
  回放权重 1、L2-SP λ=0.1），不调参。

YASA 起点
  01 号脚本在 `yasa` 环境里取出的逐段概率（列顺序 W,N1,N2,N3,REM）。特征 h = [log max(p, 1e-6), 1]（6 维），
  校准参数 P [5,6] 初始化为 [I | 0]，因此第 0 步的 argmax 就是 YASA 零样本预测。L2-SP 把 P 拉回 [I | 0]。
  回放：同一名单前 200 步的 Sleep-EDF 源段，用 YASA 在该段上的 log 概率和真标签（YASA 只在 K1 索引的首末区间上跑）。
  YASA 只有一个模型，没有 seed 维度。

方案（每晚 60 段）
  Y0     YASA 零样本
  Y_D3   三块覆盖（selections.csv 的 D3）
  Y_D2   随机三块（selections.csv 的 D2，40 组）
  Y_SR   随机散点（与 bsn_control 的 S_R 同一随机数规则，位置逐字节相同，40 组）
  K_D3、K_D2、K_SR   K1 seed 0–4，同上三种标法（复现 bsn_control）
  K0     K1 零样本；K0z  K1 零样本，但输入标准化改用本晚窗口内特征的均值和标准差（ddof=0，下限 1e-6），不用标签

评分：逐人五类等权 Macro-F1（分母 0 的类计 0），两两共同掩码。d1 = 去掉两方所有标注段及其前后各 1 段；d0 只去标注段；
      d15min = 前后各 30 段（只用于三块方案之间）。零样本之间（K0z − K0）用整窗。
  主比较（唯一）：Y_D3 − Y0，d1。
  次要：Y_D3 − Y_D2（d15min）；Y_SR − Y_D2（d1）；Y_D3 − K_D3（d1）。
  解释性：K0z − K0（整窗）；Y_SR − Y_D3（d1）；Y_SR − K_SR（d1）；Y0 − K0（整窗）。
  另报：主比较的五类 F1 差、Cohen's κ 差（逐人在同一掩码上算，再平均）。
  聚合：每个 (seed, 名单, 晚) 在有效配对上平均 → 名单等权 → [seed × 人] 矩阵；只含 YASA 的比较 seed 维度为 1。
  区间：人和 seed 两个维度各自有放回重抽 10,000 次，PCG64(20261207)，95% 百分位。含 K1 的差值两维都重抽，
        只含 YASA 的只重抽人（共用同一套人的重抽序列）。名单是固定设计。
  判读（τ = 1 pp，先判等价）：区间在 [−1, +1] 内 → equivalent_within_tau；否则下限 > 0 → calibration_helps；
        上限 < 0 → calibration_hurts；其余 unresolved。lead_exceeds_tau 仅当区间整体高于 +1 或低于 −1。
复现门槛（任一不过则 exit 1，不写出任何新方案结果）
  1) YASA 零样本整窗 50 人均值与 C 的 hmc_zero.json（68.2801）相差 ≤ 0.02 pp；
  2) K1 零样本整窗逐晚与 C 相差 ≤ 0.02 pp，正式运行另核逐 seed；
  3) K_D3 − K_D2（Δ=15）逐晚与 C 相差 ≤ 0.02 pp，正式运行另核逐 seed 和总体 +1.540；
  4) 正式运行：K_D3 − K_SR（d1）逐 seed 与 bsn_control 正式结果相差 ≤ 0.02 pp（同一 S_R 位置）。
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

HERE = Path(__file__).resolve().parent
BSN = HERE.parent / "bsn_control"
sys.path.insert(0, str(BSN))
from bsn_common import (V, W6, FEATS, REPLAY, ENGINE, SELECTIONS, OUT_BIG, ROSTERS, SEEDS, FROZEN)  # noqa: E402

BUDGET, SUB, M_RAND = 60, 20, 40
CALIB = V.CALIB
TAU, GATE_TOL = 1.0, 0.02
BOOT_SEED, NBOOT = 20261207, 10000
ST = ["W", "N1", "N2", "N3", "REM"]
C_YASA_FULL = 68.28013429133522
BSN_SUMMARY = OUT_BIG / "formal" / "summary.json"
Y_ARMS = ["Y_D3", "Y_D2", "Y_SR"]
K_ARMS = ["K_D3", "K_D2", "K_SR"]
# (pair, masks)
PAIRS = [("Y_D3-Y0", ("d1", "d0")), ("Y_D3-Y_D2", ("d15min", "d1")), ("Y_SR-Y_D2", ("d1", "d0")),
         ("Y_D3-K_D3", ("d1",)), ("Y_SR-Y_D3", ("d1",)), ("Y_SR-K_SR", ("d1",)),
         ("K_D3-K_D2", ("d15min",)), ("K_D3-K_SR", ("d1",))]
PRIMARY = "Y_D3-Y0"
DS = {"d1": 1, "d0": 0, "d15min": 30}


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def far_mask(lab, N, d):
    m = np.ones(N, bool)
    for off in range(-d, d + 1):
        j = lab + off
        m[j[(j >= 0) & (j < N)]] = False
    return m


def kappa_batch(P, Y, M):
    """P [K,N] 预测, Y [N] 真值, M [K,N] 掩码 → Cohen's κ [K]。"""
    oh_p = np.eye(5)[P]
    oh_y = np.eye(5)[Y]
    cm = np.einsum("kn,nc,knd->kcd", M.astype(float), oh_y, oh_p)
    n = cm.sum((1, 2))
    po = np.trace(cm, axis1=1, axis2=2) / np.maximum(n, 1)
    pe = (cm.sum(2) * cm.sum(1)).sum(1) / np.maximum(n, 1) ** 2
    return np.where(1 - pe > 0, (po - pe) / np.maximum(1 - pe, 1e-12), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proba", required=True, help="01 号脚本的输出目录")
    ap.add_argument("--heads", default=str(OUT_BIG / "full_source_heads"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", default="", help="pilot: comma list; feasibility only")
    ap.add_argument("--rosters", default=",".join(map(str, ROSTERS)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    a = ap.parse_args()
    for p, h in FROZEN.items():
        if sha(p) != h:
            fail(f"frozen input changed: {p}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    torch.set_num_threads(4)
    calibrate, _ = V.load_engine(str(ENGINE))
    cref = pd.read_csv(BSN / "inputs/c_full_source_per_night.csv")
    csum = json.loads((BSN / "inputs/c_full_source_summary.json").read_text())
    proba = Path(a.proba)

    idx = pd.read_csv(W6 / "index.csv", usecols=["record_id", "epoch_index"])
    pos = {(r, e): i for i, (r, e) in enumerate(zip(idx.record_id, idx.epoch_index))}
    w6 = np.concatenate([np.load(W6 / "eeg_std.npy", mmap_mode="r"), np.load(W6 / "eog_std.npy", mmap_mode="r")], 1)
    rep_all = pd.read_csv(REPLAY)
    sel = pd.read_csv(SELECTIONS)
    Z = np.load(FEATS, allow_pickle=False)
    all_recs = sorted({k[:-2] for k in Z.files if k.endswith("_x")})
    rec_index = {r: i for i, r in enumerate(all_recs)}
    recs = all_recs if not a.records else [r for r in all_recs if r in a.records.split(",")]
    if a.records and len(recs) != len(a.records.split(",")):
        fail("some --records not in raw.npz")
    rosters = [int(x) for x in a.rosters.split(",")]
    seeds = [int(x) for x in a.seeds.split(",")]
    formal = not a.records and rosters == list(ROSTERS) and seeds == list(SEEDS)

    nights = {}
    for rec in recs:
        xfull, y, (w0, w1) = Z[f"{rec}_x"], Z[f"{rec}_y"].astype(np.int64), Z[f"{rec}_win"]
        cent = np.arange(w0, w1)
        if (y[cent] < 0).any():
            fail(f"{rec}: unscored epochs in window")
        with np.load(proba / "hmc" / f"{rec}.npz") as q:
            if len(q["pred"]) != len(y):
                fail(f"{rec}: YASA length {len(q['pred'])} != label length {len(y)}")
            if not q["valid"][cent].all():
                fail(f"{rec}: invalid signal inside the scoring window")
            lp = np.log(np.maximum(q["proba"][cent], 1e-6))
            ypred = q["pred"][cent].astype(np.int64)
        raw_w = np.asarray(xfull[cent], np.float64)
        nights[rec] = dict(x=xfull[V.k1(len(y))[cent]], y=y[cent], w0=int(w0), N=len(cent),
                           Y1=np.eye(5, dtype=np.float32)[y[cent]],
                           Hy=torch.cat([torch.tensor(lp, dtype=torch.float32), torch.ones(len(cent), 1)], 1),
                           ypred=ypred,
                           zmean=raw_w.mean(0).astype(np.float32),
                           zstd=np.maximum(raw_w.std(0), 1e-6).astype(np.float32))
        if not np.array_equal(nights[rec]["Hy"][:, :5].argmax(1).numpy(), ypred):
            fail(f"{rec}: log-proba argmax differs from YASA prediction")

    def sub_idx(starts, w0):
        return np.sort(np.concatenate([np.arange(int(s) - w0, int(s) - w0 + SUB) for s in str(starts).split(";")]))

    # ---------- 每晚每名单的标注位置（与 bsn_control 相同的 D3 / D2 / S_R）
    labs = {}
    for roster in rosters:
        for rec, nt in nights.items():
            g = sel[(sel.roster == roster) & (sel.record == rec)]
            d3 = sub_idx(g[g.arm == "D3"].starts.iloc[0], nt["w0"])
            d2 = [sub_idx(s, nt["w0"]) for s in g[g.arm == "D2"].sort_values("sample").starts]
            if len(d2) != M_RAND or len(d3) != BUDGET or any(len(s) != BUDGET for s in d2):
                fail(f"{rec} roster {roster}: unexpected block selections")
            rng = np.random.default_rng(np.random.SeedSequence([20261205, 11, roster, rec_index[rec]]))
            s_r = [np.sort(rng.choice(nt["N"], BUDGET, replace=False)) for _ in range(M_RAND)]
            labs[(roster, rec)] = {"D3": [d3], "D2": d2, "SR": s_r}

    # ---------- YASA 回放（Sleep-EDF 源段的 YASA log 概率）
    sedf = {}

    def yasa_src(r, e):
        if r not in sedf:
            with np.load(proba / "sleepedf" / f"{r}.npz") as q:
                sedf[r] = (int(q["lo"]), np.log(np.maximum(q["proba"], 1e-6)), q["valid"].copy())
        lo, lp, ok = sedf[r]
        if not ok[e - lo]:
            fail(f"replay epoch {r}/{e} has invalid signal")
        return lp[e - lo]

    W0y = torch.cat([torch.eye(5), torch.zeros(5, 1)], 1)

    def run_calib(W0, Hs_list, Ys_list, rep_h, rep_y):
        Hs, Ys = torch.stack(Hs_list), torch.stack(Ys_list)
        Ps = []
        for i in range(0, len(Hs), 1200):
            h, y = Hs[i:i + 1200].to(dev), Ys[i:i + 1200].to(dev)
            Ps.append(calibrate(W0.to(dev), h, y, torch.ones_like(y, dtype=torch.bool), rep_h, rep_y, CALIB["lr"],
                                CALIB["alpha"], CALIB["lam"], CALIB["eps"], [CALIB["steps"]])[CALIB["steps"]].cpu())
        return torch.cat(Ps)

    def predict_all(H, Pall, first, n):
        with torch.no_grad():
            return torch.einsum("nd,bkd->bnk", H, Pall[first:first + n]).argmax(-1).numpy()

    t0 = time.time()
    pred = {}           # (seed, roster, rec) -> {arm: [K,N] 预测}；YASA 用 seed = -1
    zero_rows = []
    lab_of = {"D3": "D3", "D2": "D2", "SR": "SR"}

    # YASA 校准：只依赖名单
    for roster in rosters:
        rp = rep_all[(rep_all.roster == roster) & (rep_all.step < CALIB["steps"])].sort_values(["step", "slot"])
        rh = torch.tensor(np.stack([yasa_src(r, e) for r, e in zip(rp.record_id, rp.epoch_index)]), dtype=torch.float32)
        rep_h = torch.cat([rh, torch.ones(len(rh), 1)], 1).view(CALIB["steps"], -1, 6).to(dev)
        rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(CALIB["steps"], -1).to(dev)
        Hs, Ys, where = [], [], []
        for rec, nt in nights.items():
            L = labs[(roster, rec)]
            where.append((rec, len(Hs)))
            for k in ("D3", "D2", "SR"):
                for li in L[k]:
                    Hs.append(nt["Hy"][li])
                    Ys.append(torch.tensor(nt["y"][li]))
        Pall = run_calib(W0y, Hs, Ys, rep_h, rep_y)
        for rec, first in where:
            nt, L, k = nights[rec], labs[(roster, rec)], first
            d = {"Y0": nt["ypred"][None]}
            for arm in ("D3", "D2", "SR"):
                n = len(L[arm])
                d["Y_" + arm] = predict_all(nt["Hy"], Pall, k, n)
                k += n
            pred[(-1, roster, rec)] = d
        print(f"YASA roster {roster:02d}: {len(Hs)} calibrations, {time.time() - t0:.0f}s", flush=True)

    # K1：零样本、K0z 与三种标法（复现 bsn_control）
    for seed in seeds:
        base = torch.load(Path(a.heads) / f"seed_{seed}.pt", weights_only=False)
        model = V.ContextHead(384)
        model.load_state_dict(base["state_dict"])
        mean, std = np.asarray(base["mean"], np.float32), np.asarray(base["std"], np.float32)
        W0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], 1)
        aug = lambda h: torch.cat([h, torch.ones(len(h), 1)], 1)    # noqa: E731
        Hk = {}
        for rec, nt in nights.items():
            Hk[rec] = aug(V.hidden(model, mean, std, nt["x"]))
            Hz = aug(V.hidden(model, nt["zmean"], nt["zstd"], nt["x"]))
            with torch.no_grad():
                p0 = (Hk[rec] @ W0.T).argmax(1).numpy()
                pz = (Hz @ W0.T).argmax(1).numpy()
            full = np.ones((1, nt["N"]), bool)
            f0 = V.f1_batch(p0[None], nt["Y1"], full)[0][0]
            fz = V.f1_batch(pz[None], nt["Y1"], full)[0][0]
            fy = V.f1_batch(nt["ypred"][None], nt["Y1"], full)[0][0]
            zero_rows.append(dict(seed=seed, record=rec, K0=float(f0), K0z=float(fz), Y0=float(fy),
                                  K0_kappa=float(kappa_batch(p0[None], nt["y"], full)[0]),
                                  K0z_kappa=float(kappa_batch(pz[None], nt["y"], full)[0]),
                                  Y0_kappa=float(kappa_batch(nt["ypred"][None], nt["y"], full)[0])))
        for roster in rosters:
            rp = rep_all[(rep_all.roster == roster) & (rep_all.step < CALIB["steps"])].sort_values(["step", "slot"])
            R = [[pos.get((r, ee), pos[(r, e)]) for ee in (e - 1, e, e + 1)] for r, e in zip(rp.record_id, rp.epoch_index)]
            rep_h = aug(V.hidden(model, mean, std, np.asarray(w6[np.array(R)], np.float32))).view(CALIB["steps"], -1, 129).to(dev)
            rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(CALIB["steps"], -1).to(dev)
            Hs, Ys, where = [], [], []
            for rec, nt in nights.items():
                L = labs[(roster, rec)]
                where.append((rec, len(Hs)))
                for k in ("D3", "D2", "SR"):
                    for li in L[k]:
                        Hs.append(Hk[rec][li])
                        Ys.append(torch.tensor(nt["y"][li]))
            Pall = run_calib(W0, Hs, Ys, rep_h, rep_y)
            for rec, first in where:
                L, k = labs[(roster, rec)], first
                d = {}
                for arm in ("D3", "D2", "SR"):
                    n = len(L[arm])
                    d["K_" + arm] = predict_all(Hk[rec], Pall, k, n)
                    k += n
                pred[(seed, roster, rec)] = d
            print(f"K1 seed {seed} roster {roster:02d}: {len(Hs)} calibrations, {time.time() - t0:.0f}s", flush=True)

    # ---------- 两两比较
    def arm_labels(roster, rec, arm):
        return [np.array([], int)] if arm in ("Y0", "K0") else labs[(roster, rec)][arm.split("_", 1)[1]]

    pair_rows, cls_rows, abs_rows = [], [], []
    for (pair, masks) in PAIRS:
        xa, xb = pair.split("-", 1)
        yasa_only = xa.startswith("Y") and xb.startswith("Y")
        for seed in ([-1] if yasa_only else seeds):
            for roster in rosters:
                for rec, nt in nights.items():
                    N = nt["N"]
                    pa_all = pred[(-1 if xa.startswith("Y") else seed, roster, rec)][xa]
                    pb_all = pred[(-1 if xb.startswith("Y") else seed, roster, rec)][xb]
                    la, lb = arm_labels(roster, rec, xa), arm_labels(roster, rec, xb)
                    for dname in masks:
                        d = DS[dname]
                        ma = np.stack([far_mask(li, N, d) for li in la])
                        mb = np.stack([far_mask(li, N, d) for li in lb])
                        K = max(len(ma), len(mb))
                        Mm = np.broadcast_to(ma, (K, N)) & np.broadcast_to(mb, (K, N))
                        pa, pb = np.broadcast_to(pa_all, (K, N)), np.broadcast_to(pb_all, (K, N))
                        ok = Mm.sum(1) > 0
                        fa = V.f1_batch(pa, nt["Y1"], Mm)[0]
                        fb = V.f1_batch(pb, nt["Y1"], Mm)[0]
                        ka, kb = kappa_batch(pa, nt["y"], Mm), kappa_batch(pb, nt["y"], Mm)
                        pair_rows.append(dict(seed=seed, roster=roster, record=rec, pair=pair, mask=dname,
                                              diff=float((fa - fb)[ok].mean()) if ok.any() else np.nan,
                                              kappa_diff=float(np.nanmean((ka - kb)[ok])) if ok.any() else np.nan,
                                              kept=float(Mm.sum(1).mean()), N=N))
                        if pair == PRIMARY and dname == "d1":
                            crow = dict(seed=seed, roster=roster, record=rec)
                            oh_a, oh_b = np.eye(5)[pa], np.eye(5)[pb]
                            cma = np.einsum("kn,nc,knd->kcd", Mm.astype(float), nt["Y1"], oh_a)
                            cmb = np.einsum("kn,nc,knd->kcd", Mm.astype(float), nt["Y1"], oh_b)
                            for c, s in enumerate(ST):
                                sup = cma[:, c].sum(1) > 0
                                fa_c = 200 * cma[:, c, c] / np.maximum(cma[:, c].sum(1) + cma[:, :, c].sum(1), 1)
                                fb_c = 200 * cmb[:, c, c] / np.maximum(cmb[:, c].sum(1) + cmb[:, :, c].sum(1), 1)
                                crow[s] = float((fa_c - fb_c)[ok & sup].mean()) if (ok & sup).any() else np.nan
                            cls_rows.append(crow)
    for key, d in pred.items():
        seed, roster, rec = key
        nt = nights[rec]
        row = dict(seed=seed, roster=roster, record=rec)
        for arm, p in d.items():
            if arm == "Y0":
                continue
            M = np.stack([far_mask(li, nt["N"], 1) for li in arm_labels(roster, rec, arm)])
            row[arm] = float(V.f1_batch(p, nt["Y1"], M)[0].mean())
        abs_rows.append(row)

    pr_df, zero_df = pd.DataFrame(pair_rows), pd.DataFrame(zero_rows)
    cl_df, ab_df = pd.DataFrame(cls_rows), pd.DataFrame(abs_rows)

    # ---------- 复现门槛
    gate = {}
    ok_all = True
    yz = float(zero_df[zero_df.seed == seeds[0]].Y0.mean())
    if formal:
        gate["yasa_zero_full"] = dict(now=round(yz, 4), c=round(C_YASA_FULL, 4), ok=bool(abs(yz - C_YASA_FULL) <= GATE_TOL))
        ok_all &= gate["yasa_zero_full"]["ok"]
    else:
        gate["yasa_zero_full_pilot_mean"] = round(yz, 4)
    zref = cref.groupby(["model", "record"]).zero.first()
    zerr = max(abs(r.K0 - zref[(str(r.seed), r.record)]) for r in zero_df.itertuples())
    gate["k1_zero_night_max_err_pp"] = round(float(zerr), 4)
    ok_all &= zerr <= GATE_TOL
    dd = pr_df[(pr_df.pair == "K_D3-K_D2") & (pr_df["mask"] == "d15min")]
    ref = cref.set_index(["model", "roster", "record"]).delta15
    nerr = max(abs(r.diff - ref[(str(r.seed), r.roster, r.record)]) for r in dd.itertuples())
    gate["k_d3_d2_night_max_err_pp"] = round(float(nerr), 4)
    if not formal:
        ok_all &= nerr <= GATE_TOL
    else:
        zs = zero_df.groupby("seed").K0.mean()
        ds = dd.groupby(["seed", "record"])["diff"].mean().groupby("seed").mean()
        bsn = json.loads(BSN_SUMMARY.read_text())["pairs"]["D3-S_R"]["d1"]["by_seed"]
        sr = pr_df[(pr_df.pair == "K_D3-K_SR") & (pr_df["mask"] == "d1")].groupby(["seed", "record"])["diff"].mean().groupby("seed").mean()
        for s in seeds:
            gate[f"seed{s}"] = dict(
                k1_zero=[round(float(zs[s]), 4), round(csum["absolute"]["zero"]["full"]["by_seed"][s], 4)],
                d3_d2=[round(float(ds[s]), 4), round(csum["primary_cover_minus_random_delta15"]["by_seed"][s], 4)],
                d3_sr_vs_bsn=[round(float(sr[s]), 3), bsn[s]])
            ok_all &= abs(zs[s] - csum["absolute"]["zero"]["full"]["by_seed"][s]) <= GATE_TOL
            ok_all &= abs(ds[s] - csum["primary_cover_minus_random_delta15"]["by_seed"][s]) <= GATE_TOL
            ok_all &= abs(sr[s] - bsn[s]) <= GATE_TOL
        tot = float(ds.mean())
        gate["d3_d2_overall"] = [round(tot, 4), round(csum["primary_cover_minus_random_delta15"]["estimate"], 4)]
        ok_all &= abs(tot - csum["primary_cover_minus_random_delta15"]["estimate"]) <= GATE_TOL
    gate["passed"] = bool(ok_all)
    (out / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print("GATE " + json.dumps(gate), flush=True)
    if not ok_all:
        fail("reproduction gate failed; new-arm results are not written")
    if a.records:
        print("PILOT (feasibility only): gate checked, scores not summarised", flush=True)
        print(json.dumps(dict(pair_rows=len(pr_df), elapsed_s=round(time.time() - t0),
                              logits_finite=bool(np.isfinite(pr_df["diff"]).all()))), flush=True)
        print("DONE", flush=True)
        return

    pr_df.to_csv(out / "pairs.csv", index=False)
    zero_df.to_csv(out / "zero_shot_full_window.csv", index=False)
    cl_df.to_csv(out / "perclass_primary_d1.csv", index=False)
    ab_df.to_csv(out / "absolute_own_mask_d1.csv", index=False)
    rng = np.random.default_rng(BOOT_SEED)
    S_IDX = rng.integers(len(seeds), size=(NBOOT, len(seeds)))
    P_IDX = rng.integers(len(recs), size=(NBOOT, len(recs)))

    def two_dim(df, col):
        sd = sorted(df.seed.unique())
        Mx = df.groupby(["seed", "record"])[col].mean().unstack("record").reindex(index=sd, columns=recs).to_numpy()
        sidx = S_IDX if len(sd) == len(seeds) else np.zeros((NBOOT, 1), int)
        bs = np.array([np.nanmean(Mx[sidx[b]][:, P_IDX[b]]) for b in range(NBOOT)])
        subj = np.nanmean(Mx, 0)
        return dict(mean=round(float(np.nanmean(Mx)), 3), ci95=[round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])],
                    by_seed=[round(float(x), 3) for x in np.nanmean(Mx, 1)],
                    subjects_positive=f"{int((subj > 0).sum())}/{int(np.isfinite(subj).sum())}")

    def verdict(ci):
        lo, hi = ci
        if lo >= -TAU and hi <= TAU:
            v = "equivalent_within_tau"
        elif lo > 0:
            v = "calibration_helps"
        elif hi < 0:
            v = "calibration_hurts"
        else:
            v = "unresolved"
        return dict(verdict=v, lead_exceeds_tau=bool(lo > TAU or hi < -TAU))

    summ = dict(stage="development, HMC-50; YASA 0.8.1 eeg+eog (no EMG/demographics) and full-source K1 seeds 0-4; "
                      "8 fixed replay rosters", gate=gate, primary=f"{PRIMARY} at mask d1", pairs={}, kappa={})
    for (pair, mk), g in pr_df.groupby(["pair", "mask"]):
        s = two_dim(g, "diff")
        s["kept_share"] = round(float((g.kept / g.N).mean()), 3)
        summ["pairs"].setdefault(pair, {})[mk] = s
        summ["kappa"].setdefault(pair, {})[mk] = two_dim(g, "kappa_diff")
    zd = zero_df.copy()
    zd["K0z-K0"], zd["Y0-K0"] = zd.K0z - zd.K0, zd.Y0 - zd.K0
    zd["K0z-K0_kappa"], zd["Y0-K0_kappa"] = zd.K0z_kappa - zd.K0_kappa, zd.Y0_kappa - zd.K0_kappa
    for c in ("K0z-K0", "Y0-K0"):
        summ["pairs"][c] = {"full_window": two_dim(zd, c)}
        summ["kappa"][c] = {"full_window": two_dim(zd, c + "_kappa")}
    summ["primary_verdict"] = verdict(summ["pairs"][PRIMARY]["d1"]["ci95"])
    summ["primary_verdict_sensitivity_d0"] = verdict(summ["pairs"][PRIMARY]["d0"]["ci95"])
    summ["zero_shot_full_window"] = {c: round(float(zero_df[c].mean()), 2) for c in
                                     ("Y0", "K0", "K0z", "Y0_kappa", "K0_kappa", "K0z_kappa")}
    summ["absolute_own_mask_d1"] = {c: round(float(ab_df.groupby(["seed", "record"])[c].mean().mean()), 2)
                                    for c in Y_ARMS + K_ARMS}
    summ["perclass_primary_d1"] = {s: two_dim(cl_df, s) for s in ST}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summ, indent=1, ensure_ascii=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
