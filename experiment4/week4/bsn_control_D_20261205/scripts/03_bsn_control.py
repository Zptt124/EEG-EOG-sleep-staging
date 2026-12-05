"""D（12-05 轮，开发集，单人）：等量 60 段标注下，BayesSleepNet 式散点选样 vs 我们的三块覆盖选位。

固定设计（与 C 的 full_source_C_20261202 / strong_layout_C_20261203 相同）
  HMC-50 开发集；起点 = 全标签 K1 BiGRU seed 0–4（01 号脚本本机重训）；8 套固定回放名单 01,05,09,13,17,21,26,30；
  末层校准 v02（Linear(128,5)、Adam 3e-3、200 步、平滑 0.1、回放权重 1、L2-SP λ=0.1），每个方案从同一起点重新开始；
  K1 上下文用原夜真实邻居（只有中心段的标签进入校准）。

方案（每晚预算都是 60 个 30 秒段）
  D3     覆盖三块 3×10 分钟（selections.csv 原样复用，sha b086d111…）
  D2     随机三块 3×10 分钟，每晚每名单 40 组（同上文件）
  S_U    BayesSleepNet 式散点：起点模型开 MC dropout（K1 的 proj 层 Dropout 0.2）前向 50 次，
         逐段量化不确定性 QU = −Σ_c σ_c · log p̄_c（= 他们代码里 −Σ p̄ log p̄ · σ/p̄，指数 1），
         按 QU 升序排序后等距取 60 个秩：rank = floor(j·N/60), j = 0..59（他们代码是 sorted[::int(1/p)]，从最确定的一端开始）。
         依赖起点 seed，不依赖名单。MC dropout 的随机数：torch.manual_seed(20261205 + 1000·seed + night_idx)。
  S_top  解释性：同一 QU 下取最不确定的 60 段（纯不确定性主动学习）。
  S_R    随机散点：窗口内无放回均匀抽 60 段，每晚每名单 40 组，PCG64(SeedSequence([20261205, 11, roster, night_idx]))。
  说明：BayesSleepNet 原文还用全模型微调 200 轮、第二阶段把最不确定的 10% 移出评分；本轮只移植“选样规则”，
        校准器和评分对所有方案相同，以便只比较“挑哪 60 段”。代码依据 github.com/yuty2009/bayesugal @2618084。

评分（逐人五类等权 Macro-F1，分母 0 的类计 0；两两共同掩码）
  散点方案无法使用 15 分钟隔离带（60 段 × ±30 段会盖满整晚），所以本轮主口径 = 去掉两方所有标注段及其前后各 1 段（K1 上下文）。
  敏感性：只去掉标注段本身（d=0）。块方案之间另报 Δ=15 分钟（复现门槛用）。
  主比较（唯一）：D3 − S_U，d=1。
  次要：S_U − S_R（他们的不确定性排序是否优于随机散点）；S_R − D2（纯布局：散点 vs 三块，都随机）；D3 − S_R。
  解释性：S_top − S_R；S_U − D2。
  随机方案配对：与固定方案配对时对 40 组分别算差再平均；两个随机方案之间按样本序号一一配对。
  聚合：每个 (seed, 名单, 晚) 先对有效配对平均 → 名单等权平均 → [seed × 人] 矩阵。
  区间：人和 seed 两个维度各自有放回重抽，10,000 次，PCG64(20261205)，百分位 95%。名单是固定设计。
  判读（τ = 1 pp，先判等价，事先写定）：
    −1 ≤ lower 且 upper ≤ +1 → equivalent_within_tau（并报方向）
    否则 lower > 0 → blocks_lead；否则 upper < 0 → scatter_lead；其余 unresolved
    lead_exceeds_tau 仅当区间整体高于 +1 或低于 −1。
复现门槛（任一不过则 exit 1，不输出任何新方案的结果）
  1) 零样本整窗 Macro-F1 逐 seed 与 C 的 by_seed 相差 ≤ 0.02 pp；
  2) D3 − D2（Δ=15 两两掩码）逐 seed 与 C 的 by_seed 相差 ≤ 0.02 pp，总体与 C 的 +1.540 相差 ≤ 0.02 pp。
  逐晚最大误差和超过 0.02 pp 的单元比例只报告，不作门槛（跨机器 GPU 浮点可能让个别 argmax 翻转）。
另报：各方案自身口径的绝对分（不用于相减）、标注段的阶段构成、标注片段数（阅片切换次数的代理）、主比较的逐类差值、
      掩码保留段数、S_U 与 S_top 的重合率。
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
sys.path.insert(0, str(HERE))
from bsn_common import (V, W6, FEATS, REPLAY, ENGINE, SELECTIONS, OUT_BIG, ROSTERS, SEEDS, FROZEN)  # noqa: E402

BUDGET, SUB, M_RAND, MC_T = 60, 20, 40, 50
CALIB = V.CALIB
TAU = 1.0
BOOT_SEED, NBOOT = 20261205, 10000
ST = ["W", "N1", "N2", "N3", "REM"]
ARMS = ["D3", "D2", "S_U", "S_top", "S_R"]
PAIRS = ["D3-S_U", "S_U-S_R", "S_R-D2", "D3-S_R", "S_top-S_R", "S_U-D2", "D3-D2"]
PRIMARY = "D3-S_U"
DS = {"d1": 1, "d0": 0, "d15min": 30}      # 掩码：标注段前后各排除的段数
GATE_TOL = 0.02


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


def runs(lab):
    s = np.sort(lab)
    return int(1 + (np.diff(s) > 1).sum())


def main():
    ap = argparse.ArgumentParser()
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
    cref = pd.read_csv(HERE / "inputs/c_full_source_per_night.csv")
    csum = json.loads((HERE / "inputs/c_full_source_summary.json").read_text())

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
        x, y, (w0, w1) = Z[f"{rec}_x"], Z[f"{rec}_y"].astype(np.int64), Z[f"{rec}_win"]
        cent = np.arange(w0, w1)
        if (y[cent] < 0).any():
            fail(f"{rec}: unscored epochs in window")
        nights[rec] = dict(x=x[V.k1(len(y))[cent]], y=y[cent], w0=int(w0), N=len(cent))

    def sub_idx(starts, w0):
        return np.sort(np.concatenate([np.arange(int(s) - w0, int(s) - w0 + SUB) for s in str(starts).split(";")]))

    pair_rows, abs_rows, cls_rows, lab_rows, gate_rows, zero_rows, sel_rows = [], [], [], [], [], [], []
    t0 = time.time()
    for seed in seeds:
        base = torch.load(Path(a.heads) / f"seed_{seed}.pt", weights_only=False)
        model = V.ContextHead(384)
        model.load_state_dict(base["state_dict"])
        mean, std = np.asarray(base["mean"], np.float32), np.asarray(base["std"], np.float32)
        W0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], 1)
        aug = lambda h: torch.cat([h, torch.ones(len(h), 1)], 1)    # noqa: E731
        # 每晚：隐藏层、零样本预测、MC dropout 不确定性与 S_U / S_top 选样（不依赖名单）
        per = {}
        for rec, nt in nights.items():
            H = aug(V.hidden(model, mean, std, nt["x"]))
            with torch.no_grad():
                pred0 = (H @ W0.T).argmax(1).numpy()
                torch.manual_seed(20261205 + 1000 * seed + rec_index[rec])
                probs = []
                for _ in range(MC_T):
                    Hd = aug(V.hidden(model, mean, std, nt["x"], train=True))
                    probs.append(torch.softmax(Hd @ W0.T, 1))
                P = torch.stack(probs)
                pbar, sd = P.mean(0), P.std(0)
                qu = (-(sd * torch.log(pbar + 1e-10)).sum(1)).numpy()
            order = np.argsort(qu, kind="stable")
            N = nt["N"]
            s_u = np.sort(order[(np.arange(BUDGET) * N) // BUDGET])
            s_top = np.sort(order[-BUDGET:])
            if len(np.unique(s_u)) != BUDGET:
                fail(f"{rec}: S_U has duplicate picks")
            Y1 = np.eye(5, dtype=np.float32)[nt["y"]]
            f0, _, _ = V.f1_batch(pred0[None], Y1, np.ones((1, N), bool))
            zero_rows.append(dict(seed=seed, record=rec, zero=float(f0[0])))
            per[rec] = dict(H=H, pred0=pred0, s_u=s_u, s_top=s_top, Y1=Y1)
            sel_rows.append(dict(seed=seed, roster=0, record=rec, arm="S_U", sample=0, epochs=";".join(map(str, s_u + nt["w0"]))))
            sel_rows.append(dict(seed=seed, roster=0, record=rec, arm="S_top", sample=0, epochs=";".join(map(str, s_top + nt["w0"]))))
        for roster in rosters:
            rp = rep_all[(rep_all.roster == roster) & (rep_all.step < CALIB["steps"])].sort_values(["step", "slot"])
            R = [[pos.get((r, ee), pos[(r, e)]) for ee in (e - 1, e, e + 1)] for r, e in zip(rp.record_id, rp.epoch_index)]
            rep_h = aug(V.hidden(model, mean, std, np.asarray(w6[np.array(R)], np.float32))).view(CALIB["steps"], -1, 129).to(dev)
            rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(CALIB["steps"], -1).to(dev)
            tasks, layout = [], {}
            for rec, nt in nights.items():
                g = sel[(sel.roster == roster) & (sel.record == rec)]
                d3 = sub_idx(g[g.arm == "D3"].starts.iloc[0], nt["w0"])
                d2 = [sub_idx(s, nt["w0"]) for s in g[g.arm == "D2"].sort_values("sample").starts]
                if len(d2) != M_RAND or len(d3) != BUDGET or any(len(s) != BUDGET for s in d2):
                    fail(f"{rec} roster {roster}: unexpected block selections")
                rng = np.random.default_rng(np.random.SeedSequence([20261205, 11, roster, rec_index[rec]]))
                s_r = [np.sort(rng.choice(nt["N"], BUDGET, replace=False)) for _ in range(M_RAND)]
                labs = {"D3": [d3], "D2": d2, "S_U": [per[rec]["s_u"]], "S_top": [per[rec]["s_top"]], "S_R": s_r}
                layout[rec] = (len(tasks), labs)
                for arm in ARMS:
                    for li in labs[arm]:
                        tasks.append(li)
                if seed == seeds[0]:
                    for i, li in enumerate(s_r):
                        sel_rows.append(dict(seed=-1, roster=roster, record=rec, arm="S_R", sample=i, epochs=";".join(map(str, li + nt["w0"]))))
                for arm in ARMS:
                    for li in labs[arm]:
                        lab_rows.append(dict(seed=seed, roster=roster, record=rec, arm=arm, runs=runs(li),
                                             **{s: int((nt["y"][li] == k).sum()) for k, s in enumerate(ST)}))
            # 逐晚构造校准输入并分批在 GPU 上校准
            Hs, Ys, owners = [], [], []
            for rec, (first, labs) in layout.items():
                for arm in ARMS:
                    for li in labs[arm]:
                        Hs.append(per[rec]["H"][li])
                        Ys.append(torch.tensor(nights[rec]["y"][li]))
            Hs, Ys = torch.stack(Hs), torch.stack(Ys)
            Ps = []
            for i in range(0, len(Hs), 1200):
                h, y = Hs[i:i + 1200].to(dev), Ys[i:i + 1200].to(dev)
                Ps.append(calibrate(W0.to(dev), h, y, torch.ones_like(y, dtype=torch.bool), rep_h, rep_y, CALIB["lr"],
                                    CALIB["alpha"], CALIB["lam"], CALIB["eps"], [CALIB["steps"]])[CALIB["steps"]].cpu())
            Pall = torch.cat(Ps)
            for rec, (first, labs) in layout.items():
                nt, pr0 = nights[rec], per[rec]
                N, Y1 = nt["N"], pr0["Y1"]
                k = first
                pred, labl = {}, {}
                for arm in ARMS:
                    n = len(labs[arm])
                    with torch.no_grad():
                        pred[arm] = torch.einsum("nd,bkd->bnk", pr0["H"], Pall[k:k + n]).argmax(-1).numpy()
                    labl[arm] = labs[arm]
                    k += n
                arow = dict(seed=seed, roster=roster, record=rec)
                for arm in ARMS:
                    M = np.stack([far_mask(li, N, 1) for li in labl[arm]])
                    fa, _, _ = V.f1_batch(pred[arm], Y1, M)
                    arow[arm] = float(fa.mean())
                abs_rows.append(arow)
                for pair in PAIRS:
                    xa, xb = pair.split("-", 1)
                    for dname, d in DS.items():
                        if d == 30 and pair != "D3-D2":
                            continue
                        ma = np.stack([far_mask(li, N, d) for li in labl[xa]])
                        mb = np.stack([far_mask(li, N, d) for li in labl[xb]])
                        K = max(len(ma), len(mb))
                        Mm = np.broadcast_to(ma, (K, N)) & np.broadcast_to(mb, (K, N))
                        pa, pb = np.broadcast_to(pred[xa], (K, N)), np.broadcast_to(pred[xb], (K, N))
                        ok = Mm.sum(1) > 0
                        fa, _, _ = V.f1_batch(pa, Y1, Mm)
                        fb, _, _ = V.f1_batch(pb, Y1, Mm)
                        pair_rows.append(dict(seed=seed, roster=roster, record=rec, pair=pair, mask=dname,
                                              diff=float((fa - fb)[ok].mean()) if ok.any() else np.nan,
                                              kept=float(Mm.sum(1).mean()), N=N))
                        if pair == PRIMARY and dname == "d1":
                            oh_a, oh_b = np.eye(5)[pa], np.eye(5)[pb]
                            cma = np.einsum("kn,nc,knd->kcd", Mm.astype(float), Y1, oh_a)
                            cmb = np.einsum("kn,nc,knd->kcd", Mm.astype(float), Y1, oh_b)
                            crow = dict(seed=seed, roster=roster, record=rec)
                            for c, s in enumerate(ST):
                                sup = cma[:, c].sum(1) > 0
                                fa_c = 200 * cma[:, c, c] / np.maximum(cma[:, c].sum(1) + cma[:, :, c].sum(1), 1)
                                fb_c = 200 * cmb[:, c, c] / np.maximum(cmb[:, c].sum(1) + cmb[:, :, c].sum(1), 1)
                                crow[s] = float((fa_c - fb_c)[ok & sup].mean()) if (ok & sup).any() else np.nan
                            cls_rows.append(crow)
            # 本 (seed, 名单) 的复现门槛：D3−D2 Δ=15 与 C 逐晚对照
            mine = pd.DataFrame([r for r in pair_rows if r["seed"] == seed and r["roster"] == roster
                                 and r["pair"] == "D3-D2" and r["mask"] == "d15min"]).set_index("record")["diff"]
            ref = cref[(cref.model == str(seed)) & (cref.roster == roster)].set_index("record").loc[mine.index, "delta15"]
            err = (mine - ref).abs()
            gate_rows.append(dict(seed=seed, roster=roster, max_err=float(err.max()), share_over_tol=float((err > GATE_TOL).mean())))
            print(f"seed {seed} roster {roster:02d}: {len(Hs)} calibrations, night max |D3-D2 err| {err.max():.4f} pp, "
                  f"{time.time() - t0:.0f}s", flush=True)

    pr_df, ab_df, cl_df = pd.DataFrame(pair_rows), pd.DataFrame(abs_rows), pd.DataFrame(cls_rows)
    lab_df, gate_df, zero_df = pd.DataFrame(lab_rows), pd.DataFrame(gate_rows), pd.DataFrame(zero_rows)
    gate_df.to_csv(out / "gate_per_seed_roster.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(out / "selections_scatter.csv", index=False)

    # ---------- 复现门槛（先于任何新方案结果）
    gate = dict(zero_by_seed={}, d3_d2_by_seed={})
    zs = zero_df.groupby("seed").zero.mean()
    dd = pr_df[(pr_df.pair == "D3-D2") & (pr_df["mask"] == "d15min")].groupby(["seed", "record"])["diff"].mean().groupby("seed").mean()
    ok_all = True
    # 逐晚零样本对照（小试与正式都检查）
    zref = cref[cref.model.isin([str(s) for s in seeds])].groupby(["model", "record"]).zero.first()
    zerr = max(abs(r.zero - zref[(str(r.seed), r.record)]) for r in zero_df.itertuples())
    gate["zero_night_max_err_pp"] = round(float(zerr), 4)
    ok_all &= zerr <= GATE_TOL
    if not formal:
        # 小试只核对逐晚：D3−D2 Δ=15 与零样本逐晚误差都不超过 0.02 pp
        ok_all &= bool(gate_df.max_err.max() <= GATE_TOL)
    for s in (seeds if formal else []):
        cz = csum["absolute"]["zero"]["full"]["by_seed"][s]
        cd = csum["primary_cover_minus_random_delta15"]["by_seed"][s]
        gate["zero_by_seed"][s] = dict(now=round(float(zs[s]), 4), c=round(cz, 4), ok=bool(abs(zs[s] - cz) <= GATE_TOL))
        gate["d3_d2_by_seed"][s] = dict(now=round(float(dd[s]), 4), c=round(cd, 4), ok=bool(abs(dd[s] - cd) <= GATE_TOL))
        ok_all &= gate["zero_by_seed"][s]["ok"] and gate["d3_d2_by_seed"][s]["ok"]
    if formal:
        tot = float(dd.mean())
        c_tot = csum["primary_cover_minus_random_delta15"]["estimate"]
        gate["d3_d2_overall"] = dict(now=round(tot, 4), c=round(c_tot, 4), ok=bool(abs(tot - c_tot) <= GATE_TOL))
        ok_all &= gate["d3_d2_overall"]["ok"]
    gate["night_max_err_pp"] = round(float(gate_df.max_err.max()), 4)
    gate["night_share_over_0.02"] = round(float(gate_df.share_over_tol.mean()), 4)
    gate["passed"] = bool(ok_all)
    (out / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print("GATE " + json.dumps(gate), flush=True)
    if not ok_all:
        fail("reproduction gate failed; new-arm results are not written")
    if a.records:
        print("PILOT (feasibility only): gate checked, scores not summarised", flush=True)
        print(json.dumps(dict(calibration_rows=len(pr_df), elapsed_s=round(time.time() - t0), seeds=seeds, rosters=rosters)), flush=True)
        print("DONE", flush=True)
        return

    pr_df.to_csv(out / "pairs.csv", index=False)
    ab_df.to_csv(out / "absolute_own_mask_d1.csv", index=False)
    cl_df.to_csv(out / "perclass_primary_d1.csv", index=False)
    lab_df.to_csv(out / "label_counts.csv", index=False)
    rng = np.random.default_rng(BOOT_SEED)
    S_IDX = rng.integers(len(seeds), size=(NBOOT, len(seeds)))
    P_IDX = rng.integers(len(recs), size=(NBOOT, len(recs)))

    def two_dim(df, col):
        Mx = df.groupby(["seed", "record"])[col].mean().unstack("record").reindex(index=seeds, columns=recs).to_numpy()
        est = float(np.nanmean(Mx))
        bs = np.array([np.nanmean(Mx[S_IDX[b]][:, P_IDX[b]]) for b in range(NBOOT)])
        subj = np.nanmean(Mx, 0)
        return dict(mean=round(est, 3), ci95=[round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])],
                    by_seed=[round(float(x), 3) for x in np.nanmean(Mx, 1)],
                    subjects_positive=f"{int((subj > 0).sum())}/{int(np.isfinite(subj).sum())}")

    def verdict(ci):
        lo, hi = ci
        if lo >= -TAU and hi <= TAU:
            v = "equivalent_within_tau"
        elif lo > 0:
            v = "blocks_lead"
        elif hi < 0:
            v = "scatter_lead"
        else:
            v = "unresolved"
        return dict(verdict=v, direction="blocks(D3)" if lo + hi > 0 else "scatter(S_U)", lead_exceeds_tau=bool(lo > TAU or hi < -TAU))

    summ = dict(stage="development, HMC-50, full-source K1 seeds 0-4, 8 fixed replay rosters", gate=gate,
                primary=f"{PRIMARY} at mask d1 (labelled epochs of both arms +-1 epoch removed), per-subject 5-class Macro-F1",
                pairs={}, absolute_own_mask_d1={}, perclass_primary_d1={}, label_composition={}, fragments={})
    for (pair, mk), g in pr_df.groupby(["pair", "mask"]):
        s = two_dim(g, "diff")
        s["kept_epochs_mean"] = round(float(g.kept.mean()), 1)
        s["kept_share"] = round(float((g.kept / g.N).mean()), 3)
        summ["pairs"].setdefault(pair, {})[mk] = s
    summ["primary_verdict"] = verdict(summ["pairs"][PRIMARY]["d1"]["ci95"])
    summ["primary_verdict_sensitivity_d0"] = verdict(summ["pairs"][PRIMARY]["d0"]["ci95"])
    for arm in ARMS:
        summ["absolute_own_mask_d1"][arm] = round(float(ab_df.groupby(["seed", "record"])[arm].mean().mean()), 2)
    summ["absolute_own_mask_d1"]["zero_shot_full_window"] = round(float(zero_df.zero.mean()), 2)
    for s in ST:
        summ["perclass_primary_d1"][s] = two_dim(cl_df, s)
    lc = lab_df.groupby("arm")[ST + ["runs"]].mean().round(2)
    summ["label_composition"] = lc[ST].to_dict(orient="index")
    summ["fragments"] = lc["runs"].to_dict()
    ov = [len(np.intersect1d(np.array(r1.split(";")), np.array(r2.split(";")))) / BUDGET
          for r1, r2 in zip(pd.DataFrame(sel_rows).query("arm == 'S_U'").epochs, pd.DataFrame(sel_rows).query("arm == 'S_top'").epochs)]
    summ["s_u_s_top_overlap"] = round(float(np.mean(ov)), 3)
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summ, indent=1, ensure_ascii=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
