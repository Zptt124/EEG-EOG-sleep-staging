"""D（12-05 轮二，开发集，单人）：同样 60 段标注预算下的"分散程度–分数"曲线。

固定设计与 03_bsn_control.py 相同：HMC-50；全标签 K1 seed 0–4（01 号重训，SHA 与 C 一致）；8 套回放名单；校准器 v02；
K1 上下文用原夜真实邻居。

方案（每晚 60 段；全部随机，选块不读标签）
  R_k，k ∈ {1, 2, 3, 4, 6, 10, 12, 20, 30, 60}：把分析窗口按段数等分成 k 份
      （第 t 份为 [floor(tN/k), floor((t+1)N/k))），每份里随机放一个长 L = 60/k 段的连续块（起点步长 1，整块落在本份内）。
      k=1 是随机单块 30 分钟，k=60 是"每 1/60 晚随机一段"的分层散点。
  S_free：窗口内无放回均匀随机 60 段（不分层；与 03 的 S_R 同规则，种子不同）。
  D3 / D2：复用 selections.csv（复现门槛，并作为三块布局的参照）。
  B 建议的两组"受 BayesSleepNet 启发的连续块"（需加 --b-arms 才运行；12-05 按用户要求本轮不跑）（三块布局，候选网格与 D2/D3 相同：按段数三等分，20 段子块、步长 5）：
    U_max：每个时段选块内平均 QU 最高的子块（纯不确定性）；
    U_med：每个时段把子块按块内平均 QU 排序，取中位秩 floor((n−1)/2) 的子块（BayesSleepNet 式分层的单块版本）。
    QU 与 03 相同：起点模型 MC dropout 50 次，QU = −Σ σ·log p̄；随机数 torch.manual_seed(20261205 + 1000·seed + night_idx)。
    选块依赖起点 seed，不依赖名单。
  每晚每名单每个随机方案 20 组，PCG64(SeedSequence([20261205, 13, k, roster, night_idx]))；S_free 用 k=0。
  同一名单的 5 个 seed 共用选块。

评分：逐人五类等权 Macro-F1（分母 0 的类计 0），两两共同掩码。
  主口径 d1：去掉两方所有标注段及其前后各 1 段；敏感性 d0。随机方案两两按样本序号配对，先在样本上平均。
  聚合：(seed, 名单, 晚) → 名单等权 → [seed × 人]；区间：人和 seed 两维各自重抽 10,000 次，PCG64(20261206)，95% 百分位。
估计量
  主：差距 G(k) = R_60 − R_k（离"完全分层打散"还差多少），k = 1..30。
  次：增益 Δ(k) = R_k − R_1（比随机单块多多少）。
  解释性：S_free − R_60（分层 vs 不分层的散点）。
  B 的块对照（三块之间，沿用四臂主分析的 Δ=15 分钟两两共同掩码；敏感性 Δ=0）：
    U_max − D2、U_med − D2（不确定性选块 vs 随机三块）；D3 − U_max、D3 − U_med（覆盖 vs 不确定性选块）。
    判读同 τ = 1 pp 规则（先判等价，再判方向），各自报告，不做多重比较校正，作为开发集证据。
判读（τ = 1 pp，事先写定）
  若 G(k) 的 95% 区间上限 ≤ +1，记为"与完全打散相差在 1 pp 以内"。
  k* = 满足上述条件的最小 k（要求比它更大的所有 k 也都满足，避免偶然穿插）；若没有，k* = none。
  曲线形状只作描述，不另做显著性检验。
复现门槛（不过就 exit 1，不写出新方案结果）
  零样本整窗逐晚与 C 相差 ≤ 0.02 pp；D3 − D2（Δ=15）逐晚与 C 相差 ≤ 0.02 pp；正式运行另核逐 seed 和总体 +1.540。
另报：各方案自身口径的绝对分（d1，只作描述）、实际片段数（相邻块合并后的连续段数）、标注段阶段构成、
      各方案平均掩码保留比例。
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

BUDGET, SUB, SUBSTEP, M, MC_T = 60, 20, 5, 20, 50
KS = [1, 2, 3, 4, 6, 10, 12, 20, 30, 60]
CALIB = V.CALIB
TAU = 1.0
BOOT_SEED, NBOOT = 20261206, 10000
ST = ["W", "N1", "N2", "N3", "REM"]
RAND_ARMS = [f"R{k}" for k in KS] + ["S_free"]
PAIRS = [f"R60-R{k}" for k in KS[:-1]] + [f"R{k}-R1" for k in KS[1:]] + ["S_free-R60"]
BPAIRS = ["U_max-D2", "U_med-D2", "D3-U_max", "D3-U_med"]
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


def strat_blocks(rng, N, k):
    L = BUDGET // k
    out = []
    for t in range(k):
        lo, hi = (t * N) // k, ((t + 1) * N) // k
        if hi - lo < L:
            fail(f"part too short: N={N}, k={k}")
        s = int(rng.integers(lo, hi - L + 1))
        out.append(np.arange(s, s + L))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heads", default=str(OUT_BIG / "full_source_heads"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", default="", help="pilot: comma list; feasibility only")
    ap.add_argument("--rosters", default=",".join(map(str, ROSTERS)))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--b-arms", action="store_true", help="also run B's U_max/U_med block arms (off by default; 12-05 user: not yet)")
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

    # 选块：只依赖名单与晚，先全部生成并冻结
    plan = {}
    sel_rows, lab_rows = [], []
    for roster in rosters:
        for rec, nt in nights.items():
            N = nt["N"]
            g = sel[(sel.roster == roster) & (sel.record == rec)]
            labs = {"D3": [sub_idx(g[g.arm == "D3"].starts.iloc[0], nt["w0"])],
                    "D2": [sub_idx(s, nt["w0"]) for s in g[g.arm == "D2"].sort_values("sample").starts]}
            for k in KS:
                rng = np.random.default_rng(np.random.SeedSequence([20261205, 13, k, roster, rec_index[rec]]))
                labs[f"R{k}"] = [np.sort(strat_blocks(rng, N, k)) for _ in range(M)]
            rng = np.random.default_rng(np.random.SeedSequence([20261205, 13, 0, roster, rec_index[rec]]))
            labs["S_free"] = [np.sort(rng.choice(N, BUDGET, replace=False)) for _ in range(M)]
            for arm, L in labs.items():
                for i, li in enumerate(L):
                    if len(np.unique(li)) != BUDGET:
                        fail(f"{rec} roster {roster} {arm}: not {BUDGET} distinct epochs")
                    if arm not in ("D3", "D2"):
                        sel_rows.append(dict(roster=roster, record=rec, arm=arm, sample=i, epochs=";".join(map(str, li + nt["w0"]))))
                    lab_rows.append(dict(roster=roster, record=rec, arm=arm, sample=i, runs=runs(li),
                                         **{s: int((nt["y"][li] == c).sum()) for c, s in enumerate(ST)}))
            plan[(roster, rec)] = labs
    print(f"selections frozen: {len(sel_rows)} random schemes", flush=True)

    UARMS = ["U_max", "U_med"] if a.b_arms else []
    arms_all = ["D3", "D2"] + UARMS + RAND_ARMS
    pair_rows, abs_rows, gate_rows, zero_rows = [], [], [], []
    t0 = time.time()
    for seed in seeds:
        base = torch.load(Path(a.heads) / f"seed_{seed}.pt", weights_only=False)
        model = V.ContextHead(384)
        model.load_state_dict(base["state_dict"])
        mean, std = np.asarray(base["mean"], np.float32), np.asarray(base["std"], np.float32)
        W0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], 1)
        aug = lambda h: torch.cat([h, torch.ones(len(h), 1)], 1)    # noqa: E731
        per = {}
        for rec, nt in nights.items():
            H = aug(V.hidden(model, mean, std, nt["x"]))
            with torch.no_grad():
                pred0 = (H @ W0.T).argmax(1).numpy()
                torch.manual_seed(20261205 + 1000 * seed + rec_index[rec])
                probs = []
                for _ in range(MC_T if a.b_arms else 0):
                    Hd = aug(V.hidden(model, mean, std, nt["x"], train=True))
                    probs.append(torch.softmax(Hd @ W0.T, 1))
                if a.b_arms:
                    P = torch.stack(probs)
                    qu = (-(P.std(0) * torch.log(P.mean(0) + 1e-10)).sum(1)).numpy()
            N = nt["N"]
            cuts = [0, N // 3, 2 * N // 3, N]
            umax, umed = [], []
            for t in (range(3) if a.b_arms else []):
                cands = [np.arange(s, s + SUB) for s in range(cuts[t], cuts[t + 1] - SUB + 1, SUBSTEP)]
                bq = np.array([qu[c].mean() for c in cands])
                order = np.argsort(bq, kind="stable")
                umax.append(cands[int(np.argmax(bq))])
                umed.append(cands[int(order[(len(order) - 1) // 2])])
            Y1 = np.eye(5, dtype=np.float32)[nt["y"]]
            f0, _, _ = V.f1_batch(pred0[None], Y1, np.ones((1, N), bool))
            zero_rows.append(dict(seed=seed, record=rec, zero=float(f0[0])))
            per[rec] = dict(H=H, Y1=Y1)
            if a.b_arms:
                per[rec].update(U_max=[np.sort(np.concatenate(umax))], U_med=[np.sort(np.concatenate(umed))])
            for arm in UARMS:
                li = per[rec][arm][0]
                sel_rows.append(dict(roster=-seed - 1, record=rec, arm=arm, sample=0, epochs=";".join(map(str, li + nt["w0"]))))
                lab_rows.append(dict(roster=-seed - 1, record=rec, arm=arm, sample=0, runs=runs(li),
                                     **{s: int((nt["y"][li] == c).sum()) for c, s in enumerate(ST)}))
        for roster in rosters:
            rp = rep_all[(rep_all.roster == roster) & (rep_all.step < CALIB["steps"])].sort_values(["step", "slot"])
            R = [[pos.get((r, ee), pos[(r, e)]) for ee in (e - 1, e, e + 1)] for r, e in zip(rp.record_id, rp.epoch_index)]
            rep_h = aug(V.hidden(model, mean, std, np.asarray(w6[np.array(R)], np.float32))).view(CALIB["steps"], -1, 129).to(dev)
            rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(CALIB["steps"], -1).to(dev)
            Hs, Ys, layout = [], [], {}
            for rec in nights:
                labs = dict(plan[(roster, rec)], **{u: per[rec][u] for u in UARMS})
                layout[rec] = len(Hs)
                for arm in arms_all:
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
            for rec, first in layout.items():
                labs = dict(plan[(roster, rec)], **{u: per[rec][u] for u in UARMS})
                N, Y1 = nights[rec]["N"], per[rec]["Y1"]
                pred, k = {}, first
                for arm in arms_all:
                    n = len(labs[arm])
                    with torch.no_grad():
                        pred[arm] = torch.einsum("nd,bkd->bnk", per[rec]["H"], Pall[k:k + n]).argmax(-1).numpy()
                    k += n
                arow = dict(seed=seed, roster=roster, record=rec)
                for arm in RAND_ARMS:
                    Mo = np.stack([far_mask(li, N, 1) for li in labs[arm]])
                    fa, _, _ = V.f1_batch(pred[arm], Y1, Mo)
                    arow[arm] = float(fa.mean())
                    arow[f"{arm}_kept"] = float(Mo.sum(1).mean() / N)
                abs_rows.append(arow)
                todo = [(p, dn, d) for p in PAIRS for dn, d in (("d1", 1), ("d0", 0))] + [("D3-D2", "d15min", 30)] \
                    + [(p, dn, d) for p in (BPAIRS if a.b_arms else []) for dn, d in (("d15min", 30), ("d0", 0))]
                for pair, dname, d in todo:
                    xa, xb = pair.split("-", 1)
                    ma = np.stack([far_mask(li, N, d) for li in labs[xa]])
                    mb = np.stack([far_mask(li, N, d) for li in labs[xb]])
                    K = max(len(ma), len(mb))
                    Mm = np.broadcast_to(ma, (K, N)) & np.broadcast_to(mb, (K, N))
                    ok = Mm.sum(1) > 0
                    fa, _, _ = V.f1_batch(np.broadcast_to(pred[xa], (K, N)), Y1, Mm)
                    fb, _, _ = V.f1_batch(np.broadcast_to(pred[xb], (K, N)), Y1, Mm)
                    pair_rows.append(dict(seed=seed, roster=roster, record=rec, pair=pair, mask=dname,
                                          diff=float((fa - fb)[ok].mean()) if ok.any() else np.nan,
                                          kept=float(Mm.sum(1).mean()), N=N))
            mine = pd.DataFrame([r for r in pair_rows if r["seed"] == seed and r["roster"] == roster
                                 and r["pair"] == "D3-D2"]).set_index("record")["diff"]
            ref = cref[(cref.model == str(seed)) & (cref.roster == roster)].set_index("record").loc[mine.index, "delta15"]
            err = (mine - ref).abs()
            gate_rows.append(dict(seed=seed, roster=roster, max_err=float(err.max()), share_over_tol=float((err > GATE_TOL).mean())))
            print(f"seed {seed} roster {roster:02d}: {len(Hs)} calibrations, night max |D3-D2 err| {err.max():.4f} pp, "
                  f"{time.time() - t0:.0f}s", flush=True)

    pr_df, ab_df = pd.DataFrame(pair_rows), pd.DataFrame(abs_rows)
    gate_df, zero_df, lab_df = pd.DataFrame(gate_rows), pd.DataFrame(zero_rows), pd.DataFrame(lab_rows)
    gate_df.to_csv(out / "gate_per_seed_roster.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(out / "selections_dispersion.csv", index=False)   # U_max/U_med 行：roster = −(seed+1)
    gate = {}
    zref = cref[cref.model.isin([str(s) for s in seeds])].groupby(["model", "record"]).zero.first()
    zerr = max(abs(r.zero - zref[(str(r.seed), r.record)]) for r in zero_df.itertuples())
    gate["zero_night_max_err_pp"] = round(float(zerr), 4)
    gate["night_max_err_pp"] = round(float(gate_df.max_err.max()), 4)
    ok_all = zerr <= GATE_TOL and gate_df.max_err.max() <= GATE_TOL
    if formal:
        dd = pr_df[pr_df.pair == "D3-D2"].groupby(["seed", "record"])["diff"].mean().groupby("seed").mean()
        c_by = csum["primary_cover_minus_random_delta15"]["by_seed"]
        gate["d3_d2_by_seed"] = {s: dict(now=round(float(dd[s]), 4), c=round(c_by[s], 4)) for s in seeds}
        gate["d3_d2_overall"] = dict(now=round(float(dd.mean()), 4), c=round(csum["primary_cover_minus_random_delta15"]["estimate"], 4))
        ok_all &= all(abs(v["now"] - v["c"]) <= GATE_TOL for v in gate["d3_d2_by_seed"].values())
        ok_all &= abs(gate["d3_d2_overall"]["now"] - gate["d3_d2_overall"]["c"]) <= GATE_TOL
    gate["passed"] = bool(ok_all)
    (out / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print("GATE " + json.dumps(gate), flush=True)
    if not ok_all:
        fail("reproduction gate failed; new-arm results are not written")
    if a.records:
        print("PILOT (feasibility only): gate checked, scores not summarised", flush=True)
        print(json.dumps(dict(elapsed_s=round(time.time() - t0), runs_mean=lab_df.groupby("arm").runs.mean().round(2).to_dict())), flush=True)
        print("DONE", flush=True)
        return

    pr_df.to_csv(out / "pairs.csv", index=False)
    ab_df.to_csv(out / "absolute_own_mask_d1.csv", index=False)
    lab_df.to_csv(out / "label_counts.csv", index=False)
    rng = np.random.default_rng(BOOT_SEED)
    S_IDX = rng.integers(len(seeds), size=(NBOOT, len(seeds)))
    P_IDX = rng.integers(len(recs), size=(NBOOT, len(recs)))

    def two_dim(df, col):
        Mx = df.groupby(["seed", "record"])[col].mean().unstack("record").reindex(index=seeds, columns=recs).to_numpy()
        bs = np.array([np.nanmean(Mx[S_IDX[b]][:, P_IDX[b]]) for b in range(NBOOT)])
        subj = np.nanmean(Mx, 0)
        return dict(mean=round(float(np.nanmean(Mx)), 3), ci95=[round(float(x), 3) for x in np.percentile(bs, [2.5, 97.5])],
                    by_seed=[round(float(x), 3) for x in np.nanmean(Mx, 1)],
                    subjects_positive=f"{int((subj > 0).sum())}/{int(np.isfinite(subj).sum())}")

    summ = dict(stage="development, HMC-50, full-source K1 seeds 0-4, 8 fixed replay rosters, 20 random draws per arm",
                gate=gate, primary="G(k) = R60 - R_k at mask d1; k* = smallest k with G CI upper <= +1 (and all larger k too)",
                pairs={}, absolute_own_mask_d1={}, fragments={}, label_composition={}, own_mask_kept_share={})
    for (pair, mk), g in pr_df.groupby(["pair", "mask"]):
        s = two_dim(g, "diff")
        s["kept_share"] = round(float((g.kept / g.N).mean()), 3)
        summ["pairs"].setdefault(pair, {})[mk] = s
    within = {k: summ["pairs"][f"R60-R{k}"]["d1"]["ci95"][1] <= TAU for k in KS[:-1]}
    kstar = "none"
    for k in KS[:-1]:
        if all(within[j] for j in KS[:-1] if j >= k):
            kstar = k
            break
    summ["k_star"] = kstar
    bv = {}
    for pr in (BPAIRS if a.b_arms else []):
        lo, hi = summ["pairs"][pr]["d15min"]["ci95"]
        v = ("equivalent_within_tau" if lo >= -TAU and hi <= TAU else "first_leads" if lo > 0
             else "second_leads" if hi < 0 else "unresolved")
        bv[pr] = dict(verdict=v, lead_exceeds_tau=bool(lo > TAU or hi < -TAU))
    summ["block_verdicts_delta15"] = bv
    summ["within_tau_of_full_scatter"] = within
    for arm in RAND_ARMS:
        summ["absolute_own_mask_d1"][arm] = two_dim(ab_df, arm)["mean"]
        summ["own_mask_kept_share"][arm] = round(float(ab_df[f"{arm}_kept"].mean()), 3)
    summ["absolute_own_mask_d1"]["zero_shot_full_window"] = round(float(zero_df.zero.mean()), 2)
    lc = lab_df.groupby("arm")[ST + ["runs"]].mean().round(2)
    summ["label_composition"] = lc[ST].to_dict(orient="index")
    summ["fragments"] = lc["runs"].to_dict()
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summ, indent=1, ensure_ascii=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
