"""YASA 逐晚校准：外部数据集确认（D 编写，2026-12-08）。方案见 prelock_external_dod.md。

与 HMC 开发集三轮（labelfree / hardnight / selection）完全相同的方法与随机数，换成任意外部队列。

输入
  --cohort-dir     每晚一个 <record>.npz：proba [N,5]（列顺序 W,N1,N2,N3,REM，YASA predict 的 Hypnogram.proba）、
                   pred [N]（YASA predict 的整数标签 0..4）、y [N]（共识真值 0..4，不可评分为 -1），可选 valid [N] bool。
                   只用 y >= 0 且 valid 的段，按原顺序重新编号（评分窗口 = 这些段）。
  --replay-dir     Sleep-EDF 回放夜的 YASA 概率：<record>.npz，含 proba、valid、lo（与 D 的 Release 文件相同）。
  --replay-index   B 的 replay_index.csv.gz（sha256 1932233d…）。
  --subgroups      可选 CSV：record,subgroup（例如 DOD-O / DOD-H），另报分组结果。
  --expect-zero    可选：YASA 零样本逐人 Macro-F1 的全体均值（复现门槛，±0.02）。

方法（每晚 60 段，8 套名单 01,05,09,13,17,21,26,30，线性校准 = v02 引擎）
  免费：Y0、L_SRC、BEM、BBSE、OR（oracle，解释用）
  标注位置：SR（随机散点 40 组）、U（把握度最低 60 段）、STR_eq（按预测期等额分层 40 组）、
            B12x5 / B6x10 / B3x20（随机不重叠块 40 组）；SR 另做只调偏置
  整晚：Def_U（纯替换）、AC_SR_lin、AC_U_lin、AC_SR_bias（标注段换成真值）
  困难夜晚 H：YASA 平均把握度最低的 ceil(25% × 夜数) 晚，其余为 E。
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from yasa_ext_common import (CALIB, BUDGET, STAGES, fail, calibrate, bias_only, f1_batch, far_mask, kappa_batch,
                             n1_batch, clinical, clin_err, em_prior, src_bias, fit_bcts, softmax, blocks, allocate,
                             stratified)

ROSTERS = (1, 5, 9, 13, 17, 21, 26, 30)
M_RAND = 40
REPLAY_SHA = "1932233dd16fcf3068f88885587c3f911d240828410f9eab539f9fa9d1e081ba"
SEL_ID = {"B12x5": 1, "B6x10": 2, "B3x20": 3, "STR_eq": 5}      # 与 HMC selection 轮的方式编号相同
LIN_LAYOUTS = ["SR", "U", "STR_eq", "B12x5", "B6x10", "B3x20"]
TAU, GATE_TOL = 1.0, 0.02
BOOT_SEED, NBOOT = 20261210, 10000


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cohort-dir", required=True)
    ap.add_argument("--replay-dir", required=True)
    ap.add_argument("--replay-index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--subgroups", default="")
    ap.add_argument("--expect-zero", type=float, default=None)
    ap.add_argument("--records", default="", help="pilot: comma list; gate + timing only")
    ap.add_argument("--rosters", default=",".join(map(str, ROSTERS)))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)
    dev = a.device
    if sha(a.replay_index) != REPLAY_SHA:
        fail("replay_index sha256 mismatch")

    files = sorted(Path(a.cohort_dir).glob("*.npz"))
    all_recs = [f.stem for f in files]
    if len(all_recs) < 8:
        fail(f"too few nights in --cohort-dir: {len(all_recs)}")
    rec_index = {r: i for i, r in enumerate(all_recs)}
    recs = all_recs if not a.records else [r for r in all_recs if r in a.records.split(",")]
    if a.records and len(recs) != len(a.records.split(",")):
        fail("some --records not found")
    rosters = [int(x) for x in a.rosters.split(",")]
    formal = not a.records and rosters == list(ROSTERS)

    nights = {}
    for f in files:
        with np.load(f) as q:
            proba, pred, y = q["proba"].astype(np.float64), q["pred"].astype(np.int64), q["y"].astype(np.int64)
            valid = q["valid"].astype(bool) if "valid" in q.files else np.ones(len(y), bool)
        if not (len(proba) == len(pred) == len(y) == len(valid)) or proba.shape[1] != 5:
            fail(f"{f.stem}: inconsistent array shapes")
        keep = (y >= 0) & valid & (pred >= 0)
        proba, pred, y = proba[keep], pred[keep], y[keep]
        if len(y) < 4 * BUDGET:
            fail(f"{f.stem}: only {len(y)} scorable epochs")
        lp = np.log(np.maximum(proba, 1e-6))
        if not np.array_equal(lp.argmax(1), pred):
            fail(f"{f.stem}: proba argmax differs from YASA prediction (check column order W,N1,N2,N3,REM)")
        p = np.maximum(proba, 1e-6)
        p /= p.sum(1, keepdims=True)
        N = len(y)
        conf = p.max(1)
        nights[f.stem] = dict(p=p, lp=lp, y=y, ypred=pred, N=N, conf=conf, mconf=float(conf.mean()),
                              Y1=np.eye(5, dtype=np.float32)[y],
                              Hy=torch.cat([torch.tensor(lp, dtype=torch.float32), torch.ones(N, 1)], 1),
                              U=np.sort(np.argsort(conf, kind="stable")[:BUDGET]), truth=clinical(y[None]))
    pi_mean = {r: nights[r]["p"].mean(0) for r in all_recs}
    n_hard = math.ceil(0.25 * len(all_recs))
    order = sorted(all_recs, key=lambda r: (nights[r]["mconf"], r))
    H = set(order[:n_hard])
    group_of = {"all": set(all_recs), "H": H, "E": set(all_recs) - H}
    if a.subgroups:
        sg = pd.read_csv(a.subgroups)
        for g, d in sg.groupby("subgroup"):
            members = set(d.record) & set(all_recs)
            group_of[str(g)] = members
            group_of[f"{g}_H"] = members & H
    pd.DataFrame([dict(record=r, mean_conf=nights[r]["mconf"], H=r in H, scorable_epochs=nights[r]["N"]) for r in all_recs]
                 ).to_csv(out / "night_groups.csv", index=False)

    sedf = {}
    for f in sorted(Path(a.replay_dir).glob("*.npz")):
        with np.load(f) as q:
            sedf[f.stem] = (int(q["lo"]), np.log(np.maximum(q["proba"], 1e-6)), q["valid"].copy())
    rep_all = pd.read_csv(a.replay_index)
    W0y = torch.cat([torch.eye(5), torch.zeros(5, 1)], 1)

    def run(engine, Hs, Ys, rep_h, rep_y):
        Hs, Ys = torch.stack(Hs), torch.stack(Ys)
        Ps = []
        for i in range(0, len(Hs), 1200):
            h, y = Hs[i:i + 1200].to(dev), Ys[i:i + 1200].to(dev)
            Ps.append(engine(W0y.to(dev), h, y, torch.ones_like(y, dtype=torch.bool), rep_h, rep_y, CALIB["lr"],
                             CALIB["alpha"], CALIB["lam"], CALIB["eps"], [CALIB["steps"]])[CALIB["steps"]].cpu())
        return torch.cat(Ps)

    rem_rows, pair_rows, whole_rows, clin_rows = [], [], [], []
    for roster in rosters:
        rp = rep_all[(rep_all.roster == roster) & (rep_all.step < CALIB["steps"])].sort_values(["step", "slot"])
        lps = []
        for r, e in zip(rp.record_id, rp.epoch_index):
            if r not in sedf:
                fail(f"replay night {r} missing in --replay-dir")
            lo, lp, ok = sedf[r]
            if not ok[e - lo]:
                fail(f"replay epoch {r}/{e} has invalid signal")
            lps.append(lp[e - lo])
        rep_np, rep_y_np = np.stack(lps), rp.stage.to_numpy()
        rep_h = torch.cat([torch.tensor(rep_np, dtype=torch.float32), torch.ones(len(rep_np), 1)], 1)
        rep_h = rep_h.view(CALIB["steps"], -1, 6).to(dev)
        rep_y = torch.tensor(rep_y_np, dtype=torch.long).view(CALIB["steps"], -1).to(dev)
        b_src = src_bias(torch.tensor(rep_np, dtype=torch.float32).view(CALIB["steps"], -1, 5),
                         torch.tensor(rep_y_np, dtype=torch.long).view(CALIB["steps"], -1))
        T, b_bc = fit_bcts(rep_np, rep_y_np)
        pi_s = np.bincount(rep_y_np, minlength=5) / len(rep_y_np)
        q_rep = softmax(rep_np / T + b_bc)
        C = np.zeros((5, 5))
        np.add.at(C, (q_rep.argmax(1), rep_y_np), 1)
        C /= C.sum()

        labs = {}
        for rec in recs:
            nt = nights[rec]
            N, pred = nt["N"], nt["ypred"]
            rng0 = np.random.default_rng(np.random.SeedSequence([20261205, 11, roster, rec_index[rec]]))
            L = {"SR": [np.sort(rng0.choice(N, BUDGET, replace=False)) for _ in range(M_RAND)], "U": [nt["U"]]}
            cap = np.bincount(pred, minlength=5)
            for arm, aid in SEL_ID.items():
                rng = np.random.default_rng(np.random.SeedSequence([20261208, aid, roster, rec_index[rec]]))
                if arm == "STR_eq":
                    L[arm] = [stratified(rng, pred, allocate(np.ones(5), cap)) for _ in range(M_RAND)]
                else:
                    K, Lb = map(int, arm[1:].split("x"))
                    L[arm] = [blocks(rng, N, K, Lb) for _ in range(M_RAND)]
            for arm, ll in L.items():
                if any(len(li) != BUDGET or len(np.unique(li)) != BUDGET for li in ll):
                    fail(f"{rec}/{arm}: label positions are not 60 unique epochs")
            labs[rec] = L

        cal = {}
        jobs = [("lin", lay) for lay in LIN_LAYOUTS] + [("bias", "SR")]
        for ename in ("lin", "bias"):
            Hs, Ys, where = [], [], []
            for rec in recs:
                for en, lay in jobs:
                    if en != ename:
                        continue
                    where.append((rec, lay, len(Hs), len(labs[rec][lay])))
                    for li in labs[rec][lay]:
                        Hs.append(nights[rec]["Hy"][li])
                        Ys.append(torch.tensor(nights[rec]["y"][li]))
            Pall = run(calibrate if ename == "lin" else bias_only, Hs, Ys, rep_h, rep_y)
            for rec, lay, first, n in where:
                with torch.no_grad():
                    cal[(ename, lay, rec)] = torch.einsum("nd,bkd->bnk", nights[rec]["Hy"], Pall[first:first + n]).argmax(-1).numpy()
        print(f"roster {roster:02d}: calibrations done, {time.time() - t0:.0f}s", flush=True)

        for rec in recs:
            nt = nights[rec]
            N, y, Y1 = nt["N"], nt["y"], nt["Y1"]
            q_b = softmax(nt["lp"] / T + b_bc)
            mu = np.bincount(q_b.argmax(1), minlength=5) / N
            w = np.maximum(np.linalg.lstsq(C, mu, rcond=None)[0], 0)
            pi_t = w * pi_s
            pi_t = pi_t / pi_t.sum() if pi_t.sum() > 0 else pi_s
            pi_c = np.mean([pi_mean[r] for r in all_recs if r != rec], 0)
            pi_true = np.bincount(y, minlength=5) / N
            free = {"Y0": nt["ypred"], "L_SRC": softmax(nt["lp"] + b_src).argmax(1), "BEM": em_prior(q_b, pi_s).argmax(1),
                    "BBSE": (q_b * (pi_t / pi_s)).argmax(1), "OR": (nt["p"] * (pi_true / pi_c)).argmax(1)}
            preds = {f"lin_{lay}": cal[("lin", lay, rec)] for lay in LIN_LAYOUTS}
            preds["bias_SR"] = cal[("bias", "SR", rec)]
            masks = {lay: np.stack([far_mask(li, N) for li in labs[rec][lay]]) for lay in LIN_LAYOUTS}

            # 剩余片段：SR 掩码上比较免费方法与 SR 标签校准；U 掩码上比较 U 标签校准
            for lay, arms in (("SR", {**free, "Ylin_SR": preds["lin_SR"], "Ybias_SR": preds["bias_SR"]}),
                              ("U", {**free, "Ylin_U": preds["lin_U"]})):
                M = masks[lay]
                K = len(M)
                row = dict(roster=roster, record=rec, layout=lay)
                for arm, pa in arms.items():
                    P = np.broadcast_to(pa, (K, N))
                    row[f"{arm}|f1"] = float(f1_batch(P, Y1, M)[0].mean())
                    row[f"{arm}|kappa"] = float(np.nanmean(kappa_batch(P, y, M)))
                    n1 = n1_batch(P, y, M)
                    row[f"{arm}|n1"] = float(np.nanmean(n1)) if np.isfinite(n1).any() else np.nan
                rem_rows.append(row)
            # 选片方式两两对比（掩码交集）
            prow = dict(roster=roster, record=rec)
            for lay in ("STR_eq", "B12x5", "B6x10", "B3x20"):
                M = masks[lay] & masks["SR"]
                prow[f"{lay}-SR|f1"] = float((f1_batch(preds[f"lin_{lay}"], Y1, M)[0] - f1_batch(preds["lin_SR"], Y1, M)[0]).mean())
                prow[f"{lay}-SR|kappa"] = float(np.nanmean(kappa_batch(preds[f"lin_{lay}"], y, M) - kappa_batch(preds["lin_SR"], y, M)))
            pair_rows.append(prow)
            # 整晚
            full1 = np.ones((1, N), bool)

            def replaced(P, lab_list):
                P = np.array(np.broadcast_to(P, (len(lab_list), N)))
                for k, li in enumerate(lab_list):
                    P[k, li] = y[li]
                return P
            whole = {"Y0": nt["ypred"], "L_SRC": free["L_SRC"], "OR": free["OR"],
                     "Def_U": replaced(nt["ypred"], labs[rec]["U"]),
                     "AC_SR_lin": replaced(preds["lin_SR"], labs[rec]["SR"]),
                     "AC_SR_bias": replaced(preds["bias_SR"], labs[rec]["SR"]),
                     "AC_U_lin": replaced(preds["lin_U"], labs[rec]["U"])}
            wrow, crow = dict(roster=roster, record=rec), dict(roster=roster, record=rec)
            for arm, pa in whole.items():
                P = np.atleast_2d(pa)
                Mf = np.broadcast_to(full1, P.shape)
                wrow[f"{arm}|f1"] = float(f1_batch(P, Y1, Mf)[0].mean())
                wrow[f"{arm}|kappa"] = float(np.nanmean(kappa_batch(P, y, Mf)))
                for k, v in clin_err(P, nt["truth"]).items():
                    crow[f"{arm}|{k}"] = v
            whole_rows.append(wrow)
            clin_rows.append(crow)

    rem, pair, whole, clin = map(pd.DataFrame, (rem_rows, pair_rows, whole_rows, clin_rows))
    gate = {}
    y0 = float(np.mean([f1_batch(nights[r]["ypred"][None], nights[r]["Y1"], np.ones((1, nights[r]["N"]), bool))[0][0]
                        for r in all_recs]))
    gate["yasa_zero_mean"] = round(y0, 4)
    ok = True
    if a.expect_zero is not None:
        gate["yasa_zero_expected"] = a.expect_zero
        ok = abs(y0 - a.expect_zero) <= GATE_TOL
    gate["n_nights"], gate["n_hard"] = len(all_recs), n_hard
    gate["passed"] = bool(ok)
    (out / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print("GATE " + json.dumps(gate), flush=True)
    if not ok:
        fail("reproduction gate failed; results are not written")
    if not formal:
        print(json.dumps(dict(rows=len(rem), elapsed_s=round(time.time() - t0, 1))), flush=True)
        print("PILOT (feasibility only): scores not summarised", flush=True)
        print("DONE", flush=True)
        return
    for name, df in (("remainder", rem), ("selection_pairs", pair), ("whole_night", whole), ("clinical_abs_err", clin)):
        df.to_csv(out / f"{name}_per_roster_night.csv", index=False)

    rng = np.random.default_rng(BOOT_SEED)
    groups = list(group_of)
    gidx = {g: sorted(group_of[g]) for g in groups}
    bidx = {g: rng.integers(len(gidx[g]), size=(NBOOT, len(gidx[g]))) if gidx[g] else None for g in groups}

    def boot(series):
        res, bs = {}, {}
        for g in groups:
            if not gidx[g]:
                continue
            v = series.reindex(gidx[g]).to_numpy()
            b = np.array([np.nanmean(v[bidx[g][i]]) for i in range(NBOOT)])
            bs[g] = b
            res[g] = dict(n=len(v), mean=round(float(np.nanmean(v)), 3),
                          ci95=[round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])],
                          positive=f"{int((v > 0).sum())}/{int(np.isfinite(v).sum())}")
        res["H-E"] = dict(mean=round(res["H"]["mean"] - res["E"]["mean"], 3),
                          ci95=[round(float(x), 3) for x in np.percentile(bs["H"] - bs["E"], [2.5, 97.5])])
        return res

    def d(df, a_, b_, m):
        return boot(pd.Series((df[f"{a_}|{m}"] - df[f"{b_}|{m}"]).to_numpy(), index=df.record).groupby(level=0).mean())

    def verdict(ci):
        lo, hi = ci
        if lo >= TAU:
            return "confirmed"
        if lo >= -TAU and hi <= TAU:
            return "equivalent"
        if lo > 0:
            return "helps_below_tau"
        if hi < 0:
            return "worse"
        return "unresolved"

    rs, ru = rem[rem.layout == "SR"], rem[rem.layout == "U"]
    S = dict(stage="external confirmation; YASA 0.8.1; 8 fixed rosters", gate=gate,
             groups={g: len(v) for g, v in group_of.items()}, hard_nights=sorted(H))
    S["remainder_SR"] = {f"{x}-Y0": {m: d(rs, x, "Y0", m) for m in ("f1", "kappa", "n1")}
                         for x in ("L_SRC", "BEM", "BBSE", "OR", "Ylin_SR", "Ybias_SR")}
    for x in ("Ylin_SR", "Ybias_SR"):
        for b_ in ("L_SRC", "OR"):
            S["remainder_SR"][f"{x}-{b_}"] = {m: d(rs, x, b_, m) for m in ("f1", "kappa", "n1")}
    S["remainder_U"] = {"Ylin_U-Y0": {m: d(ru, "Ylin_U", "Y0", m) for m in ("f1", "kappa")},
                        "Ylin_U-L_SRC": {m: d(ru, "Ylin_U", "L_SRC", m) for m in ("f1", "kappa")}}
    S["selection_vs_SR"] = {f"{lay}-SR": {m: boot(pair.groupby("record")[f"{lay}-SR|{m}"].mean()) for m in ("f1", "kappa")}
                            for lay in ("STR_eq", "B12x5", "B6x10", "B3x20")}
    S["whole"] = {f"{x}-Y0": {m: d(whole, x, "Y0", m) for m in ("f1", "kappa")}
                  for x in ("L_SRC", "OR", "Def_U", "AC_SR_lin", "AC_SR_bias", "AC_U_lin")}
    for a_, b_ in (("AC_SR_lin", "Def_U"), ("AC_U_lin", "Def_U"), ("AC_U_lin", "AC_SR_lin")):
        S["whole"][f"{a_}-{b_}"] = {m: d(whole, a_, b_, m) for m in ("f1", "kappa")}
    ck = ["stageL1", "TST", "WASO", "REMlat"]
    S["clinical_abs_err_minutes"] = {
        "absolute": {x: {k: round(float(clin.groupby("record")[f"{x}|{k}"].mean().mean()), 2) for k in ck}
                     for x in ("Y0", "L_SRC", "OR", "Def_U", "AC_SR_lin", "AC_SR_bias", "AC_U_lin")},
        "AC_SR_lin-Y0": {k: d(clin, "AC_SR_lin", "Y0", k) for k in ck},
        "AC_SR_lin-Def_U": {k: d(clin, "AC_SR_lin", "Def_U", k) for k in ck}}
    conf = pd.Series({r: nights[r]["mconf"] for r in all_recs})
    y0f = whole.groupby("record")["Y0|f1"].mean()
    gain = (rs.set_index("record")["Ylin_SR|f1"] - rs.set_index("record")["L_SRC|f1"]).groupby(level=0).mean()
    S["spearman"] = dict(conf_vs_Y0_f1=round(float(spearmanr(conf[all_recs], y0f[all_recs])[0]), 3),
                         conf_vs_Ylin_SR_minus_L_SRC=round(float(spearmanr(conf[all_recs], gain[all_recs])[0]), 3))
    c1 = S["remainder_SR"]["Ylin_SR-L_SRC"]["f1"]
    c2 = S["whole"]["AC_SR_lin-Def_U"]["f1"]
    S["C1"] = dict(comparison="remainder Ylin_SR - L_SRC on H", **c1["H"], verdict=verdict(c1["H"]["ci95"]),
                   all=c1["all"], E=c1["E"], H_minus_E=c1["H-E"])
    S["C2"] = dict(comparison="whole-night AC_SR_lin - Def_U on H", **c2["H"], verdict=verdict(c2["H"]["ci95"]),
                   all=c2["all"], E=c2["E"], H_minus_E=c2["H-E"])
    (out / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    print(json.dumps({k: S[k] for k in ("gate", "groups", "C1", "C2", "spearman")}, indent=1), flush=True)
    print(f"elapsed {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
