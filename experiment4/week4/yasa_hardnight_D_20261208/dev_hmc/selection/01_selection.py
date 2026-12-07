"""D（12-08，开发集，探索性）：YASA 线性校准下的选片方式——分层抽样与块长。方案见 prelock_selection.md。

选片：SR（随机单段）、B12x5 / B6x10 / B3x20（随机不重叠块）、STR_prop / STR_eq / STR_eq_w / STR_ney（按 YASA 预测期分层）。
全部用线性校准（v02 引擎，回放 = Sleep-EDF 源段）；STR_eq_w 用逆抽样概率加权的标注损失。
"""
import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("hn", HERE.parent / "hardnight" / "01_hardnight.py")
HN = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(HN)
V, FEATS, REPLAY, ENGINE, ROSTERS = HN.V, HN.FEATS, HN.REPLAY, HN.ENGINE, HN.ROSTERS
far_mask, kappa_batch, n1_batch, clinical, fail = HN.far_mask, HN.kappa_batch, HN.n1_batch, HN.clinical, HN.fail

BIG = HN.BIG
PROBA, CALIB = HN.PROBA, HN.CALIB
GROUPS_CSV = BIG / "yasa_start/hardnight_formal/night_groups.csv"
REF_ABS = BIG / "yasa_start/calib_formal/absolute_own_mask_d1.csv"
BUDGET, M_RAND = 60, 40
TAU, GATE_TOL = 1.0, 0.02
BOOT_SEED, NBOOT = 20261209, 10000
ARMS = ["SR", "B12x5", "B6x10", "B3x20", "STR_prop", "STR_eq", "STR_eq_w", "STR_ney"]
ARM_ID = {a: i for i, a in enumerate(ARMS)}
PAIRS = [("STR_eq_w", "SR"), ("STR_eq", "SR"), ("STR_prop", "SR"), ("STR_ney", "SR"), ("STR_eq_w", "STR_eq"),
         ("B12x5", "SR"), ("B6x10", "SR"), ("B3x20", "SR"), ("B12x5", "B6x10"), ("B6x10", "B3x20")]
GROUPS = ["all", "H", "E", "Hnt", "Ent"]


def blocks(rng, N, K, L):
    """在所有不重叠摆法中均匀抽 K 个长 L 的块。"""
    c = np.sort(rng.choice(N - K * L + K, K, replace=False))
    starts = c + np.arange(K) * (L - 1)
    return np.sort((starts[:, None] + np.arange(L)[None]).ravel())


def allocate(target_w, cap):
    """按权重分 BUDGET 个名额（最大余数法），超过容量的层取满，余量按权重再分给有余量的层。"""
    n = np.zeros(5, int)
    w = np.where(cap > 0, target_w, 0.0).astype(float)
    left = BUDGET
    while left > 0:
        open_ = (cap - n) > 0
        ww = np.where(open_, w, 0.0)
        if ww.sum() <= 0:
            ww = open_.astype(float)
        raw = left * ww / ww.sum()
        add = np.floor(raw).astype(int)
        rem = left - add.sum()
        order = np.argsort(-(raw - add), kind="stable")
        for i in order[:rem]:
            add[i] += 1
        add = np.minimum(add, cap - n)
        if add.sum() == 0:
            add[np.argmax(np.where(open_, cap - n, -1))] = 1
        n += add
        left = BUDGET - n.sum()
    return n


def stratified(rng, pred, n_alloc):
    idx = []
    for c in range(5):
        pool = np.flatnonzero(pred == c)
        if n_alloc[c]:
            idx.append(rng.choice(pool, n_alloc[c], replace=False))
    return np.sort(np.concatenate(idx))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", default="")
    ap.add_argument("--rosters", default=",".join(map(str, ROSTERS)))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)
    dev = "cuda"
    calibrate, _ = V.load_engine(str(ENGINE))

    Z = np.load(FEATS, allow_pickle=False)
    all_recs = sorted({k[:-2] for k in Z.files if k.endswith("_x")})
    rec_index = {r: i for i, r in enumerate(all_recs)}
    recs = all_recs if not a.records else [r for r in all_recs if r in a.records.split(",")]
    if a.records and len(recs) != len(a.records.split(",")):
        fail("some --records not in raw.npz")
    rosters = [int(x) for x in a.rosters.split(",")]
    formal = not a.records and rosters == list(ROSTERS)
    grp = pd.read_csv(GROUPS_CSV).set_index("record")
    group_of = {"all": set(all_recs), "H": set(grp.index[grp.H]), "E": set(grp.index[~grp.H]),
                "Hnt": set(grp.index[grp.Hnt]), "Ent": set(grp.index[~grp.Hnt])}
    if len(group_of["H"]) != 13 or len(group_of["Hnt"]) != 13:
        fail("hard-night groups must have 13 nights each")

    nights = {}
    for rec in all_recs:
        y, (w0, w1) = Z[f"{rec}_y"].astype(np.int64), Z[f"{rec}_win"]
        cent = np.arange(w0, w1)
        with np.load(PROBA / "hmc" / f"{rec}.npz") as q:
            if not q["valid"][cent].all():
                fail(f"{rec}: invalid YASA signal in window")
            raw = q["proba"][cent].astype(np.float64)
            ypred = q["pred"][cent].astype(np.int64)
        lp = np.log(np.maximum(raw, 1e-6))
        N = len(cent)
        p = np.maximum(raw, 1e-6)
        p /= p.sum(1, keepdims=True)
        nights[rec] = dict(lp=lp, y=y[cent], ypred=ypred, N=N, conf=p.max(1),
                           Y1=np.eye(5, dtype=np.float32)[y[cent]],
                           Hy=torch.cat([torch.tensor(lp, dtype=torch.float32), torch.ones(N, 1)], 1),
                           truth=clinical(y[cent][None]))

    sedf = {}
    for f in sorted((PROBA / "sleepedf").glob("*.npz")):
        with np.load(f) as q:
            sedf[f.stem] = (int(q["lo"]), np.log(np.maximum(q["proba"], 1e-6)), q["valid"].copy())
    rep_all = pd.read_csv(REPLAY)
    W0y = torch.cat([torch.eye(5), torch.zeros(5, 1)], 1)

    def run_calib(Hs, Ys, Ws, rep_h, rep_y):
        Hs, Ys, Ws = torch.stack(Hs), torch.stack(Ys), torch.stack(Ws)
        Ps = []
        for i in range(0, len(Hs), 1200):
            Ps.append(calibrate(W0y.to(dev), Hs[i:i + 1200].to(dev), Ys[i:i + 1200].to(dev), Ws[i:i + 1200].to(dev),
                                rep_h, rep_y, CALIB["lr"], CALIB["alpha"], CALIB["lam"], CALIB["eps"],
                                [CALIB["steps"]])[CALIB["steps"]].cpu())
        return torch.cat(Ps)

    rows_own, rows_pair, rows_whole = [], [], []
    check = dict(unique_60=True, blocks_disjoint=True, eqw_same_positions=True)
    for roster in rosters:
        rp = rep_all[(rep_all.roster == roster) & (rep_all.step < CALIB["steps"])].sort_values(["step", "slot"])
        lps = []
        for r, e in zip(rp.record_id, rp.epoch_index):
            lo, lp, ok = sedf[r]
            if not ok[e - lo]:
                fail(f"replay epoch {r}/{e} has invalid signal")
            lps.append(lp[e - lo])
        rep_h = torch.cat([torch.tensor(np.stack(lps), dtype=torch.float32), torch.ones(len(lps), 1)], 1)
        rep_h = rep_h.view(CALIB["steps"], -1, 6).to(dev)
        rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(CALIB["steps"], -1).to(dev)

        labs, wts = {}, {}
        for rec in recs:
            nt = nights[rec]
            N, pred = nt["N"], nt["ypred"]
            cap = np.bincount(pred, minlength=5)
            unc = np.array([np.sqrt(max(1 - nt["conf"][pred == c].mean(), 0)) if cap[c] else 0.0 for c in range(5)])
            rng0 = np.random.default_rng(np.random.SeedSequence([20261205, 11, roster, rec_index[rec]]))
            L = {"SR": [np.sort(rng0.choice(N, BUDGET, replace=False)) for _ in range(M_RAND)]}
            for arm in ARMS[1:]:
                if arm == "STR_eq_w":
                    continue
                rng = np.random.default_rng(np.random.SeedSequence([20261208, ARM_ID[arm], roster, rec_index[rec]]))
                draws = []
                for _ in range(M_RAND):
                    if arm.startswith("B"):
                        K, Lb = map(int, arm[1:].split("x"))
                        draws.append(blocks(rng, N, K, Lb))
                    elif arm == "STR_prop":
                        draws.append(stratified(rng, pred, allocate(cap.astype(float), cap)))
                    elif arm == "STR_eq":
                        draws.append(stratified(rng, pred, allocate(np.ones(5), cap)))
                    elif arm == "STR_ney":
                        draws.append(stratified(rng, pred, allocate(cap * unc, cap)))
                L[arm] = draws
            L["STR_eq_w"] = L["STR_eq"]
            W = {arm: [np.ones(BUDGET, np.float32)] * M_RAND for arm in ARMS}
            ww = []
            for li in L["STR_eq"]:
                n_h = np.bincount(pred[li], minlength=5)
                w = (cap[pred[li]] / n_h[pred[li]]).astype(np.float64)
                ww.append((w * BUDGET / w.sum()).astype(np.float32))
            W["STR_eq_w"] = ww
            for arm in ARMS:
                for li in L[arm]:
                    if len(li) != BUDGET or len(np.unique(li)) != BUDGET:
                        check["unique_60"] = False
            check["eqw_same_positions"] &= all(np.array_equal(x, z) for x, z in zip(L["STR_eq_w"], L["STR_eq"]))
            labs[rec], wts[rec] = L, W

        Hs, Ys, Ws, where = [], [], [], []
        for rec in recs:
            for arm in ARMS:
                where.append((rec, arm, len(Hs)))
                for li, w in zip(labs[rec][arm], wts[rec][arm]):
                    Hs.append(nights[rec]["Hy"][li])
                    Ys.append(torch.tensor(nights[rec]["y"][li]))
                    Ws.append(torch.tensor(w))
        Pall = run_calib(Hs, Ys, Ws, rep_h, rep_y)
        print(f"roster {roster:02d}: {len(Hs)} calibrations, {time.time() - t0:.0f}s", flush=True)

        for rec in recs:
            nt = nights[rec]
            N, y, Y1 = nt["N"], nt["y"], nt["Y1"]
            preds, masks = {}, {}
            for r_, arm, first in where:
                if r_ != rec:
                    continue
                with torch.no_grad():
                    preds[arm] = torch.einsum("nd,bkd->bnk", nt["Hy"], Pall[first:first + M_RAND]).argmax(-1).numpy()
                masks[arm] = np.stack([far_mask(li, N) for li in labs[rec][arm]])
            y0 = np.broadcast_to(nt["ypred"], (M_RAND, N))
            # 各方式对 Y0（自己的掩码）
            row = dict(roster=roster, record=rec)
            for arm in ARMS:
                M = masks[arm]
                row[f"{arm}|abs"] = float(V.f1_batch(preds[arm], Y1, M)[0].mean())
                row[f"{arm}|f1"] = float((V.f1_batch(preds[arm], Y1, M)[0] - V.f1_batch(y0, Y1, M)[0]).mean())
                row[f"{arm}|kappa"] = float(np.nanmean(kappa_batch(preds[arm], y, M) - kappa_batch(y0, y, M)))
                d = n1_batch(preds[arm], y, M) - n1_batch(y0, y, M)
                row[f"{arm}|n1"] = float(np.nanmean(d)) if np.isfinite(d).any() else np.nan
            rows_own.append(row)
            # 两两配对（掩码交集）
            prow = dict(roster=roster, record=rec)
            for a_, b_ in PAIRS:
                M = masks[a_] & masks[b_]
                key = f"{a_}-{b_}"
                prow[f"{key}|f1"] = float((V.f1_batch(preds[a_], Y1, M)[0] - V.f1_batch(preds[b_], Y1, M)[0]).mean())
                prow[f"{key}|kappa"] = float(np.nanmean(kappa_batch(preds[a_], y, M) - kappa_batch(preds[b_], y, M)))
                d = n1_batch(preds[a_], y, M) - n1_batch(preds[b_], y, M)
                prow[f"{key}|n1"] = float(np.nanmean(d)) if np.isfinite(d).any() else np.nan
            rows_pair.append(prow)
            # 整晚：标注段换成真值
            wrow = dict(roster=roster, record=rec)
            full = np.ones((M_RAND, N), bool)
            f_y0 = V.f1_batch(nt["ypred"][None], Y1, full[:1])[0][0]
            k_y0 = kappa_batch(nt["ypred"][None], y, full[:1])[0]
            t_err = {k: np.abs(clinical(nt["ypred"][None])[k] - nt["truth"][k]) for k in nt["truth"]}
            l1_y0 = float(sum(t_err[f"{s}_min"] for s in ["W", "N1", "N2", "N3", "REM"])[0])
            wrow["Y0|stageL1"], wrow["Y0|TST"] = l1_y0, float(t_err["TST"][0])
            for arm in ARMS:
                P = preds[arm].copy()
                for k, li in enumerate(labs[rec][arm]):
                    P[k, li] = y[li]
                wrow[f"{arm}|f1"] = float(V.f1_batch(P, Y1, full)[0].mean() - f_y0)
                wrow[f"{arm}|kappa"] = float(np.nanmean(kappa_batch(P, y, full)) - k_y0)
                c = clinical(P)
                e = {k: np.abs(c[k] - nt["truth"][k][0]) for k in c}
                wrow[f"{arm}|stageL1"] = float(np.mean(sum(e[f"{s}_min"] for s in ["W", "N1", "N2", "N3", "REM"])))
                wrow[f"{arm}|TST"] = float(np.mean(e["TST"]))
            rows_whole.append(wrow)

    own, pair, whole = pd.DataFrame(rows_own), pd.DataFrame(rows_pair), pd.DataFrame(rows_whole)

    gate = dict(checks=check)
    y0_full = float(np.mean([V.f1_batch(nights[r]["ypred"][None], nights[r]["Y1"], np.ones((1, nights[r]["N"]), bool))[0][0]
                             for r in all_recs]))
    gate["yasa_zero_full"] = dict(now=round(y0_full, 4), ok=bool(abs(y0_full - HN.C_YASA_FULL) <= GATE_TOL))
    ok = gate["yasa_zero_full"]["ok"] and all(check.values())
    if formal:
        ab = pd.read_csv(REF_ABS)
        ab = ab[ab.seed == -1].set_index(["roster", "record"])["Y_SR"]
        o = own.set_index(["roster", "record"])
        err = float(max(abs(o.loc[k, "SR|abs"] - ab.loc[k]) for k in o.index))
        gate["Ylin_SR_abs_night_max_err"] = round(err, 5)
        ok &= err <= GATE_TOL
    gate["passed"] = bool(ok)
    (out / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print("GATE " + json.dumps(gate), flush=True)
    if not ok:
        fail("reproduction gate failed; results are not written")
    if not formal:
        print(json.dumps(dict(rows=len(own), elapsed_s=round(time.time() - t0, 1),
                              finite=bool(np.isfinite(own.filter(like="|f1").to_numpy()).all()
                                          and np.isfinite(pair.filter(like="|f1").to_numpy()).all()))), flush=True)
        print("PILOT (feasibility only): scores not summarised", flush=True)
        print("DONE", flush=True)
        return

    own.to_csv(out / "own_mask_vs_Y0.csv", index=False)
    pair.to_csv(out / "pairs_common_mask.csv", index=False)
    whole.to_csv(out / "whole_night.csv", index=False)

    rng = np.random.default_rng(BOOT_SEED)
    gidx = {g: sorted(group_of[g]) for g in GROUPS}
    bidx = {g: rng.integers(len(gidx[g]), size=(NBOOT, len(gidx[g]))) for g in GROUPS}

    def boot(df, col):
        s = df.groupby("record")[col].mean()
        res, bs = {}, {}
        for g in GROUPS:
            v = s.reindex(gidx[g]).to_numpy()
            b = np.array([np.nanmean(v[bidx[g][i]]) for i in range(NBOOT)])
            bs[g] = b
            res[g] = dict(mean=round(float(np.nanmean(v)), 3), ci95=[round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])],
                          positive=f"{int((v > 0).sum())}/{int(np.isfinite(v).sum())}")
        for hg, eg in (("H", "E"), ("Hnt", "Ent")):
            res[f"{hg}-{eg}"] = dict(mean=round(res[hg]["mean"] - res[eg]["mean"], 3),
                                     ci95=[round(float(x), 3) for x in np.percentile(bs[hg] - bs[eg], [2.5, 97.5])])
        return res

    def verdict(ci):
        lo, hi = ci
        if lo >= TAU:
            return "go"
        if lo >= -TAU and hi <= TAU:
            return "equivalent"
        if lo > 0:
            return "helps_below_tau"
        if hi < 0:
            return "worse"
        return "unresolved"

    S = dict(stage="development, HMC-50; YASA linear calibration; 8 fixed rosters; exploratory", gate=gate)
    S["vs_Y0_own_mask"] = {arm: {m: boot(own, f"{arm}|{m}") for m in ("f1", "kappa", "n1")} for arm in ARMS}
    S["absolute_own_mask"] = {arm: round(float(own.groupby("record")[f"{arm}|abs"].mean().mean()), 2) for arm in ARMS}
    S["pairs_common_mask"] = {f"{a_}-{b_}": {m: boot(pair, f"{a_}-{b_}|{m}") for m in ("f1", "kappa", "n1")} for a_, b_ in PAIRS}
    S["whole_night_vs_Y0"] = {arm: {m: boot(whole, f"{arm}|{m}") for m in ("f1", "kappa")} for arm in ARMS}
    for arm in ARMS:
        whole[f"{arm}-SR|f1"] = whole[f"{arm}|f1"] - whole["SR|f1"]
        for k in ("stageL1", "TST"):
            whole[f"{arm}|d{k}"] = whole[f"{arm}|{k}"] - whole[f"Y0|{k}"]
            whole[f"{arm}-SR|d{k}"] = whole[f"{arm}|{k}"] - whole[f"SR|{k}"]
    S["whole_night_vs_SR"] = {arm: dict(f1=boot(whole, f"{arm}-SR|f1"), stageL1=boot(whole, f"{arm}-SR|dstageL1"),
                                        TST=boot(whole, f"{arm}-SR|dTST")) for arm in ARMS if arm != "SR"}
    S["clinical_abs_err_minutes"] = {arm: dict(stageL1=round(float(whole.groupby("record")[f"{arm}|stageL1"].mean().mean()), 1),
                                               TST=round(float(whole.groupby("record")[f"{arm}|TST"].mean().mean()), 1))
                                     for arm in ["Y0"] + ARMS}
    s1 = S["pairs_common_mask"]["STR_eq_w-SR"]["f1"]
    s2 = S["pairs_common_mask"]["B12x5-SR"]["f1"]
    S["S1"] = dict(comparison="remainder STR_eq_w - SR", **{g: s1[g] for g in ("all", "H", "E", "H-E")},
                   verdict_H=verdict(s1["H"]["ci95"]), verdict_all=verdict(s1["all"]["ci95"]))
    S["S2"] = dict(comparison="remainder B12x5 - SR", **{g: s2[g] for g in ("all", "H", "E", "H-E")},
                   verdict_all=verdict(s2["all"]["ci95"]), verdict_H=verdict(s2["H"]["ci95"]))
    (out / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    print(json.dumps({k: S[k] for k in ("gate", "S1", "S2", "absolute_own_mask")}, indent=1), flush=True)
    print(f"elapsed {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
