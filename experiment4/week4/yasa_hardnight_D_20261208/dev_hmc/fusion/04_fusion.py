"""D（12-05，本地探索）：YASA + K1 融合校准。方案见 prelock_fusion.md。

输入 h（每段）：
  Y  = [log max(p_YASA, 1e-6) (5), 1]                      P0 = [I | 0]
  F  = [log p_YASA (5), log_softmax(K1 logits) (5), 1]     P0 = [I | 0 | 0]   主方案（晚融合）
  FH = [log p_YASA (5), K1 BiGRU 隐层 (128), 1]             P0 = [I | 0 | 0]   次要方案
回放：同一名单前 200 步的 Sleep-EDF 源段；YASA 部分取 01 号脚本的概率，K1 部分取同一 seed 的 K1 输出。
校准：v02 引擎与超参，不调。标注位置（D3 / D2 / S_R）与 02 号脚本逐字节相同。
主比较：F_D3 − Y_D3（d1）。区间：人 × K1 seed 双维 bootstrap 10,000 次，PCG64(20261208)。
门槛：YASA 零样本整窗 = C（68.2801）；K1 零样本逐晚 = C；正式运行另核 Y_D3 − Y0 = +2.137、Y_SR − Y_D2 = +2.845（d1）。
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
spec = importlib.util.spec_from_file_location("yasa_calib", HERE.parent / "02_yasa_calib.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
V, W6, FEATS, REPLAY, ENGINE, SELECTIONS, OUT_BIG = M.V, M.W6, M.FEATS, M.REPLAY, M.ENGINE, M.SELECTIONS, M.OUT_BIG
ROSTERS, SEEDS, FROZEN, CALIB = M.ROSTERS, M.SEEDS, M.FROZEN, M.CALIB
fail, sha, far_mask, kappa_batch = M.fail, M.sha, M.far_mask, M.kappa_batch
BUDGET, SUB, M_RAND, TAU, GATE_TOL, ST, DS = M.BUDGET, M.SUB, M.M_RAND, M.TAU, M.GATE_TOL, M.ST, M.DS
BOOT_SEED, NBOOT = 20261208, 10000
MAIN_SUMMARY = OUT_BIG.parent / "yasa_start" / "calib_formal" / "summary.json"
PAIRS = [("F_D3-Y_D3", ("d1", "d0")), ("F_SR-Y_SR", ("d1",)), ("FH_D3-Y_D3", ("d1",)), ("FH_SR-Y_SR", ("d1",)),
         ("F_D3-Y0", ("d1",)), ("F_D3-F_D2", ("d15min",)), ("Y_D3-Y0", ("d1",)), ("Y_SR-Y_D2", ("d1",))]
PRIMARY = "F_D3-Y_D3"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proba", required=True)
    ap.add_argument("--heads", default=str(OUT_BIG / "full_source_heads"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", default="")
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
    cref = pd.read_csv(M.BSN / "inputs/c_full_source_per_night.csv")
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
            if len(q["pred"]) != len(y) or not q["valid"][cent].all():
                fail(f"{rec}: YASA output does not match the label timeline")
            lp = torch.tensor(np.log(np.maximum(q["proba"][cent], 1e-6)), dtype=torch.float32)
            ypred = q["pred"][cent].astype(np.int64)
        nights[rec] = dict(x=xfull[V.k1(len(y))[cent]], y=y[cent], w0=int(w0), N=len(cent),
                           Y1=np.eye(5, dtype=np.float32)[y[cent]], lp=lp, ypred=ypred)

    def sub_idx(starts, w0):
        return np.sort(np.concatenate([np.arange(int(s) - w0, int(s) - w0 + SUB) for s in str(starts).split(";")]))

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

    sedf = {}

    def yasa_src(r, e):
        if r not in sedf:
            with np.load(proba / "sleepedf" / f"{r}.npz") as q:
                sedf[r] = (int(q["lo"]), np.log(np.maximum(q["proba"], 1e-6)), q["valid"].copy())
        lo, lp, ok = sedf[r]
        if not ok[e - lo]:
            fail(f"replay epoch {r}/{e} has invalid signal")
        return lp[e - lo]

    rep_yasa = {}
    for roster in rosters:
        rp = rep_all[(rep_all.roster == roster) & (rep_all.step < CALIB["steps"])].sort_values(["step", "slot"])
        rep_yasa[roster] = (rp, torch.tensor(np.stack([yasa_src(r, e) for r, e in zip(rp.record_id, rp.epoch_index)]),
                                             dtype=torch.float32))

    def p0(d):
        return torch.cat([torch.eye(5), torch.zeros(5, d - 5)], 1)

    def run_calib(W0, Hdict, roster, rep_h, rep_y):
        Hs, Ys, where = [], [], []
        for rec, nt in nights.items():
            where.append((rec, len(Hs)))
            for k in ("D3", "D2", "SR"):
                for li in labs[(roster, rec)][k]:
                    Hs.append(Hdict[rec][li])
                    Ys.append(torch.tensor(nt["y"][li]))
        Hs, Ys = torch.stack(Hs), torch.stack(Ys)
        Ps = []
        for i in range(0, len(Hs), 1200):
            h, y = Hs[i:i + 1200].to(dev), Ys[i:i + 1200].to(dev)
            Ps.append(calibrate(W0.to(dev), h, y, torch.ones_like(y, dtype=torch.bool), rep_h.to(dev), rep_y.to(dev),
                                CALIB["lr"], CALIB["alpha"], CALIB["lam"], CALIB["eps"], [CALIB["steps"]])[CALIB["steps"]].cpu())
        Pall = torch.cat(Ps)
        res = {}
        for rec, first in where:
            k, d = first, {}
            for arm in ("D3", "D2", "SR"):
                n = len(labs[(roster, rec)][arm])
                with torch.no_grad():
                    d[arm] = torch.einsum("nd,bkd->bnk", Hdict[rec], Pall[k:k + n]).argmax(-1).numpy()
                k += n
            res[rec] = d
        return res, len(Hs)

    t0 = time.time()
    pred = {}
    one = lambda n: torch.ones(n, 1)  # noqa: E731
    # YASA 单独（与 02 相同，用于配对和门槛）
    Hy = {rec: torch.cat([nt["lp"], one(nt["N"])], 1) for rec, nt in nights.items()}
    for roster in rosters:
        rp, ry = rep_yasa[roster]
        rep_h = torch.cat([ry, one(len(ry))], 1).view(CALIB["steps"], -1, 6)
        rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(CALIB["steps"], -1)
        res, n = run_calib(p0(6), Hy, roster, rep_h, rep_y)
        for rec, d in res.items():
            pred[(-1, roster, rec)] = {"Y0": nights[rec]["ypred"][None], **{"Y_" + k: v for k, v in d.items()}}
        print(f"YASA roster {roster:02d}: {n} calibrations, {time.time() - t0:.0f}s", flush=True)

    zero_rows = []
    for seed in seeds:
        base = torch.load(Path(a.heads) / f"seed_{seed}.pt", weights_only=False)
        model = V.ContextHead(384)
        model.load_state_dict(base["state_dict"])
        mean, std = np.asarray(base["mean"], np.float32), np.asarray(base["std"], np.float32)
        Wk = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], 1)
        aug = lambda h: torch.cat([h, one(len(h))], 1)    # noqa: E731
        Hf, Hfh = {}, {}
        for rec, nt in nights.items():
            hk = V.hidden(model, mean, std, nt["x"])
            with torch.no_grad():
                lk = torch.log_softmax(aug(hk) @ Wk.T, 1)
            p0k = lk.argmax(1).numpy()
            zero_rows.append(dict(seed=seed, record=rec,
                                  K0=float(V.f1_batch(p0k[None], nt["Y1"], np.ones((1, nt["N"]), bool))[0][0]),
                                  Y0=float(V.f1_batch(nt["ypred"][None], nt["Y1"], np.ones((1, nt["N"]), bool))[0][0])))
            Hf[rec] = torch.cat([nt["lp"], lk, one(nt["N"])], 1)
            Hfh[rec] = torch.cat([nt["lp"], hk, one(nt["N"])], 1)
        for roster in rosters:
            rp, ry = rep_yasa[roster]
            R = [[pos.get((r, ee), pos[(r, e)]) for ee in (e - 1, e, e + 1)] for r, e in zip(rp.record_id, rp.epoch_index)]
            rk = V.hidden(model, mean, std, np.asarray(w6[np.array(R)], np.float32))
            with torch.no_grad():
                rlk = torch.log_softmax(aug(rk) @ Wk.T, 1)
            rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(CALIB["steps"], -1)
            rep_f = torch.cat([ry, rlk, one(len(ry))], 1).view(CALIB["steps"], -1, 11)
            rep_fh = torch.cat([ry, rk, one(len(ry))], 1).view(CALIB["steps"], -1, 134)
            res_f, n1 = run_calib(p0(11), Hf, roster, rep_f, rep_y)
            res_fh, n2 = run_calib(p0(134), Hfh, roster, rep_fh, rep_y)
            for rec in nights:
                pred[(seed, roster, rec)] = {**{"F_" + k: v for k, v in res_f[rec].items()},
                                             **{"FH_" + k: v for k, v in res_fh[rec].items()}}
            print(f"seed {seed} roster {roster:02d}: {n1 + n2} calibrations, {time.time() - t0:.0f}s", flush=True)

    def arm_labels(roster, rec, arm):
        return [np.array([], int)] if arm == "Y0" else labs[(roster, rec)][arm.split("_", 1)[1]]

    pair_rows, cls_rows = [], []
    for pair, masks in PAIRS:
        xa, xb = pair.split("-", 1)
        yasa_only = xa.startswith("Y") and xb.startswith("Y")
        for seed in ([-1] if yasa_only else seeds):
            for roster in rosters:
                for rec, nt in nights.items():
                    N = nt["N"]
                    pa_all = pred[(-1 if xa.startswith("Y") else seed, roster, rec)][xa]
                    pb_all = pred[(-1 if xb.startswith("Y") else seed, roster, rec)][xb]
                    la, lb = arm_labels(roster, rec, xa), arm_labels(roster, rec, xb)
                    # 同一标注位置的两臂（如 F_SR 与 Y_SR）按样本一一配对；否则广播
                    for dname in masks:
                        d = DS[dname]
                        ma = np.stack([far_mask(li, N, d) for li in la])
                        mb = np.stack([far_mask(li, N, d) for li in lb])
                        K = max(len(ma), len(mb))
                        Mm = np.broadcast_to(ma, (K, N)) & np.broadcast_to(mb, (K, N))
                        pa, pb = np.broadcast_to(pa_all, (K, N)), np.broadcast_to(pb_all, (K, N))
                        ok = Mm.sum(1) > 0
                        fa, fb = V.f1_batch(pa, nt["Y1"], Mm)[0], V.f1_batch(pb, nt["Y1"], Mm)[0]
                        ka, kb = kappa_batch(pa, nt["y"], Mm), kappa_batch(pb, nt["y"], Mm)
                        pair_rows.append(dict(seed=seed, roster=roster, record=rec, pair=pair, mask=dname,
                                              diff=float((fa - fb)[ok].mean()), kappa_diff=float(np.nanmean((ka - kb)[ok])),
                                              kept=float(Mm.sum(1).mean()), N=N))
                        if pair in (PRIMARY, "F_SR-Y_SR") and dname == "d1":
                            crow = dict(seed=seed, roster=roster, record=rec, pair=pair)
                            cma = np.einsum("kn,nc,knd->kcd", Mm.astype(float), nt["Y1"], np.eye(5)[pa])
                            cmb = np.einsum("kn,nc,knd->kcd", Mm.astype(float), nt["Y1"], np.eye(5)[pb])
                            for c, s in enumerate(ST):
                                sup = cma[:, c].sum(1) > 0
                                fa_c = 200 * cma[:, c, c] / np.maximum(cma[:, c].sum(1) + cma[:, :, c].sum(1), 1)
                                fb_c = 200 * cmb[:, c, c] / np.maximum(cmb[:, c].sum(1) + cmb[:, :, c].sum(1), 1)
                                crow[s] = float((fa_c - fb_c)[ok & sup].mean()) if (ok & sup).any() else np.nan
                            cls_rows.append(crow)
    pr_df, zero_df, cl_df = pd.DataFrame(pair_rows), pd.DataFrame(zero_rows), pd.DataFrame(cls_rows)

    gate, ok_all = {}, True
    zref = cref.groupby(["model", "record"]).zero.first()
    zerr = max(abs(r.K0 - zref[(str(r.seed), r.record)]) for r in zero_df.itertuples())
    gate["k1_zero_night_max_err_pp"] = round(float(zerr), 4)
    ok_all &= zerr <= GATE_TOL
    yz = float(zero_df[zero_df.seed == seeds[0]].Y0.mean())
    if formal:
        gate["yasa_zero_full"] = [round(yz, 4), round(M.C_YASA_FULL, 4)]
        ok_all &= abs(yz - M.C_YASA_FULL) <= GATE_TOL
        prev = json.loads(MAIN_SUMMARY.read_text())["pairs"]
        for p in ("Y_D3-Y0", "Y_SR-Y_D2"):
            now = float(pr_df[(pr_df.pair == p) & (pr_df["mask"] == "d1")].groupby("record")["diff"].mean().mean())
            gate[p] = [round(now, 3), prev[p]["d1"]["mean"]]
            ok_all &= abs(now - prev[p]["d1"]["mean"]) <= GATE_TOL
    gate["passed"] = bool(ok_all)
    (out / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print("GATE " + json.dumps(gate), flush=True)
    if not ok_all:
        fail("reproduction gate failed; fusion results are not written")
    if a.records:
        print("PILOT (feasibility only): gate checked, scores not summarised", flush=True)
        print(json.dumps(dict(pair_rows=len(pr_df), elapsed_s=round(time.time() - t0),
                              finite=bool(np.isfinite(pr_df["diff"]).all()))), flush=True)
        print("DONE", flush=True)
        return

    pr_df.to_csv(out / "pairs.csv", index=False)
    cl_df.to_csv(out / "perclass_d1.csv", index=False)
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
            v = "no_meaningful_increment"
        elif lo > 0:
            v = "representation_adds"
        elif hi < 0:
            v = "fusion_hurts"
        else:
            v = "unresolved"
        return dict(verdict=v, exceeds_tau=bool(lo > TAU or hi < -TAU))

    summ = dict(stage="development, HMC-50, local exploratory (not committed)", gate=gate, primary=f"{PRIMARY} at d1",
                pairs={}, kappa={}, perclass_d1={})
    for (pair, mk), g in pr_df.groupby(["pair", "mask"]):
        summ["pairs"].setdefault(pair, {})[mk] = two_dim(g, "diff")
        summ["kappa"].setdefault(pair, {})[mk] = two_dim(g, "kappa_diff")
    for pair, g in cl_df.groupby("pair"):
        summ["perclass_d1"][pair] = {s: two_dim(g, s) for s in ST}
    summ["primary_verdict"] = verdict(summ["pairs"][PRIMARY]["d1"]["ci95"])
    summ["fh_d3_verdict"] = verdict(summ["pairs"]["FH_D3-Y_D3"]["d1"]["ci95"])
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summ, indent=1, ensure_ascii=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
