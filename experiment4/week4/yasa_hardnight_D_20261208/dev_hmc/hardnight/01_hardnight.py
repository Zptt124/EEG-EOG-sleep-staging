"""D（12-07，开发集，探索性）：YASA 困难夜晚筛查。方案见 prelock_hardnight.md。

一次运行完成：
  免费方法 L_SRC / BEM（BCTS+EM）/ BBSE / OR（oracle，解释用）；
  标签校准 Ylin / Ybias（线性 / 只调偏置）× 标注位置 SR（随机散点 40 组）/ D3（三块覆盖）/ U（把握度最低 60 段）；
  LP_SR（60 段经验先验插件，解释用）；纯人工替换 Def_U / Def_R；标注+校准 AC_X；
  剩余片段（d1 掩码）与整晚两种评分；临床指标；困难夜晚 H / H_nt 分组。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
BSN = HERE.parent.parent / "bsn_control"
sys.path.insert(0, str(BSN))
from bsn_common import V, FEATS, REPLAY, ENGINE, SELECTIONS, ROSTERS  # noqa: E402

BIG = Path.home() / "sleep_project/week4/big"
PROBA = BIG / "yasa_start/proba_v01"
REF = {"lin": BIG / "yasa_start/calib_formal", "bias": BIG / "yasa_start/bias_formal"}
CALIB = V.CALIB
BUDGET, SUB, M_RAND, N_HARD = 60, 20, 40, 13
TAU, GATE_TOL = 1.0, 0.02
BOOT_SEED, NBOOT = 20261208, 10000
C_YASA_FULL = 68.28013429133522
FREE = ["L_SRC", "BEM", "BBSE"]
CLIN = ["stageL1", "TST", "WASO", "REMlat", "W_min", "N1_min", "N2_min", "N3_min", "REM_min"]
GROUPS = ["all", "H", "E", "Hnt", "Ent"]


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def far_mask(lab, N, d=1):
    m = np.ones(N, bool)
    for off in range(-d, d + 1):
        j = lab + off
        m[j[(j >= 0) & (j < N)]] = False
    return m


def kappa_batch(P, Y, M):
    oh_p = np.eye(5)[P]
    oh_y = np.eye(5)[Y]
    cm = np.einsum("kn,nc,knd->kcd", M.astype(float), oh_y, oh_p)
    n = cm.sum((1, 2))
    po = np.trace(cm, axis1=1, axis2=2) / np.maximum(n, 1)
    pe = (cm.sum(2) * cm.sum(1)).sum(1) / np.maximum(n, 1) ** 2
    return np.where(1 - pe > 0, (po - pe) / np.maximum(1 - pe, 1e-12), np.nan)


def n1_batch(P, Y, M):
    """N1 F1 [K]；掩码内没有 N1 真值时为 NaN（与 12-05 一致）。"""
    yt = (Y == 1)[None] & M
    pp = (P == 1) & M
    sup = yt.sum(1)
    f = 200.0 * (yt & pp).sum(1) / np.maximum(sup + pp.sum(1), 1)
    return np.where(sup > 0, f, np.nan)


def clinical(P):
    """P [K,N] → dict 指标 [K]（分钟）。"""
    P = np.atleast_2d(P)
    K, N = P.shape
    sleep = P != 0
    has = sleep.any(1)
    first = sleep.argmax(1)
    last = N - 1 - sleep[:, ::-1].argmax(1)
    cw = np.cumsum(P == 0, 1)
    rows = np.arange(K)
    waso = np.where(has, cw[rows, last] - cw[rows, first], 0) * 0.5
    rem = P == 4
    has_rem = rem.any(1) & has
    lat = np.where(has_rem, (rem.argmax(1) - first) * 0.5, np.nan)
    out = dict(TST=sleep.sum(1) * 0.5, WASO=waso, REMlat=lat)
    for c, s in enumerate(["W", "N1", "N2", "N3", "REM"]):
        out[f"{s}_min"] = (P == c).sum(1) * 0.5
    return out


def clin_err(P, truth):
    c = clinical(P)
    e = {k: np.abs(c[k] - truth[k][0]) for k in c}
    e["stageL1"] = sum(e[f"{s}_min"] for s in ["W", "N1", "N2", "N3", "REM"])
    return {k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for k, v in e.items()}


def em_prior(q, pi_s, tol=1e-8, it=1000):
    pi_t = pi_s.copy()
    for _ in range(it):
        r = q * (pi_t / pi_s)
        r /= r.sum(1, keepdims=True)
        new = r.mean(0)
        done = np.abs(new - pi_t).max() < tol
        pi_t = new
        if done:
            break
    r = q * (pi_t / pi_s)
    return r / r.sum(1, keepdims=True)


def bias_only(P0, H, Y, Mk, rep_h, rep_y, lr, alpha, lam, eps, checkpoints):
    """与 03_yasa_bias_only.py 逐行相同：P = [I | b]，只学 b。"""
    T = H.shape[0]
    base = P0.expand(T, -1, -1).clone()
    b = torch.zeros(T, 5, 1, device=P0.device, requires_grad=True)
    opt = torch.optim.Adam([b], lr=lr)
    n_eff = Mk.sum(1).clamp(min=1)
    out = {}
    for t in range(max(checkpoints)):
        opt.zero_grad(set_to_none=True)
        P = torch.cat([base[:, :, :-1], base[:, :, -1:] + b], 2)
        logits = torch.einsum("tnd,tkd->tnk", H, P)
        ce = F.cross_entropy(logits.reshape(-1, 5), Y.clamp(min=0).reshape(-1),
                             label_smoothing=eps, reduction="none").view(T, -1)
        loss_t = (ce * Mk).sum(1) / n_eff
        if alpha:
            rl = torch.einsum("rd,tkd->trk", rep_h[t], P)
            loss_t = loss_t + alpha * F.cross_entropy(rl.reshape(-1, 5), rep_y[t].repeat(T),
                                                      reduction="none").view(T, -1).mean(1)
        if lam:
            loss_t = loss_t + lam * (b ** 2).sum((1, 2))
        loss_t.sum().backward()
        opt.step()
        if t + 1 in checkpoints:
            out[t + 1] = torch.cat([base[:, :, :-1], base[:, :, -1:] + b.detach()], 2)
    return out


def src_bias(rep_lp, rep_y):
    """12-07 L_SRC：目标项为 0 的只调偏置（每步一个回放小批）。"""
    b = torch.zeros(5, requires_grad=True)
    opt = torch.optim.Adam([b], lr=CALIB["lr"])
    for t in range(CALIB["steps"]):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(rep_lp[t] + b, rep_y[t]) + CALIB["lam"] * (b ** 2).sum()
        loss.backward()
        opt.step()
    return b.detach().numpy().astype(np.float64)


def fit_bcts(lp, y):
    """BCTS：logits = lp / T + b，在回放段上用 L-BFGS 最小化 NLL。"""
    x, t = torch.tensor(lp, dtype=torch.float64), torch.tensor(y, dtype=torch.long)
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(5, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logT, b], lr=0.5, max_iter=500, tolerance_grad=1e-10, tolerance_change=1e-12,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x / logT.exp() + b, t)
        loss.backward()
        return loss
    opt.step(closure)
    return float(logT.exp()), b.detach().numpy()


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--records", default="", help="pilot: comma list; gate + timing only")
    ap.add_argument("--rosters", default=",".join(map(str, ROSTERS)))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(0)
    dev = "cuda"
    calibrate, _ = V.load_engine(str(ENGINE))
    engines = {"lin": calibrate, "bias": bias_only}

    Z = np.load(FEATS, allow_pickle=False)
    all_recs = sorted({k[:-2] for k in Z.files if k.endswith("_x")})
    rec_index = {r: i for i, r in enumerate(all_recs)}
    if len(all_recs) != 50:
        fail(f"expected 50 HMC dev nights, found {len(all_recs)}")
    recs = all_recs if not a.records else [r for r in all_recs if r in a.records.split(",")]
    if a.records and len(recs) != len(a.records.split(",")):
        fail("some --records not in raw.npz")
    rosters = [int(x) for x in a.rosters.split(",")]
    formal = not a.records and rosters == list(ROSTERS)

    # ---------- 夜
    nights = {}
    for rec in all_recs:
        y, (w0, w1) = Z[f"{rec}_y"].astype(np.int64), Z[f"{rec}_win"]
        cent = np.arange(w0, w1)
        if (y[cent] < 0).any():
            fail(f"{rec}: unscored epochs in window")
        with np.load(PROBA / "hmc" / f"{rec}.npz") as q:
            if not q["valid"][cent].all():
                fail(f"{rec}: invalid YASA signal in window")
            raw = q["proba"][cent].astype(np.float64)
            ypred = q["pred"][cent].astype(np.int64)
        lp = np.log(np.maximum(raw, 1e-6))
        if not np.array_equal(lp.argmax(1), ypred):
            fail(f"{rec}: proba argmax differs from YASA prediction")
        p = np.maximum(raw, 1e-6)
        p /= p.sum(1, keepdims=True)
        N = len(cent)
        conf = p.max(1)
        nt_mask = np.zeros(N, bool)
        nt_mask[1:-1] = (ypred[1:-1] == ypred[:-2]) & (ypred[1:-1] == ypred[2:])
        nights[rec] = dict(p=p, lp=lp, y=y[cent], ypred=ypred, w0=int(w0), N=N,
                           Y1=np.eye(5, dtype=np.float32)[y[cent]],
                           Hy=torch.cat([torch.tensor(lp, dtype=torch.float32), torch.ones(N, 1)], 1),
                           conf=float(conf.mean()), conf_nt=float(conf[nt_mask].mean()) if nt_mask.any() else float(conf.mean()),
                           U=np.sort(np.argsort(conf, kind="stable")[:BUDGET]),
                           truth=clinical(y[cent][None]))
    pi_mean = {r: nights[r]["p"].mean(0) for r in all_recs}

    # 困难夜晚分组（不看标签）
    order = sorted(all_recs, key=lambda r: (nights[r]["conf"], r))
    order_nt = sorted(all_recs, key=lambda r: (nights[r]["conf_nt"], r))
    H, Hnt = set(order[:N_HARD]), set(order_nt[:N_HARD])
    group_of = {"all": set(all_recs), "H": H, "E": set(all_recs) - H, "Hnt": Hnt, "Ent": set(all_recs) - Hnt}
    pd.DataFrame([dict(record=r, conf=nights[r]["conf"], conf_nt=nights[r]["conf_nt"], H=r in H, Hnt=r in Hnt)
                  for r in all_recs]).to_csv(out / "night_groups.csv", index=False)

    # ---------- Sleep-EDF 回放
    sedf = {}
    for f in sorted((PROBA / "sleepedf").glob("*.npz")):
        with np.load(f) as q:
            sedf[f.stem] = (int(q["lo"]), np.log(np.maximum(q["proba"], 1e-6)), q["valid"].copy())
    rep_all = pd.read_csv(REPLAY)
    sel = pd.read_csv(SELECTIONS)

    def sub_idx(starts, w0):
        return np.sort(np.concatenate([np.arange(int(s) - w0, int(s) - w0 + SUB) for s in str(starts).split(";")]))

    W0y = torch.cat([torch.eye(5), torch.zeros(5, 1)], 1)

    def run_calib(engine, Hs_list, Ys_list, rep_h, rep_y):
        Hs, Ys = torch.stack(Hs_list), torch.stack(Ys_list)
        Ps = []
        for i in range(0, len(Hs), 1200):
            h, y = Hs[i:i + 1200].to(dev), Ys[i:i + 1200].to(dev)
            Ps.append(engine(W0y.to(dev), h, y, torch.ones_like(y, dtype=torch.bool), rep_h, rep_y, CALIB["lr"],
                             CALIB["alpha"], CALIB["lam"], CALIB["eps"], [CALIB["steps"]])[CALIB["steps"]].cpu())
        return torch.cat(Ps)

    rem_rows, whole_rows, clin_rows = [], [], []
    src_info = {}
    for roster in rosters:
        rp = rep_all[(rep_all.roster == roster) & (rep_all.step < CALIB["steps"])].sort_values(["step", "slot"])
        lps = []
        for r, e in zip(rp.record_id, rp.epoch_index):
            lo, lp, ok = sedf[r]
            if not ok[e - lo]:
                fail(f"replay epoch {r}/{e} has invalid signal")
            lps.append(lp[e - lo])
        rep_np = np.stack(lps)
        rep_y_np = rp.stage.to_numpy()
        rep_h = torch.cat([torch.tensor(rep_np, dtype=torch.float32), torch.ones(len(rep_np), 1)], 1)
        rep_h = rep_h.view(CALIB["steps"], -1, 6).to(dev)
        rep_y = torch.tensor(rep_y_np, dtype=torch.long).view(CALIB["steps"], -1).to(dev)
        # 免费方法的源端参数
        b_src = src_bias(torch.tensor(rep_np, dtype=torch.float32).view(CALIB["steps"], -1, 5),
                         torch.tensor(rep_y_np, dtype=torch.long).view(CALIB["steps"], -1))
        T, b_bc = fit_bcts(rep_np, rep_y_np)
        pi_s = np.bincount(rep_y_np, minlength=5) / len(rep_y_np)
        q_rep = softmax(rep_np / T + b_bc)
        C = np.zeros((5, 5))
        np.add.at(C, (q_rep.argmax(1), rep_y_np), 1)
        C /= C.sum()
        src_info[roster] = dict(b_src=np.round(b_src, 4).tolist(), T=round(T, 4), b_bcts=np.round(b_bc, 4).tolist(),
                                pi_s=np.round(pi_s, 4).tolist())

        # 标注位置
        labs = {}
        for rec in recs:
            nt = nights[rec]
            g = sel[(sel.roster == roster) & (sel.record == rec) & (sel.arm == "D3")]
            d3 = sub_idx(g.starts.iloc[0], nt["w0"])
            rng = np.random.default_rng(np.random.SeedSequence([20261205, 11, roster, rec_index[rec]]))
            sr = [np.sort(rng.choice(nt["N"], BUDGET, replace=False)) for _ in range(M_RAND)]
            if len(d3) != BUDGET:
                fail(f"{rec} roster {roster}: D3 has {len(d3)} epochs")
            labs[rec] = {"SR": sr, "D3": [d3], "U": [nt["U"]]}

        # 标签校准（两种引擎 × 三种位置）
        cal = {}
        for ename, engine in engines.items():
            Hs, Ys, where = [], [], []
            for rec in recs:
                for lay in ("SR", "D3", "U"):
                    where.append((rec, lay, len(Hs), len(labs[rec][lay])))
                    for li in labs[rec][lay]:
                        Hs.append(nights[rec]["Hy"][li])
                        Ys.append(torch.tensor(nights[rec]["y"][li]))
            Pall = run_calib(engine, Hs, Ys, rep_h, rep_y)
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
            q_bbse = q_b * (pi_t / pi_s)
            pi_c = np.mean([pi_mean[r] for r in all_recs if r != rec], 0)
            pi_true = np.bincount(y, minlength=5) / N
            free = {"Y0": nt["ypred"],
                    "L_SRC": softmax(nt["lp"] + b_src).argmax(1),
                    "BEM": em_prior(q_b, pi_s).argmax(1),
                    "BBSE": q_bbse.argmax(1),
                    "OR": (nt["p"] * (pi_true / pi_c)).argmax(1)}
            lp_sr = []
            for li in labs[rec]["SR"]:
                pih = (np.bincount(y[li], minlength=5) + 5 * pi_s) / (BUDGET + 5)
                lp_sr.append((q_b * (pih / pi_s)).argmax(1))
            lp_sr = np.stack(lp_sr)

            # 剩余片段（每种位置的 d1 掩码）
            for lay in ("SR", "D3", "U"):
                M = np.stack([far_mask(li, N) for li in labs[rec][lay]])
                K = len(M)
                arms = dict(free)
                arms[f"Ylin_{lay}"] = cal[("lin", lay, rec)]
                arms[f"Ybias_{lay}"] = cal[("bias", lay, rec)]
                if lay == "SR":
                    arms["LP_SR"] = lp_sr
                row = dict(roster=roster, record=rec, layout=lay, kept=float(M.sum(1).mean()))
                for arm, pa in arms.items():
                    P = np.broadcast_to(pa, (K, N))
                    row[f"{arm}|f1"] = float(V.f1_batch(P, Y1, M)[0].mean())
                    row[f"{arm}|kappa"] = float(np.nanmean(kappa_batch(P, y, M)))
                    n1 = n1_batch(P, y, M)
                    row[f"{arm}|n1"] = float(np.nanmean(n1)) if np.isfinite(n1).any() else np.nan
                rem_rows.append(row)

            # 整晚（标注段按替换后的结果算）
            full = np.ones((1, N), bool)

            def replaced(P, lab_list):
                P = np.array(np.broadcast_to(P, (len(lab_list), N)))
                for k, li in enumerate(lab_list):
                    P[k, li] = y[li]
                return P
            whole = dict(free)
            whole["Def_U"] = replaced(nt["ypred"], labs[rec]["U"])
            whole["Def_R"] = replaced(nt["ypred"], labs[rec]["SR"])
            for lay in ("SR", "D3", "U"):
                for ename in ("lin", "bias"):
                    whole[f"AC_{lay}_{ename}"] = replaced(cal[(ename, lay, rec)], labs[rec][lay])
            wrow = dict(roster=roster, record=rec)
            crow = dict(roster=roster, record=rec)
            for arm, pa in whole.items():
                P = np.atleast_2d(pa)
                Mf = np.broadcast_to(full, P.shape)
                wrow[f"{arm}|f1"] = float(V.f1_batch(P, Y1, Mf)[0].mean())
                wrow[f"{arm}|kappa"] = float(np.nanmean(kappa_batch(P, y, Mf)))
                n1 = n1_batch(P, y, Mf)
                wrow[f"{arm}|n1"] = float(np.nanmean(n1)) if np.isfinite(n1).any() else np.nan
                for k, v in clin_err(P, nt["truth"]).items():
                    crow[f"{arm}|{k}"] = v
            whole_rows.append(wrow)
            clin_rows.append(crow)

    rem, whole, clin = pd.DataFrame(rem_rows), pd.DataFrame(whole_rows), pd.DataFrame(clin_rows)

    # ---------- 复现门槛
    gate = {}
    y0_full = float(np.mean([V.f1_batch(nights[r]["ypred"][None], nights[r]["Y1"], np.ones((1, nights[r]["N"]), bool))[0][0]
                             for r in all_recs]))
    gate["yasa_zero_full"] = dict(now=round(y0_full, 4), ok=bool(abs(y0_full - C_YASA_FULL) <= GATE_TOL))
    d3 = rem[rem.layout == "D3"].set_index(["roster", "record"])
    for ename, col in (("lin", "Ylin_D3"), ("bias", "Ybias_D3")):
        ref = pd.read_csv(REF[ename] / "pairs.csv")
        ref = ref[(ref.pair == "Y_D3-Y0") & (ref["mask"] == "d1")].set_index(["roster", "record"])["diff"]
        err = max(abs((d3.loc[k, f"{col}|f1"] - d3.loc[k, "Y0|f1"]) - ref.loc[k]) for k in d3.index)
        gate[f"{col}_minus_Y0_night_max_err"] = round(float(err), 5)
    if formal:
        sr = rem[rem.layout == "SR"].set_index(["roster", "record"])
        for ename, col in (("lin", "Ylin_SR"), ("bias", "Ybias_SR")):
            ab = pd.read_csv(REF[ename] / "absolute_own_mask_d1.csv")
            ab = ab[ab.seed == -1].set_index(["roster", "record"])["Y_SR"]   # 只取 YASA 行
            gate[f"{col}_abs_night_max_err"] = round(float(max(abs(sr.loc[k, f"{col}|f1"] - ab.loc[k]) for k in sr.index)), 5)
    gate["passed"] = bool(gate["yasa_zero_full"]["ok"] and all(v <= GATE_TOL for k, v in gate.items() if k.endswith("_err")))
    (out / "gate.json").write_text(json.dumps(gate, indent=1) + "\n")
    print("GATE " + json.dumps(gate), flush=True)
    if not gate["passed"]:
        fail("reproduction gate failed; results are not written")
    if not formal:
        # 只列出含非有限值的列名（不读分数）
        bad = {lay: [c for c in g if c.endswith("|f1") and not np.isfinite(g[c].to_numpy(float)).all()]
               for lay, g in rem.groupby("layout")}
        bad["whole"] = [c for c in whole if c.endswith("|f1") and not np.isfinite(whole[c].to_numpy(float)).all()]
        print("NONFINITE_F1_COLUMNS " + json.dumps(bad), flush=True)
        print(json.dumps(dict(rem_rows=len(rem), whole_rows=len(whole), elapsed_s=round(time.time() - t0, 1),
                              # LP_SR 只在 SR 位置有，其余列在所有位置都应有限
                              finite=bool(np.isfinite(rem[[c for c in rem if c.endswith("|f1") and not c.startswith("LP_SR")]].to_numpy()).all()
                                          and rem.loc[rem.layout == "SR", "LP_SR|f1"].notna().all()
                                          and np.isfinite(whole.filter(like="|f1").to_numpy()).all()))), flush=True)
        print("PILOT (feasibility only): scores not summarised", flush=True)
        print("DONE", flush=True)
        return

    rem.to_csv(out / "remainder_per_roster_night.csv", index=False)
    whole.to_csv(out / "whole_per_roster_night.csv", index=False)
    clin.to_csv(out / "clinical_abs_err_per_roster_night.csv", index=False)

    # ---------- 统计
    rng = np.random.default_rng(BOOT_SEED)
    gidx = {g: sorted(group_of[g]) for g in GROUPS}
    bidx = {g: rng.integers(len(gidx[g]), size=(NBOOT, len(gidx[g]))) for g in GROUPS}

    def per_rec(df, expr):
        v = expr(df)
        return pd.Series(v.to_numpy(), index=df.record).groupby(level=0).mean()

    def boot_groups(s):
        res, bs = {}, {}
        for g in GROUPS:
            v = s.reindex(gidx[g]).to_numpy()
            b = np.array([np.nanmean(v[bidx[g][i]]) for i in range(NBOOT)])
            bs[g] = b
            res[g] = dict(mean=round(float(np.nanmean(v)), 3), ci95=[round(float(x), 3) for x in np.percentile(b, [2.5, 97.5])],
                          positive=f"{int((v > 0).sum())}/{int(np.isfinite(v).sum())}")
        for hg, eg in (("H", "E"), ("Hnt", "Ent")):
            d = bs[hg] - bs[eg]
            res[f"{hg}-{eg}"] = dict(mean=round(res[hg]["mean"] - res[eg]["mean"], 3),
                                     ci95=[round(float(x), 3) for x in np.percentile(d, [2.5, 97.5])])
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

    def diff(df, a_, b_, metric):
        return boot_groups(per_rec(df, lambda d: d[f"{a_}|{metric}"] - d[f"{b_}|{metric}"]))

    S = dict(stage="development, HMC-50; YASA 0.8.1 eeg+eog; 8 fixed rosters; exploratory", gate=gate, source=src_info,
             groups=dict(H=sorted(H), Hnt=sorted(Hnt), overlap=len(H & Hnt)))
    y0f = per_rec(whole, lambda d: d["Y0|f1"])
    confs = pd.Series({r: nights[r]["conf"] for r in all_recs})
    S["check_conf_vs_Y0_f1_spearman"] = round(float(spearmanr(confs.reindex(all_recs), y0f.reindex(all_recs))[0]), 3)

    rsr = rem[rem.layout == "SR"]
    free_means = {f: float(per_rec(rsr, lambda d, f=f: d[f"{f}|f1"] - d["Y0|f1"]).mean()) for f in FREE}
    best = max(FREE, key=free_means.get)
    S["best_label_free_all50_SR"] = dict(arm=best, means={k: round(v, 3) for k, v in free_means.items()})

    R = {}
    for lay, arms in (("SR", FREE + ["OR", "Ylin_SR", "Ybias_SR", "LP_SR"]), ("D3", FREE + ["OR", "Ylin_D3", "Ybias_D3"]),
                      ("U", FREE + ["OR", "Ylin_U", "Ybias_U"])):
        df = rem[rem.layout == lay]
        R[lay] = {}
        for arm in arms:
            R[lay][f"{arm}-Y0"] = {m: diff(df, arm, "Y0", m) for m in ("f1", "kappa", "n1")}
        for arm in [x for x in arms if x.startswith(("Y", "LP"))]:
            R[lay][f"{arm}-{best}"] = {m: diff(df, arm, best, m) for m in ("f1", "kappa", "n1")}
            R[lay][f"{arm}-OR"] = {m: diff(df, arm, "OR", m) for m in ("f1", "kappa", "n1")}
    S["remainder"] = R

    W = {}
    warms = ["L_SRC", "BEM", "BBSE", "OR", "Def_U", "Def_R"] + [f"AC_{l}_{e}" for l in ("SR", "D3", "U") for e in ("lin", "bias")]
    for arm in warms:
        W[f"{arm}-Y0"] = {m: diff(whole, arm, "Y0", m) for m in ("f1", "kappa", "n1")}
    for a_, b_ in (("AC_SR_lin", "Def_U"), ("AC_SR_bias", "Def_U"), ("AC_U_lin", "Def_U"), ("AC_U_bias", "Def_U"),
                   ("AC_D3_lin", "Def_U"), ("AC_SR_lin", "Def_R"), ("AC_U_lin", "AC_SR_lin"), ("Def_U", "Def_R")):
        W[f"{a_}-{b_}"] = {m: diff(whole, a_, b_, m) for m in ("f1", "kappa", "n1")}
    S["whole"] = W

    Cn = {"absolute": {}, "delta_vs_Y0": {}, "pairs": {}}
    for arm in ["Y0"] + warms:
        Cn["absolute"][arm] = {k: round(float(per_rec(clin, lambda d, k=k: d[f"{arm}|{k}"]).mean()), 2) for k in CLIN}
        if arm != "Y0":
            Cn["delta_vs_Y0"][arm] = {k: diff(clin, arm, "Y0", k) for k in CLIN}
    for a_, b_ in (("AC_SR_lin", "Def_U"), ("AC_U_lin", "Def_U"), ("AC_SR_lin", best)):
        Cn["pairs"][f"{a_}-{b_}"] = {k: diff(clin, a_, b_, k) for k in CLIN}
    S["clinical_abs_err_minutes"] = Cn

    gain = per_rec(rsr, lambda d: d["Ylin_SR|f1"] - d["Y0|f1"])
    gain_vs_free = per_rec(rsr, lambda d: d["Ylin_SR|f1"] - d[f"{best}|f1"])
    S["spearman_conf_vs_gain"] = dict(
        Ylin_SR_minus_Y0=round(float(spearmanr(confs.reindex(all_recs), gain.reindex(all_recs))[0]), 3),
        Ylin_SR_minus_best_free=round(float(spearmanr(confs.reindex(all_recs), gain_vs_free.reindex(all_recs))[0]), 3))

    p1 = R["SR"][f"Ylin_SR-{best}"]["f1"]
    p2 = W["AC_SR_lin-Def_U"]["f1"]
    S["P1"] = dict(comparison=f"remainder Ylin_SR - {best}", H=p1["H"], verdict_H=verdict(p1["H"]["ci95"]),
                   all=p1["all"], verdict_all=verdict(p1["all"]["ci95"]), E=p1["E"], H_minus_E=p1["H-E"],
                   Hnt=p1["Hnt"], verdict_Hnt=verdict(p1["Hnt"]["ci95"]))
    S["P2"] = {g: dict(**p2[g], verdict=verdict(p2[g]["ci95"])) for g in ("all", "H", "E", "Hnt")}
    S["P2"]["H-E"] = p2["H-E"]
    (out / "summary.json").write_text(json.dumps(S, indent=1) + "\n")
    print(json.dumps({k: S[k] for k in ("gate", "groups", "check_conf_vs_Y0_f1_spearman", "best_label_free_all50_SR",
                                        "P1", "P2", "spearman_conf_vs_gain")}, indent=1), flush=True)
    print(f"elapsed {time.time() - t0:.0f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
