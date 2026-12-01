"""D（12-02 轮，探索性，HMC-50 raw，8 份名单，本人校准 v02）：三块预算下 原覆盖 vs K-means，并在共同评分段上补齐逐类结果。

条件（与 07/09 相同的特征、候选网格、校准、解码；只新增 D4）
  D1  1×30 分钟，原覆盖 cover（单块候选 60 段、步长 10；起点标准化 + 整体 L2；块外到块内最大余弦的平均；同分取最早）
  D2  3×10 分钟，随机：关灯窗口按段数三等分 [0,T//3)、[T//3,2T//3)、[2T//3,T)，每个时段从完整落在本时段内的
      20 段子块（步长 5）中均匀取一块；每晚每名单 M=40 组，PCG64(SeedSequence([20261201, 7, roster, night_idx]))（与 07 相同）
  D3  3×10 分钟，原覆盖全局贪心：每步在尚未选块的时段候选中，选使“并集覆盖分”（并集外各段到并集内最大余弦的平均）
      最高的子块，然后锁定该时段；严格大于（容差 1e-12）才替换，所以同分取“时段靠前、起点靠前”的子块（与 07 相同）
  D4  3×10 分钟，K-means 全局贪心（新增）：本晚窗口内特征 zs 上 KMeans(K=5, k-means++, n_init=10, random_state=0)
      （sklearn，与 05_validity.py 的 kmeans5 逐字相同），中心做 L2 归一化；
      并集 K-means 分 = 5 个中心到并集内最大余弦的平均（各簇等权）；选择顺序、时段锁定、同分处理与 D3 完全相同
候选块只按时间生成；本批 HMC-50 窗口内无未评分段（脚本会检查），不读分期标签。
校准：每个方案的 60 段合起来只校准一次，v02 配置不变（Linear(128,5)、Adam 3e-3、200 步、平滑 0.1、回放权重 1、λ=0.1），
      K1 上下文用原夜真实邻居。

评分（主口径 Δ=15 分钟共同掩码：两个方案所有标注子块各自前后 Δ 以内的段都去掉）
  主比较（唯一）：D3 − D4，逐人五类 Macro-F1（分母为 0 的类计 0）。
  次要：D4 − D2（K-means 三块相对随机三块）。复现核对：D3 − D2、D3 − D1，须与 07 的 +3.14、+2.63 一致（容差 0.02 pp）。
  敏感性：Δ=0、30 分钟（只报 Macro-F1）。
  D2 配对：D3/D4 与每个 D2 样本分别配对，先在样本上平均（空掩码样本不计），再进入被试 × 名单。
  区间：被试重抽（10,000 次）和“被试 × 名单”双层交叉重抽（10,000 次），rng = PCG64(2026120211)。
  判读（τ = 1 pp，以双层区间为准，运行前写定；12-02 按组内修订改为先判等价）：
    −1 ≤ lower 且 upper ≤ +1       → equivalent_within_tau（同时报告方向）
    否则 lower > 0                 → cover_leads
    否则 upper < 0                 → kmeans_leads
    其余                           → unresolved
    另报 lead_exceeds_tau：区间整体高于 +1 或整体低于 −1 时才主张领先幅度超过 1 pp
逐类（Δ=15，四对：D3−D2、D3−D1、D3−D4、D4−D2）
  逐人逐类：某个配对实例的共同掩码里该类真值段数为 0 时，该实例的该类差值记为缺失；先对样本、再对名单求平均（忽略缺失），
  某人所有实例都缺失则该人该类不可评分；报告每类可评分人数、被试区间和双层区间。
  合并口径（对照）：每份名单把各人的共同掩码混淆矩阵相加（D2 先对样本取平均混淆矩阵）后算逐类 F1，名单间平均；被试重抽区间。
  注意：合并口径用的是“样本平均混淆矩阵”的 F1，不是 F1 的期望，只作对照。
另存：每个方案的选块位置（record 内 epoch_index 起点，供 C 复用）、逐方案预测（int8）、Δ=15 各配对实例的共同掩码混淆矩阵。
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
from sklearn.cluster import KMeans

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("v05", HERE / "05_validity.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

CALIB = V.CALIB
BLOCK, STEP, SUB, SUBSTEP = 60, 10, 20, 5
DELTAS_MIN = [0, 15, 30]
PRIMARY_DELTA = 15
TAU = 1.0
ST = ["W", "N1", "N2", "N3", "REM"]
PAIRS = ["D3-D4", "D4-D2", "D3-D2", "D3-D1"]
REPRO = {"D3-D1": 2.63, "D3-D2": 3.14}     # 07_budget_shape.py, Δ=15 均值
REPRO_TOL = 0.02
BOOT_SEED = 2026120211
NBOOT = 10000


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def union_cov(z, idx_in, N):
    m = np.ones(N, bool)
    m[idx_in] = False
    return (z[m] @ z[idx_in].T).max(1).mean()


def union_km(c, z, idx_in):
    return (c @ z[idx_in].T).max(1).mean()


def greedy(thirds, score):
    chosen, locked, starts = [], set(), []
    for _ in range(3):
        best = None
        for t in range(3):
            if t in locked:
                continue
            for cblk in thirds[t]:
                sc = score(np.concatenate(chosen + [cblk]))
                if best is None or sc > best[0] + 1e-12:
                    best = (sc, t, cblk)
        chosen.append(best[2])
        locked.add(best[1])
        starts.append(int(best[2][0]))
    return np.sort(np.concatenate(chosen)), sorted(starts)


def cm_f1(P, Y1, M):
    """P [K,N] 预测, Y1 [N,5], M [K,N]。返回 cm [K,5,5]、逐类 F1 [K,5]（分母 0 计 0）、真值支持 [K,5]。"""
    oh = np.eye(5, dtype=np.float32)[P]
    cm = np.einsum("kn,nc,knd->kcd", M.astype(np.float32), Y1, oh)
    tp = np.diagonal(cm, axis1=1, axis2=2)
    den = cm.sum(2) + cm.sum(1)
    f = np.where(den > 0, 200 * tp / np.maximum(den, 1), 0.0)
    return cm, f, cm.sum(2)


def f1_from_cm(cm):
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    den = cm.sum(-1) + cm.sum(-2)
    return np.where(den > 0, 200 * tp / np.maximum(den, 1e-12), 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--w6", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--rosters", default="1,5,9,13,17,21,26,30")
    ap.add_argument("--records", default="", help="comma list (pilot, feasibility only); empty = all")
    ap.add_argument("--m", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    calibrate, pad = V.load_engine(a.engine)
    idx = pd.read_csv(Path(a.w6) / "index.csv", usecols=["record_id", "epoch_index"])
    pos = {(r, e): i for i, (r, e) in enumerate(zip(idx.record_id, idx.epoch_index))}
    w6 = np.concatenate([np.load(Path(a.w6) / "eeg_std.npy", mmap_mode="r"),
                         np.load(Path(a.w6) / "eog_std.npy", mmap_mode="r")], 1).astype(np.float32)
    rep_all = pd.read_csv(a.replay)
    Z = np.load(Path(a.feats) / "raw.npz", allow_pickle=False)
    all_recs = sorted({k[:-2] for k in Z.files if k.endswith("_x")})
    rec_index = {r: i for i, r in enumerate(all_recs)}
    recs = all_recs
    if a.records:
        recs = [r for r in all_recs if r in a.records.split(",")]
        if len(recs) != len(a.records.split(",")):
            fail("some --records not found in raw.npz")
    abs_rows, pair_rows, cls_rows, sel_rows, lab_rows = [], [], [], [], []
    conf = {p: dict(roster=[], record=[], sample=[], a=[], b=[]) for p in PAIRS}
    t0 = time.time()
    for roster in [int(x) for x in a.rosters.split(",")]:
        base = torch.load(Path(a.base) / f"roster_{roster:02d}.pt", weights_only=False)
        model = V.ContextHead(384)
        model.load_state_dict(base["state_dict"])
        model.eval()
        mean, std = np.asarray(base["mean"], np.float32), np.asarray(base["std"], np.float32)
        W0 = torch.cat([model.out.weight.detach(), model.out.bias.detach()[:, None]], 1)
        aug = lambda h: torch.cat([h, torch.ones(len(h), 1)], 1)    # noqa: E731
        rp = rep_all[(rep_all.roster == roster) & (rep_all.step < CALIB["steps"])].sort_values(["step", "slot"])
        R = [[pos.get((r, ee), pos[(r, e)]) for ee in (e - 1, e, e + 1)] for r, e in zip(rp.record_id, rp.epoch_index)]
        rep_h = aug(V.hidden(model, mean, std, w6[np.array(R)])).view(CALIB["steps"], -1, 129)
        rep_y = torch.tensor(rp.stage.to_numpy(), dtype=torch.long).view(CALIB["steps"], -1)

        nights, tasks = {}, []
        preds_out = {}
        for rec in recs:
            x, y, (w0, w1) = Z[f"{rec}_x"], Z[f"{rec}_y"].astype(np.int64), Z[f"{rec}_win"]
            n = len(y)
            cent = np.arange(w0, w1)
            if (y[cent] < 0).any():
                fail(f"{rec}: unscored epochs inside window; candidate rule must change before running")
            N = len(cent)
            H = aug(V.hidden(model, mean, std, x[V.k1(n)[cent]]))
            with torch.no_grad():
                pred0 = (H @ W0.T).argmax(1).numpy()
            yc = y[cent]
            zs = V.l2((x[cent] - mean) / std)
            singles = [np.arange(s, s + BLOCK) for s in range(0, N - BLOCK + 1, STEP)]
            cuts = [0, N // 3, 2 * N // 3, N]
            thirds = [[np.arange(s, s + SUB) for s in range(cuts[t], cuts[t + 1] - SUB + 1, SUBSTEP)] for t in range(3)]
            if min(len(c) for c in thirds) < 1 or len(singles) < 2:
                fail(f"{rec}: too short for the candidate grid (07 skipped none of the 50 nights)")
            own1 = np.ones((len(singles), N), bool)
            for j, bi in enumerate(singles):
                own1[j, bi] = False
            cov1 = np.array([(zs[own1[j]] @ zs[bi].T).max(1).mean() for j, bi in enumerate(singles)])
            j_cov = int(np.argmax(cov1))
            d1 = singles[j_cov]
            d3, d3_starts = greedy(thirds, lambda u: union_cov(zs, u, N))
            km = KMeans(5, init="k-means++", n_init=10, random_state=0).fit(zs)
            cc = V.l2(km.cluster_centers_)
            d4, d4_starts = greedy(thirds, lambda u: union_km(cc, zs, u))
            rng = np.random.default_rng(np.random.SeedSequence([20261201, 7, roster, rec_index[rec]]))
            d2, d2_starts = [], []
            for _ in range(a.m):
                ks = [int(rng.integers(len(thirds[t]))) for t in range(3)]
                d2.append(np.sort(np.concatenate([thirds[t][ks[t]] for t in range(3)])))
                d2_starts.append([int(thirds[t][ks[t]][0]) for t in range(3)])
            schemes = [d1, d3, d4] + d2
            first = len(tasks)
            for bi in schemes:
                tasks.append((H[bi], torch.tensor(yc[bi])))
            nights[rec] = dict(H=H, y=yc, pred0=pred0, N=N, d1=d1, d3=d3, d4=d4, d2=d2, first=first,
                               n_schemes=len(schemes))
            ep0 = int(w0)       # 窗口内相对下标 + w0 = 记录内 epoch_index
            sel_rows.append(dict(roster=roster, record=rec, arm="D1", sample=0, starts=str(int(d1[0]) + ep0), length=BLOCK))
            sel_rows.append(dict(roster=roster, record=rec, arm="D3", sample=0, starts=";".join(str(s + ep0) for s in d3_starts), length=SUB))
            sel_rows.append(dict(roster=roster, record=rec, arm="D4", sample=0, starts=";".join(str(s + ep0) for s in d4_starts), length=SUB))
            for si, st in enumerate(d2_starts):
                sel_rows.append(dict(roster=roster, record=rec, arm="D2", sample=si, starts=";".join(str(s + ep0) for s in st), length=SUB))
            for name, bi in [("D1", d1), ("D3", d3), ("D4", d4)] + [("D2", s) for s in d2]:
                lab_rows.append(dict(roster=roster, record=rec, arm=name, **{s: int((yc[bi] == i).sum()) for i, s in enumerate(ST)}))
        BH, BY, BM = pad(tasks)
        P = calibrate(W0, BH, BY, BM, rep_h, rep_y, CALIB["lr"], CALIB["alpha"], CALIB["lam"], CALIB["eps"],
                      [CALIB["steps"]])[CALIB["steps"]]
        for rec, nt in nights.items():
            N, Y1 = nt["N"], np.eye(5, dtype=np.float32)[nt["y"]]
            with torch.no_grad():
                pred = torch.einsum("nd,bkd->bnk", nt["H"], P[nt["first"]:nt["first"] + nt["n_schemes"]]).argmax(-1).numpy()
            pr = {"D1": pred[0:1], "D3": pred[1:2], "D4": pred[2:3], "D2": pred[3:]}
            lab = {"D1": [nt["d1"]], "D3": [nt["d3"]], "D4": [nt["d4"]], "D2": nt["d2"]}
            preds_out[f"{rec}_pred0"] = nt["pred0"].astype(np.int8)
            for arm in ("D1", "D3", "D4", "D2"):
                preds_out[f"{rec}_{arm}"] = pr[arm].astype(np.int8)
            arow = dict(roster=roster, record=rec, N=N)
            for arm in ("D1", "D2", "D3", "D4"):
                M = np.ones((len(lab[arm]), N), bool)
                for i, bi in enumerate(lab[arm]):
                    M[i, bi] = False
                fa, _, _ = V.f1_batch(pr[arm], Y1, M)
                fb, _, _ = V.f1_batch(np.broadcast_to(nt["pred0"], (len(lab[arm]), N)), Y1, M)
                arow[f"{arm}_after"], arow[f"{arm}_before"] = float(fa.mean()), float(fb.mean())
            abs_rows.append(arow)
            ar = np.arange(N)

            def far(bi, d):
                m = np.ones(N, bool)
                segs = np.split(bi, np.where(np.diff(bi) > 1)[0] + 1)
                for sg in segs:
                    m &= (ar < sg[0] - d) | (ar > sg[-1] + d)
                return m

            for dmin in DELTAS_MIN:
                d = dmin * 2
                fm = {"D1": far(nt["d1"], d)[None], "D3": far(nt["d3"], d)[None], "D4": far(nt["d4"], d)[None],
                      "D2": np.stack([far(s, d) for s in nt["d2"]])}
                for key in PAIRS:
                    xa, xb = key.split("-")
                    K = max(len(pr[xa]), len(pr[xb]))
                    pa, pb = np.broadcast_to(pr[xa], (K, N)), np.broadcast_to(pr[xb], (K, N))
                    M = np.broadcast_to(fm[xa], (K, N)) & np.broadcast_to(fm[xb], (K, N))
                    ok = M.sum(1) > 0
                    fa, fap, mia = V.f1_batch(pa, Y1, M)
                    fb, fbp, _ = V.f1_batch(pb, Y1, M)
                    dd, ddp = (fa - fb)[ok], (fap - fbp)[ok]
                    pair_rows.append(dict(roster=roster, record=rec, delta_min=dmin, pair=key,
                                          diff=float(dd.mean()) if ok.any() else np.nan,
                                          diff_present=float(np.nanmean(ddp)) if ok.any() else np.nan,
                                          mask_median=float(np.median(M.sum(1))), empty_rate=float(1 - ok.mean()),
                                          missing_class_rate=float((mia[ok] > 0).mean()) if ok.any() else np.nan))
                    if dmin != PRIMARY_DELTA:
                        continue
                    cma, f1a, sup = cm_f1(pa, Y1, M)
                    cmb, f1b, _ = cm_f1(pb, Y1, M)
                    row = dict(roster=roster, record=rec, pair=key)
                    for k, c in enumerate(ST):
                        v = (f1a[:, k] - f1b[:, k])[ok & (sup[:, k] > 0)]
                        row[f"d_{c}"] = float(v.mean()) if len(v) else np.nan
                        row[f"avail_{c}"] = float((ok & (sup[:, k] > 0)).mean())
                    cls_rows.append(row)
                    for s in np.where(ok)[0]:
                        conf[key]["roster"].append(roster)
                        conf[key]["record"].append(rec)
                        conf[key]["sample"].append(int(s))
                        conf[key]["a"].append(cma[s])
                        conf[key]["b"].append(cmb[s])
        np.savez_compressed(out / f"preds_roster{roster:02d}.npz", **preds_out)
        print(f"roster {roster}: {len(nights)} nights, {len(tasks)} calibrations, {time.time() - t0:.0f}s", flush=True)

    ab_df = pd.DataFrame(abs_rows)
    ab_df.to_csv(out / "absolute.csv", index=False)
    pr_df = pd.DataFrame(pair_rows)
    pr_df.to_csv(out / "pairs.csv", index=False)
    cl_df = pd.DataFrame(cls_rows)
    cl_df.to_csv(out / "perclass_pairs_delta15.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(out / "selections.csv", index=False)
    pd.DataFrame(lab_rows).to_csv(out / "label_counts.csv", index=False)
    np.savez_compressed(out / "confusion_delta15.npz",
                        **{f"{p}__{k}": np.asarray(v) for p in PAIRS for k, v in conf[p].items()})
    rng = np.random.default_rng(BOOT_SEED)

    def two_level(df, col):
        Mx = df.pivot_table(index="roster", columns="record", values=col, dropna=False)
        A = Mx.values
        R, N = A.shape
        subj = np.nanmean(A, 0)
        fin = np.isfinite(subj)
        sv = subj[fin]
        b = rng.integers(len(sv), size=(NBOOT, len(sv)))
        one = np.percentile(sv[b].mean(1), [2.5, 97.5])
        Af = A[:, fin]
        ir = rng.integers(R, size=(NBOOT, R))
        est = np.array([np.nanmean(Af[ir[k]][:, b[k]]) for k in range(NBOOT)])
        two = np.percentile(est, [2.5, 97.5])
        per = np.nanmean(A, 1)
        return dict(mean=round(float(sv.mean()), 2), subject_ci95=[round(float(x), 2) for x in one],
                    two_level_ci95=[round(float(x), 2) for x in two], subjects_positive=f"{int((sv > 0).sum())}/{len(sv)}",
                    per_roster_range=[round(float(np.nanmin(per)), 2), round(float(np.nanmax(per)), 2)],
                    rosters_positive=f"{int((per > 0).sum())}/{R}", scorable_subjects=int(fin.sum()))

    def verdict(ci):
        # 先判等价（区间整体落在 [−τ, +τ]），再判方向；领先幅度超过 τ 须区间整体越过 ±τ
        lo, hi = ci
        if lo >= -TAU and hi <= TAU:
            v = "equivalent_within_tau"
        elif lo > 0:
            v = "cover_leads"
        elif hi < 0:
            v = "kmeans_leads"
        else:
            v = "unresolved"
        return dict(verdict=v, direction="cover" if lo + hi > 0 else "kmeans",
                    lead_exceeds_tau=bool(lo > TAU or hi < -TAU))

    summ = dict(stage="exploratory, HMC-50 raw, 8 rosters", pilot=bool(a.records), m_random_triples=a.m,
                primary="D3-D4 at delta=15 min, per-subject 5-class Macro-F1, verdict from two-level CI, tau=1 pp",
                absolute={}, pairs={}, perclass_delta15={}, pooled_perclass_delta15={})
    ab = ab_df.groupby("record").mean(numeric_only=True)
    for arm in ("D1", "D2", "D3", "D4"):
        summ["absolute"][arm] = dict(after=round(float(ab[f"{arm}_after"].mean()), 2),
                                     before_same_mask=round(float(ab[f"{arm}_before"].mean()), 2))
    for (pair, dmin), g in pr_df.groupby(["pair", "delta_min"]):
        s = two_level(g, "diff")
        s.update(diff_present=round(float(g.groupby("record").diff_present.mean().mean()), 2),
                 mask_median=float(g.mask_median.median()), empty_rate=round(float(g.empty_rate.mean()), 3),
                 missing_class_rate=round(float(g.missing_class_rate.mean()), 3))
        summ["pairs"].setdefault(pair, {})[f"delta_{dmin}min"] = s
    summ["primary_verdict"] = verdict(summ["pairs"]["D3-D4"][f"delta_{PRIMARY_DELTA}min"]["two_level_ci95"])
    for pair, g in cl_df.groupby("pair"):
        summ["perclass_delta15"][pair] = {c: two_level(g, f"d_{c}") for c in ST}
    # 合并口径：每份名单把（样本平均）混淆矩阵按人相加
    recs_all = sorted(cl_df.record.unique())
    ros_all = sorted(cl_df.roster.unique())
    ri = {r: i for i, r in enumerate(recs_all)}
    oi = {r: i for i, r in enumerate(ros_all)}
    for pair in PAIRS:
        cf = conf[pair]
        if not cf["a"]:
            continue
        A = np.zeros((len(ros_all), len(recs_all), 2, 5, 5))
        cnt = np.zeros((len(ros_all), len(recs_all)))
        for ro, rc, ca, cb in zip(cf["roster"], cf["record"], cf["a"], cf["b"]):
            A[oi[ro], ri[rc], 0] += ca
            A[oi[ro], ri[rc], 1] += cb
            cnt[oi[ro], ri[rc]] += 1
        A /= np.maximum(cnt, 1)[:, :, None, None, None]
        f = f1_from_cm(A.sum(1))                       # [R,2,5]
        point = (f[:, 0] - f[:, 1]).mean(0)
        b = rng.integers(len(recs_all), size=(2000, len(recs_all)))
        wts = np.stack([np.bincount(bb, minlength=len(recs_all)) for bb in b]).astype(float)
        S = np.einsum("bn,rnxij->brxij", wts, A)
        fb = f1_from_cm(S)
        bd = (fb[:, :, 0] - fb[:, :, 1]).mean(1)
        ci = np.percentile(bd, [2.5, 97.5], axis=0)
        mac = (f[:, 0].mean(-1) - f[:, 1].mean(-1)).mean()
        summ["pooled_perclass_delta15"][pair] = {c: dict(mean=round(float(point[k]), 2),
                                                         subject_ci95=[round(float(ci[0, k]), 2), round(float(ci[1, k]), 2)])
                                                 for k, c in enumerate(ST)} | {"macro": round(float(mac), 2)}
    # 最终表：三行（D3−D4、D3−D2、D3−D1），Δ=15，Macro-F1 与五类差值、可评分人数
    ft = []
    for pair, lbl in [("D3-D4", "cover3 - kmeans3"), ("D3-D2", "cover3 - random3"), ("D3-D1", "cover3 - cover1")]:
        m = summ["pairs"][pair][f"delta_{PRIMARY_DELTA}min"]
        row = dict(comparison=lbl, pair=pair, macro_f1=m["mean"], macro_subject_ci95=m["subject_ci95"],
                   macro_two_level_ci95=m["two_level_ci95"], macro_scorable_subjects=m["scorable_subjects"],
                   mask_median=m["mask_median"], missing_class_rate=m["missing_class_rate"])
        for c in ST:
            pc = summ["perclass_delta15"][pair][c]
            row[c] = pc["mean"]
            row[f"{c}_two_level_ci95"] = pc["two_level_ci95"]
            row[f"{c}_scorable_subjects"] = pc["scorable_subjects"]
        ft.append(row)
    pd.DataFrame(ft).to_csv(out / "final_table.csv", index=False)
    summ["final_table"] = ft
    lc = pd.DataFrame(lab_rows).groupby("arm")[ST].mean().round(1)
    summ["label_counts_mean"] = lc.to_dict(orient="index")
    sel = pd.DataFrame(sel_rows)
    same = sel[sel.arm.isin(["D3", "D4"])].pivot_table(index=["roster", "record"], columns="arm", values="starts", aggfunc="first")
    summ["d3_d4_identical_selection_rate"] = round(float((same.D3 == same.D4).mean()), 3)
    repro = {}
    if not a.records and a.rosters == "1,5,9,13,17,21,26,30":
        for k, v in REPRO.items():
            got = summ["pairs"][k][f"delta_{PRIMARY_DELTA}min"]["mean"]
            repro[k] = dict(now=got, before=v, ok=bool(abs(got - v) <= REPRO_TOL))
    summ["reproduction_check_vs_07"] = repro
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
    if a.records:
        print("PILOT (feasibility only): outputs written; scores are not interpreted", flush=True)
        print(json.dumps(dict(absolute_keys=list(summ["absolute"]), pairs=list(summ["pairs"]),
                              d3_d4_identical_selection_rate=summ["d3_d4_identical_selection_rate"]), indent=1), flush=True)
    else:
        print(json.dumps(summ, indent=1, ensure_ascii=False), flush=True)
    if repro and not all(r["ok"] for r in repro.values()):
        fail(f"reproduction check vs 07 failed: {repro}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
