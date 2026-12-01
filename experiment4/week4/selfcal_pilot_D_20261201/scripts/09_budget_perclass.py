"""D（12-01 晚，补充输出版）：与 07_budget_shape.py 的选块、校准、评分逻辑完全相同，另外保存
  scheme_perclass.csv：每个方案（D0 每个候选、D1、D2 每个样本、D3）在自身标注段之外（Δ=0）的校准前/后五类 F1 与五类标注段数；
  d2_samples.csv：每个 D2 样本在 Δ=15 下对 D0 期望、与 D3 的配对差值（用于 Monte Carlo 误差）。
原说明：同样 60 段标注，1×30 分钟 vs 3×10 分钟（HMC-50 raw，8 份名单，本人校准 v02）。

条件
  D0  1×30 分钟，随机：全部单块候选（60 段，步长 10，完整落在关灯窗口内）的精确期望
  D1  1×30 分钟，原覆盖 cover（起点标准化 + 整体 L2，块外到块内最大余弦的平均，同分取最早）
  D2  3×10 分钟，随机：窗口按段数三等分 [0,T//3)、[T//3,2T//3)、[2T//3,T)，每个时段从完整落在本时段内的
      20 段子块（步长 5）中均匀取一块；每晚每名单抽 M 组（PCG64(SeedSequence([20261201, 7, roster, night_idx]))）
  D3  3×10 分钟，覆盖：全局贪心。每步在尚未选块的时段的候选中，选使“并集覆盖分”最高的子块，随后锁定该时段；
      并集覆盖分 = 并集外各段到并集内最大余弦的平均（与 cover 同一特征与归一化）；同分取最早
候选块只按时间生成（关灯–开灯窗口来自记录事件标记）；本批 HMC-50 窗口内无未评分段，不读分期标签筛选候选。
校准：三块合起来 60 段只校准一次，v02 配置不变（Linear(128,5)、Adam 3e-3、200 步、平滑 0.1、回放权重 1、λ=0.1），
      K1 上下文用原夜真实邻居（逐段隐状态在整夜上预先计算）。
评分
  绝对分：各臂在自己的标注段之外（Δ=0）计算逐人五类 Macro-F1；同掩码的校准前分数一并给出。
  配对差值：两方案的标注段各自前后 Δ 以内都去掉，在共同掩码上比较；主口径 Δ=15 分钟，敏感性 Δ=0、30。
    D3−D1（主比较）、D2−D0、D3−D2、D1−D0（核对）。D2 对 D0：每个 D2 样本与每个 D0 候选配对，先对可评分的 D0
    候选平均，再对 D2 样本平均。D3−D2 对 D2 样本平均。空掩码记为不可评分。
  另报：保留段数、空掩码率、缺类率、可评分人数、只对掩码内实际出现类别求平均的版本、每方案五类标注段数。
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
_spec = importlib.util.spec_from_file_location("v05", HERE / "05_validity.py")
V = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(V)

CALIB = V.CALIB
BLOCK, STEP, SUB, SUBSTEP = 60, 10, 20, 5
DELTAS_MIN = [0, 15, 30]


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def union_cov(z, idx_in, N):
    m = np.ones(N, bool)
    m[idx_in] = False
    return (z[m] @ z[idx_in].T).max(1).mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--replay", required=True)
    ap.add_argument("--w6", required=True)
    ap.add_argument("--engine", required=True)
    ap.add_argument("--rosters", default="1,5,9,13,17,21,26,30")
    ap.add_argument("--records", default="", help="comma list (pilot); empty = all")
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
    recs = sorted({k[:-2] for k in Z.files if k.endswith("_x")})
    if a.records:
        recs = [r for r in recs if r in a.records.split(",")]
    rec_index = {r: i for i, r in enumerate(sorted({k[:-2] for k in Z.files if k.endswith("_x")}))}
    abs_rows, pair_rows, lab_rows, cls_rows, samp_rows = [], [], [], [], []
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
            # 1×30：单块候选（窗口内相对下标）
            singles = [np.arange(s, s + BLOCK) for s in range(0, N - BLOCK + 1, STEP)]
            # 3×10：三个时段的子块候选
            cuts = [0, N // 3, 2 * N // 3, N]
            thirds = [[np.arange(s, s + SUB) for s in range(cuts[t], cuts[t + 1] - SUB + 1, SUBSTEP)] for t in range(3)]
            if min(len(c) for c in thirds) < 1 or len(singles) < 2:
                print(f"skip {rec}: too short", flush=True)
                continue
            own1 = np.ones((len(singles), N), bool)
            for j, bi in enumerate(singles):
                own1[j, bi] = False
            cov1 = np.array([(zs[own1[j]] @ zs[bi].T).max(1).mean() for j, bi in enumerate(singles)])
            j_cov = int(np.argmax(cov1))
            # D3 全局贪心
            chosen, locked = [], set()
            for _ in range(3):
                best = None
                for t in range(3):
                    if t in locked:
                        continue
                    for c in thirds[t]:
                        sc = union_cov(zs, np.concatenate(chosen + [c]), N)
                        if best is None or sc > best[0] + 1e-12:
                            best = (sc, t, c)
                chosen.append(best[2])
                locked.add(best[1])
            d3 = np.sort(np.concatenate(chosen))
            # D2 随机三块
            rng = np.random.default_rng(np.random.SeedSequence([20261201, 7, roster, rec_index[rec]]))
            d2 = [np.sort(np.concatenate([thirds[t][rng.integers(len(thirds[t]))] for t in range(3)])) for _ in range(a.m)]
            schemes = [("D0", bi) for bi in singles] + [("D3", d3)] + [("D2", s) for s in d2]
            first = len(tasks)
            for _, bi in schemes:
                tasks.append((H[bi], torch.tensor(yc[bi])))
            nights[rec] = dict(H=H, y=yc, pred0=pred0, N=N, singles=singles, j_cov=j_cov, d3=d3, d2=d2,
                               first=first, n_schemes=len(schemes))
            for name, bi in [("D1", singles[j_cov]), ("D3", d3)] + [("D2", s) for s in d2]:
                lab_rows.append(dict(roster=roster, record=rec, arm=name, **{s: int((yc[bi] == i).sum()) for i, s in enumerate("W N1 N2 N3 REM".split())}))
            for bi in singles:
                lab_rows.append(dict(roster=roster, record=rec, arm="D0", **{s: int((yc[bi] == i).sum()) for i, s in enumerate("W N1 N2 N3 REM".split())}))
        BH, BY, BM = pad(tasks)
        P = calibrate(W0, BH, BY, BM, rep_h, rep_y, CALIB["lr"], CALIB["alpha"], CALIB["lam"], CALIB["eps"],
                      [CALIB["steps"]])[CALIB["steps"]]
        for rec, nt in nights.items():
            N, Y1 = nt["N"], np.eye(5, dtype=np.float32)[nt["y"]]
            with torch.no_grad():
                pred = torch.einsum("nd,bkd->bnk", nt["H"], P[nt["first"]:nt["first"] + nt["n_schemes"]]).argmax(-1).numpy()
            nS = len(nt["singles"])
            p_d0, p_d3, p_d2 = pred[:nS], pred[nS], pred[nS + 1:]
            p_d1 = p_d0[nt["j_cov"]]
            lab = {"D0": nt["singles"], "D1": [nt["singles"][nt["j_cov"]]], "D3": [nt["d3"]], "D2": nt["d2"]}
            pr = {"D0": p_d0, "D1": p_d1[None], "D3": p_d3[None], "D2": p_d2}
            # 绝对分（Δ=0，各自标注段之外）
            arow = dict(roster=roster, record=rec, N=N)
            for arm in ("D0", "D1", "D2", "D3"):
                M = np.ones((len(lab[arm]), N), bool)
                for i, bi in enumerate(lab[arm]):
                    M[i, bi] = False
                fa, _, _ = V.f1_batch(pr[arm], Y1, M)
                fb, _, _ = V.f1_batch(np.broadcast_to(nt["pred0"], (len(lab[arm]), N)), Y1, M)
                arow[f"{arm}_after"], arow[f"{arm}_before"] = float(fa.mean()), float(fb.mean())
            abs_rows.append(arow)
            ST = "W N1 N2 N3 REM".split()
            for arm in ("D0", "D1", "D2", "D3"):
                for i, bi in enumerate(lab[arm]):
                    m = np.ones(N, bool)
                    m[bi] = False
                    for tag, pp in (("after", pr[arm][i]), ("before", nt["pred0"])):
                        oh = np.eye(5, dtype=np.float32)[pp]
                        cm = np.einsum("n,nc,nd->cd", m.astype(np.float32), Y1, oh)
                        tp = np.diag(cm)
                        den = cm.sum(1) + cm.sum(0)
                        f = np.where(den > 0, 200 * tp / np.maximum(den, 1), 0.0)
                        if tag == "after":
                            row = dict(roster=roster, record=rec, arm=arm, idx=i, macro_after=float(f.mean()),
                                       **{f"f1_{c}_after": float(v) for c, v in zip(ST, f)},
                                       **{f"sup_{c}": float(cm.sum(1)[k]) for k, c in enumerate(ST)},
                                       **{f"n_{c}": int((nt["y"][bi] == k).sum()) for k, c in enumerate(ST)})
                        else:
                            row.update(macro_before=float(f.mean()), **{f"f1_{c}_before": float(v) for c, v in zip(ST, f)})
                    cls_rows.append(row)
            ar = np.arange(N)

            def far(bi, d):
                lo, hi = bi.min(), bi.max()
                m = np.ones(N, bool)
                # 对多块方案逐块排除 ±d
                segs = np.split(bi, np.where(np.diff(bi) > 1)[0] + 1)
                for sg in segs:
                    m &= (ar < sg[0] - d) | (ar > sg[-1] + d)
                return m

            for dmin in DELTAS_MIN:
                d = dmin * 2
                fd0 = np.stack([far(bi, d) for bi in nt["singles"]])
                f1m = fd0[nt["j_cov"]]
                f3m = far(nt["d3"], d)
                fd2 = np.stack([far(s, d) for s in nt["d2"]])

                def pair(pa, ma, pb, mb):
                    M = ma & mb
                    ok = M.sum(1) > 0
                    fa, fap, mia = V.f1_batch(pa, Y1, M)
                    fb, fbp, _ = V.f1_batch(pb, Y1, M)
                    return fa - fb, fap - fbp, M.sum(1), mia, ok

                recs_out = {}
                # D3 − D1
                dd, ddp, ms, mi, ok = pair(p_d3[None], f3m[None], p_d1[None], f1m[None])
                recs_out["D3-D1"] = (dd[ok], ddp[ok], ms, mi[ok], ok)
                # D1 − D0（核对）
                dd, ddp, ms, mi, ok = pair(np.broadcast_to(p_d1, p_d0.shape), np.broadcast_to(f1m, fd0.shape), p_d0, fd0)
                recs_out["D1-D0"] = (dd[ok], ddp[ok], ms, mi[ok], ok)
                # D3 − D2
                dd, ddp, ms, mi, ok = pair(np.broadcast_to(p_d3, p_d2.shape), np.broadcast_to(f3m, fd2.shape), p_d2, fd2)
                recs_out["D3-D2"] = (dd[ok], ddp[ok], ms, mi[ok], ok)
                # D2 − D0：每个 D2 样本对所有 D0 候选
                per_s, per_sp, msz, mis, oks = [], [], [], [], []
                for si in range(len(nt["d2"])):
                    dd, ddp, ms, mi, ok = pair(np.broadcast_to(p_d2[si], p_d0.shape), np.broadcast_to(fd2[si], fd0.shape), p_d0, fd0)
                    if dmin == 15:
                        d32, _, _, _, ok32 = pair(p_d3[None], f3m[None], p_d2[si][None], fd2[si][None])
                        samp_rows.append(dict(roster=roster, record=rec, sample=si,
                                              d2_minus_d0=float(dd[ok].mean()) if ok.any() else np.nan,
                                              d3_minus_d2=float(d32[0]) if ok32[0] else np.nan))
                    if ok.any():
                        per_s.append(dd[ok].mean())
                        per_sp.append(np.nanmean(ddp[ok]))
                    msz.append(np.median(ms))
                    mis.append((mi[ok] > 0).mean() if ok.any() else np.nan)
                    oks.append(ok.mean())
                for key, (dd, ddp, ms, mi, ok) in recs_out.items():
                    pair_rows.append(dict(roster=roster, record=rec, delta_min=dmin, pair=key,
                                          diff=float(dd.mean()) if len(dd) else np.nan,
                                          diff_present=float(np.nanmean(ddp)) if len(ddp) else np.nan,
                                          mask_median=float(np.median(ms)), empty_rate=float(1 - ok.mean()),
                                          missing_class_rate=float((mi > 0).mean()) if len(mi) else np.nan))
                pair_rows.append(dict(roster=roster, record=rec, delta_min=dmin, pair="D2-D0",
                                      diff=float(np.mean(per_s)) if per_s else np.nan,
                                      diff_present=float(np.nanmean(per_sp)) if per_sp else np.nan,
                                      mask_median=float(np.median(msz)), empty_rate=float(1 - np.mean(oks)),
                                      missing_class_rate=float(np.nanmean(mis))))
        print(f"roster {roster}: {len(nights)} nights, {len(tasks)} calibrations, {time.time() - t0:.0f}s", flush=True)

    pd.DataFrame(abs_rows).to_csv(out / "absolute.csv", index=False)
    pr_df = pd.DataFrame(pair_rows)
    pr_df.to_csv(out / "pairs.csv", index=False)
    pd.DataFrame(lab_rows).to_csv(out / "label_counts.csv", index=False)
    pd.DataFrame(cls_rows).to_csv(out / "scheme_perclass.csv", index=False)
    pd.DataFrame(samp_rows).to_csv(out / "d2_samples.csv", index=False)
    rng = np.random.default_rng(2026120161)

    def two_level(df):
        Mx = df.pivot_table(index="roster", columns="record", values="diff")
        A = Mx.values
        R, N = A.shape
        subj = np.nanmean(A, 0)
        b = rng.integers(N, size=(10000, N))
        one = np.percentile(subj[b].mean(1), [2.5, 97.5])
        ir = rng.integers(R, size=(10000, R))
        est = np.array([np.nanmean(A[ir[k]][:, b[k]]) for k in range(10000)])
        two = np.percentile(est, [2.5, 97.5])
        per = np.nanmean(A, 1)
        return dict(mean=round(float(np.nanmean(subj)), 2), subject_ci95=[round(float(x), 2) for x in one],
                    two_level_ci95=[round(float(x), 2) for x in two], subjects_positive=f"{int((subj > 0).sum())}/{N}",
                    per_roster_range=[round(float(per.min()), 2), round(float(per.max()), 2)],
                    rosters_positive=f"{int((per > 0).sum())}/{R}", scorable_subjects=int(np.isfinite(subj).sum()))
    summ = dict(stage="exploratory, HMC-50 raw, 8 rosters", m_random_triples=a.m, absolute={}, pairs={})
    ab = pd.DataFrame(abs_rows).groupby("record").mean(numeric_only=True)
    for arm in ("D0", "D1", "D2", "D3"):
        summ["absolute"][arm] = dict(after=round(float(ab[f"{arm}_after"].mean()), 2), before_same_mask=round(float(ab[f"{arm}_before"].mean()), 2))
    for (pair, dmin), g in pr_df.groupby(["pair", "delta_min"]):
        s = two_level(g)
        s.update(diff_present=round(float(g.groupby("record").diff_present.mean().mean()), 2),
                 mask_median=float(g.mask_median.median()), empty_rate=round(float(g.empty_rate.mean()), 3),
                 missing_class_rate=round(float(g.missing_class_rate.mean()), 3))
        summ["pairs"].setdefault(pair, {})[f"delta_{dmin}min"] = s
    lc = pd.DataFrame(lab_rows).groupby("arm")[["W", "N1", "N2", "N3", "REM"]].mean().round(1)
    summ["label_counts_mean"] = lc.to_dict(orient="index")
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(summ, indent=1, ensure_ascii=False), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
