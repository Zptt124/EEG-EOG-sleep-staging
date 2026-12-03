"""D：第二轮整夜锚点 · 独立复算（开发联调与正式 HMC 评分通用）。

真值由 D 从原始数据取（Sleep-EDF 预处理 NPZ 或 HMC 分期 EDF），不用 C 的索引表；
由逐段预测重建每个模型、每位被试的 5×5 计数与五类 Macro-F1，并与 C 的 subject_counts.csv 逐项比对；
D 自己实现多层配对重抽（被试、名单；名单内种子；A/B 随机重复按名单共用索引），另用 C 的 bootstrap 函数
跑 D 重建的分数以核对公布区间；输出 1.75 倍名单重叠敏感性区间、逐新增被试剔除名单的差值范围、排除被试敏感性。
"""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CONTRASTS = {"D-B": dict(D=1, B=-1), "C-A": dict(C=1, A=-1), "B-A": dict(B=1, A=-1), "D-C": dict(D=1, C=-1),
             "(D-C)-(B-A)": dict(D=1, C=-1, B=-1, A=1), "E-B": dict(E=1, B=-1), "E-D": dict(E=1, D=-1),
             "matched_D-matched_B": dict(matched_D=1, matched_B=-1)}


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def macro_f1_pp(c):
    tp = np.diagonal(c, axis1=-2, axis2=-1).astype(float)
    den = c.sum(-1) + c.sum(-2)
    return (np.where(den > 0, 200 * tp / np.maximum(den, 1), 0.0)).mean(-1)


def truth_sleepedf(records, epochs, root):
    y = np.full(len(records), -9, np.int64)
    for rec in np.unique(records):
        z = np.load(Path(root) / f"{rec}.npz", allow_pickle=False)
        pos = pd.Series(np.arange(len(z["epoch_index"])), index=z["epoch_index"])
        m = records == rec
        if not np.isin(epochs[m], pos.index).all():
            fail(f"{rec}: prediction epochs missing from truth file")
        y[m] = z["labels"][pos.loc[epochs[m]].values]
    return y, np.array([r[:5] for r in records])


def truth_hmc(records, epochs, truth_npz):
    z = np.load(truth_npz, allow_pickle=False)
    y = np.full(len(records), -9, np.int64)
    for rec in np.unique(records):
        m = records == rec
        lab = z[rec]
        if epochs[m].max() >= len(lab):
            fail(f"{rec}: epoch beyond truth array")
        y[m] = lab[epochs[m]]
    return y, records.copy()


def own_bootstrap(Y, fixed, reps, seed, chunk=50):
    """Y[arm]: [R,S,K,N]（固定块臂 K=1）。每个抽中的名单位置各自重抽种子、A/B 随机重复（与第 5 页一致）；
    各臂共用同一组索引。返回每臂重抽估计 [reps]。"""
    any_arm = next(iter(Y.values()))
    R, S, _, N = any_arm.shape
    K = max(v.shape[2] for v in Y.values())
    rng = np.random.default_rng(seed)
    est = {a: np.empty(reps) for a in Y}
    for b0 in range(0, reps, chunk):
        b = min(chunk, reps - b0)
        rs = rng.integers(R, size=(b, R))
        ss = rng.integers(S, size=(b, R, S))
        kk = rng.integers(K, size=(b, R, K))
        ii = rng.integers(N, size=(b, N))
        for a, v in Y.items():
            if a in fixed:
                t = v[rs[:, :, None], ss, 0].mean((1, 2))                              # [b,N]
            else:
                t = v[rs[:, :, None, None], ss[:, :, :, None], kk[:, :, None, :]].mean((1, 2, 3))
            est[a][b0:b0 + b] = np.take_along_axis(t, ii, axis=1).mean(1)
    return est


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--centers", default=None, help="formal format: centers.csv; --predictions is then the roster npz dir")
    ap.add_argument("--truth-kind", choices=["sleepedf", "hmc"], required=True)
    ap.add_argument("--truth", required=True, help="Sleep-EDF NPZ dir or D's HMC truth npz")
    ap.add_argument("--mask", default=None, help="HMC cohort csv with [start_epoch, stop_epoch) windows")
    ap.add_argument("--c-subject-counts", default=None)
    ap.add_argument("--c-receipt", default=None)
    ap.add_argument("--c-finalize", default=None, help="C's finalize script, for replaying C's bootstrap on D scores")
    ap.add_argument("--c-boot-seed", type=int, default=2026120102)
    ap.add_argument("--rosters-file", default=None)
    ap.add_argument("--exclude", default="", help="comma-separated subjects for sensitivity analysis")
    ap.add_argument("--widen", type=float, default=1.75)
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=2026120121)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = dict(inputs=dict(predictions_sha256=sha(a.predictions) if Path(a.predictions).is_file() else "per-roster files",
                           fits_sha256=sha(a.fits), script_sha256=sha(__file__)))

    if a.centers:   # 正式格式：评分中心单独存放，预测按名单分文件
        cen = pd.read_csv(a.centers)
        records, epochs = cen.record_id.astype(str).values, cen.epoch.astype(np.int64).values
        res["inputs"]["centers_sha256"] = sha(a.centers)
        cache = {}

        def pred(row):
            f = Path(a.predictions) / row.file
            if f not in cache:
                cache.clear()
                cache[f] = np.load(f, allow_pickle=False)
            return cache[f][row.model]
    else:
        P = np.load(a.predictions, allow_pickle=False)
        records, epochs = P["record"].astype(str), P["epoch"].astype(np.int64)

        def pred(row):
            key = Path(row.model).stem
            if key not in P.files:
                fail(f"prediction array {key} missing")
            return P[key]
    if pd.MultiIndex.from_arrays([records, epochs]).duplicated().any():
        fail("duplicate (record, epoch) keys in predictions")
    if a.truth_kind == "sleepedf":
        y, subj = truth_sleepedf(records, epochs, a.truth)
    else:
        y, subj = truth_hmc(records, epochs, a.truth)
        res["inputs"]["hmc_truth_sha256"] = sha(a.truth)
    if a.mask:
        mk = pd.read_csv(a.mask).set_index("record_id")
        exp = set()
        for rec, r in mk.iterrows():
            exp.update((rec, e) for e in range(int(r.start_epoch), int(r.stop_epoch)))
        got = set(zip(records, epochs))
        res["mask_check"] = dict(expected=len(exp), predicted=len(got), identical=exp == got,
                                 missing=len(exp - got), extra=len(got - exp))
        print("mask check:", res["mask_check"], flush=True)
        if exp != got:
            fail("prediction centres differ from D's scoring mask")
    if (y < 0).any() or (y > 4).any():
        fail(f"{int(((y < 0) | (y > 4)).sum())} prediction centres without a valid 0..4 truth")
    subjects = np.array(sorted(np.unique(subj)))
    s_pos = np.searchsorted(subjects, subj)
    print(f"centres {len(y)}, subjects {len(subjects)}", flush=True)

    fits = pd.read_csv(a.fits)
    arms = sorted(fits.arm.unique())
    rosters, seeds = sorted(fits.roster.unique()), sorted(fits.seed.unique())
    rep_arms = sorted(fits.loc[fits.repeat >= 0, "arm"].unique())
    fixed = [x for x in arms if x not in rep_arms]
    reps = sorted(fits.loc[fits.repeat >= 0, "repeat"].unique())
    Y = {x: np.full((len(rosters), len(seeds), len(reps) if x in rep_arms else 1, len(subjects)), np.nan) for x in arms}
    counts_rows = []
    for f in fits.sort_values("file" if "file" in fits else "roster").itertuples():
        key = Path(f.model).stem
        p = pred(f).astype(np.int64)
        if p.shape != y.shape or p.min() < 0 or p.max() > 4:
            fail(f"{key}: bad prediction array")
        c = np.zeros((len(subjects), 5, 5), np.int64)
        np.add.at(c, (s_pos, y, p), 1)
        k = reps.index(f.repeat) if f.arm in rep_arms else 0
        Y[f.arm][rosters.index(f.roster), seeds.index(f.seed), k] = macro_f1_pp(c)
        if a.c_subject_counts:
            for i, s in enumerate(subjects):
                counts_rows.append((f.roster, f.arm, f.repeat, f.seed, s, c[i].tolist()))
    if any(np.isnan(v).any() for v in Y.values()):
        fail("incomplete roster x seed x repeat x subject grid")
    res["grid"] = dict(arms=arms, rosters=[int(x) for x in rosters], seeds=[int(x) for x in seeds],
                       repeats=[int(x) for x in reps], subjects=len(subjects), models=len(fits))

    if a.c_subject_counts:
        cc = pd.read_csv(a.c_subject_counts)
        cc["subject"] = cc.subject.astype(str)
        d = pd.DataFrame(counts_rows, columns=["roster", "arm", "repeat", "seed", "subject", "counts_D"])
        m = d.merge(cc, on=["roster", "arm", "repeat", "seed", "subject"], how="outer", indicator=True)
        same = (m._merge == "both") & m.apply(lambda r: r._merge == "both" and json.loads(r.counts) == r.counts_D, axis=1)
        res["c_subject_counts_check"] = dict(rows_D=len(d), rows_C=len(cc), identical=int(same.sum()),
                                             mismatched=int((~same).sum()))
        print("C subject counts check:", res["c_subject_counts_check"], flush=True)

    def analyse(Ysub, label):
        est = own_bootstrap(Ysub, fixed, a.reps, a.seed)
        per_subject = {x: v.mean((0, 1, 2)) for x, v in Ysub.items()}
        r = dict(n_subjects=int(next(iter(Ysub.values())).shape[3]),
                 absolute_macro_f1_pct={x: float(v.mean()) for x, v in Ysub.items()}, contrasts={})
        for name, w in CONTRASTS.items():
            if not all(x in Ysub for x in w):
                continue
            diff = sum(w[x] * est[x] for x in w)
            point = float(sum(w[x] * per_subject[x] for x in w).mean())
            lo, hi = np.quantile(diff, [0.025, 0.975])
            c, h = (lo + hi) / 2, (hi - lo) / 2
            r["contrasts"][name] = dict(point_pp=point, D_multilayer_95_pp=[float(lo), float(hi)],
                                        overlap_widened_95_pp=[float(c - a.widen * h), float(c + a.widen * h)])
        print(label, json.dumps({k: v for k, v in r["contrasts"].get("D-B", {}).items()}), flush=True)
        return r

    pd.DataFrame({x: v.mean((0, 1, 2)) for x, v in Y.items()}, index=subjects).rename_axis("record_id").to_csv(out / "D_subject_scores.csv")
    res["main"] = analyse(Y, "main D-B:")
    if a.exclude:
        ex = [s for s in a.exclude.split(",") if s]
        keep = ~np.isin(subjects, ex)
        res["sensitivity_excluding"] = dict(excluded=ex, **analyse({x: v[..., keep] for x, v in Y.items()}, "sensitivity D-B:"))

    if a.c_finalize:
        # 只抽出 C 的 bootstrap 函数原文执行（C 的模块顶部依赖其本机路径）
        import ast
        src = Path(a.c_finalize).read_text()
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "bootstrap")
        ns = {"np": np}
        exec(compile(ast.Module(body=[fn], type_ignores=[]), a.c_finalize, "exec"), ns)
        res["inputs"]["c_finalize_sha256"] = sha(a.c_finalize)
        Yc = {x: (v if x in rep_arms else v[:, :, :1]) for x, v in Y.items()}
        import inspect
        params = list(inspect.signature(ns["bootstrap"]).parameters)
        if params[1] == "seed":     # 正式版：bootstrap(design, seed, n_boot)，被试用多项式权重
            est_c, people = ns["bootstrap"](Yc, a.c_boot_seed, a.reps)
        else:                       # 联调版：bootstrap(by_arm, rng, n)，被试用索引
            est_c, people = ns["bootstrap"](Yc, np.random.default_rng(a.c_boot_seed), a.reps)
        mbs = {x: v.mean(axis=(0, 1, 2)) for x, v in Yc.items()}
        rep = {}
        for name, w in CONTRASTS.items():
            if all(x in Yc for x in w):
                diff = sum(w[x] * est_c[x] for x in w)
                ps = sum(w[x] * mbs[x] for x in w)
                rep[name] = dict(point_pp=float(ps.mean()), multilayer_95_pp=np.quantile(diff, [0.025, 0.975]).tolist(),
                                 subject_only_95_pp=np.quantile((people @ ps) if people.dtype.kind == "f" else ps[people].mean(1),
                                                                [0.025, 0.975]).tolist())
        res["C_bootstrap_on_D_scores"] = rep
        if a.c_receipt:
            pub = json.loads(Path(a.c_receipt).read_text())
            pub = pub.get("comparisons") or pub["primary_cohort"]["comparisons"]
            alias = {"interaction": "(D-C)-(B-A)"}
            pub = {alias.get(k, k): dict(point_pp=v.get("point_pp", v.get("delta_pp")),
                                         multilayer_95_pp=v["multilayer_95_pp"],
                                         subject_only_95_pp=v.get("subject_only_95_pp", v.get("subjects_only_95_pp")))
                   for k, v in pub.items()}
            res["C_published_match"] = {k: dict(point=abs(rep[k]["point_pp"] - pub[k]["point_pp"]) < 1e-9,
                                                multilayer=np.allclose(rep[k]["multilayer_95_pp"], pub[k]["multilayer_95_pp"], atol=1e-9),
                                                subject_only=np.allclose(rep[k]["subject_only_95_pp"], pub[k]["subject_only_95_pp"], atol=1e-9))
                                        for k in pub if k in rep}
            print("C published match:", json.dumps(res["C_published_match"]), flush=True)

    if a.rosters_file:
        ro = pd.read_csv(a.rosters_file)
        ro = ro[ro.roster.isin(rosters)]
        dB = (Y["D"][:, :, 0] - Y["B"].mean(2))          # [R,S,N]
        per_r = dB.mean((1, 2))
        loo = {}
        for p in sorted(ro.subject_id.unique()):
            drop = set(ro.loc[ro.subject_id == p, "roster"])
            keep = [i for i, r in enumerate(rosters) if r not in drop]
            if keep:
                loo[p] = dict(rosters_dropped=len(drop), D_minus_B_pp=float(per_r[keep].mean()))
        v = [x["D_minus_B_pp"] for x in loo.values()]
        res["leave_one_new_subject_out"] = dict(range_pp=[min(v), max(v)] if v else None, by_subject=loo)
        print("leave-one-new-subject-out D-B range:", res["leave_one_new_subject_out"]["range_pp"], flush=True)

    (out / "D_recompute.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
