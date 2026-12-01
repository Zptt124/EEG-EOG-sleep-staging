"""D：第二轮整夜锚点 · 功效与零效应模拟（框架版，方差来自历史数据；C 的开发联调方差到后再更新）。

主比较 D 臂 − B 臂：每位独立被试先算每次拟合的五类 Macro-F1，再按 名单 → 训练种子 → 随机重复 等权平均，
最后被试等权。区间用多层配对重抽：被试、名单分别重抽；名单内重抽训练种子（两臂共用编号）；
B 臂在每个 (名单, 种子) 内另外重抽随机选块重复。检出 = 95% 区间下限 > 0。

方差分量（按百分点）从历史“覆盖 − 随机”的逐被试、逐拟合 Macro-F1 估计：
  拟合层平移 σ_fit、拟合×被试残差 σ_res、名单×臂 σ_roster、被试×臂 σ_subject、名单×被试×臂 σ_rs。
模拟时 D 臂带 Δ + 名单/被试/交互效应 + 拟合噪声；B 臂只带拟合噪声（含选块随机性）。
估计量对 Δ 线性，所以只在零效应下模拟一次：功效(Δ) = P(零效应下区间下限 > −Δ)。
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def macro_f1_pp(c):
    tp = np.diagonal(c, axis1=-2, axis2=-1).astype(float)
    den = c.sum(-1) + c.sum(-2)
    return (np.where(den > 0, 200 * tp / np.maximum(den, 1), 0.0)).mean(-1)


def components(treat, ctrl):
    """treat/ctrl: [R, K, N] 逐被试逐拟合 Macro-F1（pp）。返回方差分量（SD，pp）。"""
    R, K, N = treat.shape
    ss_e, df_e, var_f = 0.0, 0, []
    for Y in (treat, ctrl):
        for r in range(R):
            m = Y[r]
            fk = m.mean(1, keepdims=True)
            gi = m.mean(0, keepdims=True)
            e = m - fk - gi + m.mean()
            ss_e += (e ** 2).sum()
            df_e += (K - 1) * (N - 1)
            var_f.append(fk.ravel().var(ddof=1))
    s2_res = ss_e / df_e
    s2_fit = max(0.0, float(np.mean(var_f)) - s2_res / N)
    D = treat.mean(1) - ctrl.mean(1)  # [R, N]
    row, col = D.mean(1), D.mean(0)
    inter = D - row[:, None] - col[None, :] + D.mean()
    s2_int_obs = (inter ** 2).sum() / ((R - 1) * (N - 1))
    s2_rs = max(0.0, s2_int_obs - 2 * s2_res / K)
    s2_roster = max(0.0, row.var(ddof=1) - s2_rs / N - 2 * (s2_fit + s2_res / N) / K)
    s2_subject = max(0.0, col.var(ddof=1) - s2_rs / R - 2 * (s2_fit + s2_res) / (K * R))
    sd = {k: float(np.sqrt(v)) for k, v in dict(fit=s2_fit, res=s2_res, roster=s2_roster,
                                                 subject=s2_subject, roster_subject=s2_rs).items()}
    sd["observed_mean_diff_pp"] = float(D.mean())
    sd["shape_R_K_N"] = [R, K, N]
    return sd


def load_hmc(path):
    z = np.load(path, allow_pickle=False)
    t = macro_f1_pp(z["coverage"])  # [R,K,N]
    c = macro_f1_pp(z["random"])
    return t, c


def load_isruc(path):
    z = np.load(path, allow_pickle=False)
    arms = list(z["arms"])
    main = z["evaluation_roles"] == "main_evaluation"
    f = macro_f1_pp(z["counts"][:, :, :, main])  # [3,R,K,N]
    return f[arms.index("coverage")], f[arms.index("random")]


def simulate(sd, N, R, S, K, sims, boots, rng, scale=1.0):
    """返回零效应下每次模拟的 (主区间下限, 上限, 仅被试区间下限, 上限)。"""
    g = {k: sd[k] * scale for k in ("fit", "res", "roster", "subject", "roster_subject")}
    out = np.empty((sims, 4))
    for m in range(sims):
        yd = (rng.normal(0, g["roster"], (R, 1, 1)) + rng.normal(0, g["subject"], (1, 1, N))
              + rng.normal(0, g["roster_subject"], (R, 1, N)) + rng.normal(0, g["fit"], (R, S, 1))
              + rng.normal(0, g["res"], (R, S, N)))
        yb = rng.normal(0, g["fit"], (R, S, K, 1)) + rng.normal(0, g["res"], (R, S, K, N))
        wi = rng.multinomial(N, np.full(N, 1 / N), size=boots) / N            # [B,N]
        wr = rng.multinomial(R, np.full(R, 1 / R), size=boots) / R            # [B,R]
        ws = rng.multinomial(S, np.full(S, 1 / S), size=(boots, R)) / S       # [B,R,S]
        wk = rng.multinomial(K, np.full(K, 1 / K), size=(boots, R, S)) / K    # [B,R,S,K]
        b_mean = np.einsum("brsk,rski->brsi", wk, yb)                          # [B,R,S,N]
        diff = yd[None] - b_mean                                               # [B,R,S,N]
        per_r = np.einsum("brs,brsi->bri", ws, diff)                           # [B,R,N]
        est = np.einsum("br,bri->bi", wr, per_r)
        est = np.einsum("bi,bi->b", wi, est)
        lo, hi = np.percentile(est, [2.5, 97.5])
        # 仅被试区间：名单、种子、重复固定
        fixed = (yd - yb.mean(2)).mean((0, 1))                                 # [N]
        e2 = wi @ fixed
        lo2, hi2 = np.percentile(e2, [2.5, 97.5])
        out[m] = (lo, hi, lo2, hi2)
    return out


def summarize(res, effects):
    lo, hi, lo2, hi2 = res.T
    power = {f"{d:g}": float(np.mean(lo > -d)) for d in effects}
    return dict(null_false_positive=float(np.mean(lo > 0)),
                null_coverage=float(np.mean((lo <= 0) & (hi >= 0))),
                power=power,
                mde80_pp=float(-np.quantile(lo, 0.2)),
                median_ci_halfwidth_pp=float(np.median((hi - lo) / 2)),
                subject_only=dict(mde80_pp=float(-np.quantile(lo2, 0.2)),
                                  null_coverage=float(np.mean((lo2 <= 0) & (hi2 >= 0))),
                                  median_ci_halfwidth_pp=float(np.median((hi2 - lo2) / 2))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hmc-counts", required=True)
    ap.add_argument("--isruc-counts", required=True)
    ap.add_argument("--n-subjects", default="50,75,100")
    ap.add_argument("--rosters", default="10,26")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--repeats", default="1,3,5")
    ap.add_argument("--scales", default="1.0,1.5")
    ap.add_argument("--effects", default="0,0.5,1,1.5,2")
    ap.add_argument("--sims", type=int, default=300)
    ap.add_argument("--boots", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026120101)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ints = lambda s: [int(x) for x in s.split(",")]
    effects = [float(x) for x in a.effects.split(",")]

    sources = {"hmc_c_confirmation": components(*load_hmc(a.hmc_counts)),
               "isruc_round4": components(*load_isruc(a.isruc_counts))}
    for k, v in sources.items():
        print(k, json.dumps(v), flush=True)

    rows = []
    t0 = time.time()
    for src, sd in sources.items():
        for scale in [float(x) for x in a.scales.split(",")]:
            for N in ints(a.n_subjects):
                for R in ints(a.rosters):
                    for S in ints(a.seeds):
                        for K in ints(a.repeats):
                            rng = np.random.default_rng([a.seed, N, R, S, K, int(scale * 10)])
                            res = simulate(sd, N, R, S, K, a.sims, a.boots, rng, scale)
                            s = summarize(res, effects)
                            row = dict(source=src, variance_scale=scale, n_subjects=N, rosters=R,
                                       train_seeds=S, random_repeats=K, fits_per_roster_B=S * K,
                                       fits_per_roster_D=S, **s)
                            rows.append(row)
                            print(f"{src} x{scale} N={N} R={R} S={S} K={K}: MDE80 {s['mde80_pp']:.2f} pp, "
                                  f"power@1 {s['power']['1']:.2f}, FP {s['null_false_positive']:.3f}, "
                                  f"cov {s['null_coverage']:.3f} ({time.time() - t0:.0f}s)", flush=True)
    res = dict(script_sha256=sha(__file__), inputs=dict(hmc_counts_sha256=sha(a.hmc_counts),
                                                        isruc_counts_sha256=sha(a.isruc_counts)),
               sims=a.sims, boots=a.boots, seed=a.seed, effects_pp=effects, variance_components_sd_pp=sources,
               detection="multilevel 95% CI lower bound > 0", grid=rows,
               caveats=["variance from truth-only retraining (no calibration / pseudo-labels); pseudo-label stage may add variance -> see scale 1.5",
                        "training-seed variance not separable in historical data (repeats mix block draw and fit noise)",
                        "D and B fit noise simulated as independent (seed pairing correlation ignored)",
                        "to be re-estimated with C's development dry run"])
    (out / "power_receipt_draft.json").write_text(json.dumps(res, indent=2) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
