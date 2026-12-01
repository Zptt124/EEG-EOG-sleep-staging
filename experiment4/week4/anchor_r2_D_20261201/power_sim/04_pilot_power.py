"""D：第二轮正式功效与零效应回执（方差来自 C 的开发联调，108 次拟合）。

主比较 X = D 臂 − B 臂，按 (名单 r, 训练种子 s, 随机重复 k, 被试 i) 展开：X[r,s,k,i] = Y_D[r,s,i] − Y_B[r,s,k,i]（pp）。
平衡随机效应模型（种子、重复在名单内交叉，被试与名单交叉）：
  X = Δ + R_r + N_i + RN_ri + S_rs + K_rk + SK_rsk + SN_rsi + KN_rki + e_rski
用期望均方（EMS）求方差分量；负值先保留再截断为 0。
模拟正式设计：按第 5 页的多层配对重抽（被试、名单分别重抽；名单内重抽种子；A/B 的随机重复按名单共用索引重抽），
检出 = 95% 区间下限 > 0。另做名单重叠情景：名单层和名单×被试层效应由新增被试的成员关系生成（B 的 rosters.csv）。
估计量对 Δ 线性：功效(Δ) = P(零效应下区间下限 > −Δ)。
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd


def fail(msg):
    print(f"ERROR: {msg}", flush=True)
    sys.exit(1)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def pilot_array(path):
    d = pd.read_csv(path)
    d["f1"] = d.macro_f1 * 100
    rosters = sorted(d.roster.unique())
    seeds = sorted(d.seed.unique())
    reps = sorted(d.loc[d.arm == "B", "repeat"].unique())
    subj = sorted(d.subject.unique())
    R, S, K, N = len(rosters), len(seeds), len(reps), len(subj)
    D = d[d.arm == "D"].set_index(["roster", "seed", "subject"]).f1
    B = d[d.arm == "B"].set_index(["roster", "seed", "repeat", "subject"]).f1
    X = np.empty((R, S, K, N))
    for a, r in enumerate(rosters):
        for b, s in enumerate(seeds):
            for c, k in enumerate(reps):
                for e, i in enumerate(subj):
                    X[a, b, c, e] = D.loc[(r, s, i)] - B.loc[(r, s, k, i)]
    return X, dict(rosters=[int(x) for x in rosters], seeds=[int(x) for x in seeds], repeats=[int(x) for x in reps], subjects=subj)


def ems_components(X):
    R, S, K, N = X.shape
    m = X.mean()
    mr = X.mean((1, 2, 3))
    mn = X.mean((0, 1, 2))
    mrn = X.mean((1, 2))
    mrs = X.mean((2, 3))
    mrk = X.mean((1, 3))
    mrsk = X.mean(3)
    mrsn = X.mean(2)
    mrkn = X.mean(1)
    e = {}
    e["R"] = (mr - m)[:, None, None, None]
    e["N"] = (mn - m)[None, None, None, :]
    e["RN"] = (mrn - mr[:, None] - mn[None] + m)[:, None, None, :]
    e["S"] = (mrs - mr[:, None])[:, :, None, None]
    e["K"] = (mrk - mr[:, None])[:, None, :, None]
    e["SK"] = (mrsk - mrs[:, :, None] - mrk[:, None, :] + mr[:, None, None])[..., None]
    e["SN"] = (mrsn - mrs[:, :, None] - mrn[:, None, :] + mr[:, None, None])[:, :, None, :]
    e["KN"] = (mrkn - mrk[:, :, None] - mrn[:, None, :] + mr[:, None, None])[:, None, :, :]
    e["E"] = (X - mrsk[..., None] - mrsn[:, :, None, :] - mrkn[:, None, :, :] + mrs[:, :, None, None]
              + mrk[:, None, :, None] + mrn[:, None, None, :] - mr[:, None, None, None])
    df = dict(R=R - 1, N=N - 1, RN=(R - 1) * (N - 1), S=R * (S - 1), K=R * (K - 1), SK=R * (S - 1) * (K - 1),
              SN=R * (S - 1) * (N - 1), KN=R * (K - 1) * (N - 1), E=R * (S - 1) * (K - 1) * (N - 1))
    ms = {t: float((np.broadcast_to(v, X.shape) ** 2).sum() / df[t]) for t, v in e.items()}
    v = {}
    v["E"] = ms["E"]
    v["KN"] = (ms["KN"] - ms["E"]) / S
    v["SN"] = (ms["SN"] - ms["E"]) / K
    v["SK"] = (ms["SK"] - ms["E"]) / N
    v["K"] = (ms["K"] - ms["E"] - S * v["KN"] - N * v["SK"]) / (S * N)
    v["S"] = (ms["S"] - ms["E"] - K * v["SN"] - N * v["SK"]) / (K * N)
    v["RN"] = (ms["RN"] - ms["E"] - S * v["KN"] - K * v["SN"]) / (S * K)
    v["N"] = (ms["N"] - ms["RN"]) / (R * S * K)
    v["R"] = (ms["R"] - ms["E"] - S * v["KN"] - K * v["SN"] - N * v["SK"] - S * N * v["K"] - K * N * v["S"]
              - S * K * v["RN"]) / (S * K * N)
    raw = dict(v)
    sd = {t: float(np.sqrt(max(0.0, x))) for t, x in v.items()}
    return sd, raw, ms


def membership(path, R):
    r = pd.read_csv(path)
    rosters = sorted(r.roster.unique())[:R]
    people = sorted(r.subject_id.unique())
    M = np.zeros((len(rosters), len(people)))
    for a, ro in enumerate(rosters):
        for p in r.loc[r.roster == ro, "subject_id"]:
            M[a, people.index(p)] = 1
    return M / np.sqrt(M.sum(1, keepdims=True)), M   # 每行方差为 1；另返回 0/1 成员矩阵


def simulate(sd, R, S, K, N, sims, boots, rng, scale, M=None, M01=None):
    """返回每次模拟的 [名单独立重抽区间下限, 上限, 按新增被试重抽（多重归属）区间下限, 上限]。"""
    g = {t: sd[t] * scale for t in sd}
    out = np.full((sims, 4), np.nan)
    for m in range(sims):
        if M is None:
            ur = rng.normal(0, g["R"], R)
            wrn = rng.normal(0, g["RN"], (R, N))
        else:   # 名单效应由新增被试的成员效应合成，重叠名单相关
            ur = M @ rng.normal(0, g["R"], M.shape[1])
            wrn = M @ rng.normal(0, g["RN"], (M.shape[1], N))
        X = (ur[:, None, None, None] + rng.normal(0, g["N"], N)[None, None, None, :] + wrn[:, None, None, :]
             + rng.normal(0, g["S"], (R, S, 1, 1)) + rng.normal(0, g["K"], (R, 1, K, 1))
             + rng.normal(0, g["SK"], (R, S, K, 1)) + rng.normal(0, g["SN"], (R, S, 1, N))
             + rng.normal(0, g["KN"], (R, 1, K, N)) + rng.normal(0, g["E"], (R, S, K, N)))
        wi = rng.multinomial(N, np.full(N, 1 / N), size=boots) / N
        wr = rng.multinomial(R, np.full(R, 1 / R), size=boots) / R
        ws = rng.multinomial(S, np.full(S, 1 / S), size=(boots, R)) / S
        wk = rng.multinomial(K, np.full(K, 1 / K), size=(boots, R)) / K
        t = np.einsum("brk,rski->brsi", wk, X)
        t = np.einsum("brs,brsi->bri", ws, t)
        t = np.einsum("br,bri->bi", wr, t)
        est = np.einsum("bi,bi->b", wi, t)
        out[m, :2] = np.percentile(est, [2.5, 97.5])
        if M01 is not None:
            # 多重归属：重抽新增被试，名单权重 = 其成员权重之和（与 ISRUC 签出协议的敏感性区间同思路）
            P = M01.shape[1]
            wp = rng.multinomial(P, np.full(P, 1 / P), size=boots) / P
            wr2 = wp @ M01.T
            wr2 = wr2 / wr2.sum(1, keepdims=True)
            t2 = np.einsum("brk,rski->brsi", wk, X)
            t2 = np.einsum("brs,brsi->bri", ws, t2)
            t2 = np.einsum("br,bri->bi", wr2, t2)
            est2 = np.einsum("bi,bi->b", wi, t2)
            out[m, 2:] = np.percentile(est2, [2.5, 97.5])
    return out


def fits_per_roster(S, K, qm):
    base = 2 * S * K + 3 * S          # A、B 各 S×K；C、D、E 各 S
    return base + (S * K + S if qm else 0)   # 量匹配：B、D 两臂按匹配接纳量重训


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pilot", required=True)
    ap.add_argument("--rosters-file", required=True)
    ap.add_argument("--fits", required=True)
    ap.add_argument("--n-subjects", default="101,98")
    ap.add_argument("--rosters", default="13,26")
    ap.add_argument("--seeds", default="3,5,10,20")
    ap.add_argument("--repeats", default="3,5,10,20")
    ap.add_argument("--scales", default="1.0,1.5")
    ap.add_argument("--effects", default="0,0.5,1,1.5,2")
    ap.add_argument("--sims", type=int, default=200)
    ap.add_argument("--boots", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026120111)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ints = lambda s: [int(x) for x in s.split(",")]
    effects = [float(x) for x in a.effects.split(",")]

    X, keys = pilot_array(a.pilot)
    sd, raw, ms = ems_components(X)
    obs = dict(point_D_minus_B_pp=float(X.mean()), shape_R_S_K_N=list(X.shape))
    print("pilot", json.dumps(obs), flush=True)
    print("variance components SD pp", json.dumps({k: round(v, 3) for k, v in sd.items()}), flush=True)
    print("raw (pre-truncation) var pp2", json.dumps({k: round(v, 3) for k, v in raw.items()}), flush=True)
    fit_s = pd.read_csv(a.fits).seconds
    steady = float(fit_s[fit_s < 5].median())

    rows, t0 = [], time.time()
    for scale in [float(x) for x in a.scales.split(",")]:
        for overlap in (False, True):
            for N in ints(a.n_subjects):
                for R in ints(a.rosters):
                    Mn, M01 = membership(a.rosters_file, R)
                    for S in ints(a.seeds):
                        for K in ints(a.repeats):
                            rng = np.random.default_rng([a.seed, N, R, S, K, int(scale * 10), int(overlap)])
                            ci = simulate(sd, R, S, K, N, a.sims, a.boots, rng, scale,
                                          Mn if overlap else None, M01)
                            lo, hi, lo2, hi2 = ci.T
                            row = dict(variance_scale=scale, roster_overlap=overlap, n_subjects=N, rosters=R,
                                       train_seeds=S, random_repeats=K,
                                       fits=R * fits_per_roster(S, K, False), fits_with_qm=R * fits_per_roster(S, K, True),
                                       null_false_positive=float(np.mean(lo > 0)),
                                       null_coverage=float(np.mean((lo <= 0) & (hi >= 0))),
                                       mde80_pp=float(-np.quantile(lo, 0.2)),
                                       median_ci_halfwidth_pp=float(np.median((hi - lo) / 2)),
                                       power={f"{d:g}": float(np.mean(lo > -d)) for d in effects},
                                       multi_membership=dict(
                                           null_false_positive=float(np.mean(lo2 > 0)),
                                           null_coverage=float(np.mean((lo2 <= 0) & (hi2 >= 0))),
                                           mde80_pp=float(-np.quantile(lo2, 0.2)),
                                           power={f"{d:g}": float(np.mean(lo2 > -d)) for d in effects}))
                            rows.append(row)
                            print(f"x{scale} overlap={overlap} N={N} R={R} S={S} K={K} fits={row['fits']}: "
                                  f"MDE80 {row['mde80_pp']:.2f}, halfw {row['median_ci_halfwidth_pp']:.2f}, "
                                  f"p@1 {row['power']['1']:.2f}, FP {row['null_false_positive']:.3f}, "
                                  f"cov {row['null_coverage']:.3f} | MM: MDE80 {row['multi_membership']['mde80_pp']:.2f}, "
                                  f"p@1 {row['multi_membership']['power']['1']:.2f}, cov {row['multi_membership']['null_coverage']:.3f} "
                                  f"({time.time() - t0:.0f}s)", flush=True)
    res = dict(stage="formal power receipt candidate (variance from C development pilot)",
               script_sha256=sha(__file__), pilot_subject_counts_sha256=sha(a.pilot), pilot_fits_sha256=sha(a.fits),
               b_rosters_sha256=sha(a.rosters_file), pilot_keys=keys, pilot_observed=obs,
               variance_components_sd_pp=sd, variance_components_raw_pp2=raw, mean_squares=ms,
               steady_fit_seconds_median=steady, sims=a.sims, boots=a.boots, seed=a.seed, effects_pp=effects,
               detection="multilevel paired 95% CI lower bound > 0 (subjects, rosters, seeds within roster, A/B repeats per roster)",
               grid=rows,
               caveats=["components from 4 rosters x 3 seeds x 3 repeats x 16 Sleep-EDF dev subjects; HMC subject-level spread may differ",
                        "pilot training settings (AdamW 1e-3, 300 updates) assumed unchanged in the formal run",
                        "overlap scenario models only the 8 new subjects per roster; start-person overlap not modelled"])
    (out / "power_receipt_pilot.json").write_text(json.dumps(res, indent=2) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
