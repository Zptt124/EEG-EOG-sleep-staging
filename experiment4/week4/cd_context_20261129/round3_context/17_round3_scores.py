"""D：第三轮出分。① C 锁定的 analysis.py（v2 实验二口径）；② D 独立重抽实现（不调用 analysis.py）。
臂：新 V（ctxcoverage，D 拟合）、三段 k-center（ctxkcenter，C 计数）、原 V（coverage）、混合随机 R（random）。全部 BiGRU K1 seed 0。
"""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

H = Path.home() / "sleep_project/week4/big"
ROS = [1, 2, 3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 26, 27, 28, 29, 30]
sys.path.insert(0, "c_src/experiment3/context_readout_20261129")
from analysis import evaluate


def fits(d, s):
    return np.stack([np.stack([np.load(d / f"{r:02d}_{k:02d}_{s}_k1_seed0.npz")["counts"] for k in range(1, 11)]) for r in ROS])


C = np.load(H / "cd_round3_c_ctxkcenter/C_round3_ctxkcenter_counts_seed0.npz")
order = [list(C["rosters"]).index(r) for r in ROS]
ARMS = {"ctxcoverage": fits(H / "cd_context_D_round3/bigru_seed0", "ctxcoverage"),
        "ctxkcenter": C["counts"][order],
        "coverage": fits(H / "cd_context_D_fits/bigru", "coverage"),
        "random": fits(H / "cd_context_D_fits/bigru", "random")}
mem = defaultdict(set)
for r in csv.DictReader(open("c_src/experiment3/context_readout_20261129/anchor_blocks.csv", encoding="utf-8-sig")):
    mem[int(r["roster"])].add(r["subject_id"])
members = [sorted(mem[r]) for r in ROS]


def macro(c):
    den = c.sum(-2) + c.sum(-1)
    return np.divide(200 * np.diagonal(c, axis1=-2, axis2=-1), den, out=np.zeros(den.shape), where=den > 0).mean(-1)


def independent(base, new, B=10000, seed=20261129):
    a0, a1 = ARMS[base].astype(float), ARMS[new].astype(float)
    point = float((macro(a1.sum(2)) - macro(a0.sum(2))).mean())
    rng = np.random.default_rng(seed); n = len(ROS)
    f0, f1 = np.moveaxis(a0, 2, 0).reshape(16, -1), np.moveaxis(a1, 2, 0).reshape(16, -1)
    bs = np.empty(B)
    for b in range(B):
        w = np.concatenate([np.bincount(rng.integers(8, size=8), minlength=8) for _ in range(2)]).astype(float)
        s0, s1 = macro((w @ f0).reshape(n, 10, 5, 5)), macro((w @ f1).reshape(n, 10, 5, 5))
        rs = rng.integers(n, size=n)
        bs[b] = (s1[rs[:, None], rng.integers(10, size=(n, 10))].mean(1) - s0[rs[:, None], rng.integers(10, size=(n, 10))].mean(1)).mean()
    return dict(mean_pp=point, ci95_pp=np.percentile(bs, [2.5, 97.5]).tolist())


out = {}
for layer, base, new in [("primary", "ctxkcenter", "ctxcoverage"), ("secondary", "coverage", "ctxcoverage"),
                         ("reference", "random", "ctxcoverage"), ("reference", "random", "ctxkcenter"), ("reference", "random", "coverage")]:
    res = evaluate(np.stack([ARMS[base], ARMS[new]], axis=2)[:, None], members, paired=False)
    ind = independent(base, new)
    key = f"{new} - {base}"
    out[key] = dict(layer=layer, analysis_py={k: res[k] for k in ("mean_pp", "ci95_pp", "decision", "sensitivity_multi_membership_ci95_pp", "leave_one_range_pp", "subcohort_effects_pp")},
                    rosters_positive=int(sum(x > 0 for x in res["roster_effects_pp"])), independent=ind)
    print(f"{layer:10s} {key:26s} analysis.py {res['mean_pp']:+.3f} [{res['ci95_pp'][0]:+.3f}, {res['ci95_pp'][1]:+.3f}] {res['decision']:28s} | independent {ind['mean_pp']:+.3f} [{ind['ci95_pp'][0]:+.3f}, {ind['ci95_pp'][1]:+.3f}]", flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
