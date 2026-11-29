"""D：选块补强轮的独立复算（不调用 C 的 analysis.py）。只读逐评估者混淆计数，自写重抽：
名单等权；10,000 次；每次共同抽名单（有放回）与两个 8 人子队列内的评估者（各 8 人有放回）；两臂各自在名单内独立抽 10 次重复。
"""
import json, sys
from pathlib import Path
import numpy as np

B = Path.home() / "sleep_project/week4/big"
ROS = [1, 2, 3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 24, 26, 27, 28, 29, 30]
DIRS = {"coverage": B / "cd_context_D_fits/bigru", "random": B / "cd_context_D_fits/bigru",
        "kcenter": B / "cd_context_D_round2/bigru_seed0", "kmeans": B / "cd_context_D_round2/bigru_seed0",
        "entropy": B / "cd_round2_c_entropy/fits"}


def macro(c):
    den = c.sum(-2) + c.sum(-1)
    return np.divide(200 * np.diagonal(c, axis1=-2, axis2=-1), den, out=np.zeros(den.shape), where=den > 0).mean(-1)


def arm(s):
    return np.stack([np.stack([np.load(DIRS[s] / f"{r:02d}_{d:02d}_{s}_k1_seed0.npz")["counts"] for d in range(1, 11)])
                     for r in ROS]).astype(float)                       # r, draw, 16, 5, 5


def contrast(base, new, B_=10000, seed=20261129):
    a0, a1 = arm(base), arm(new)
    point = float((macro(a1.sum(2)) - macro(a0.sum(2))).mean())
    rng = np.random.default_rng(seed)
    n = len(ROS)
    f0 = np.moveaxis(a0, 2, 0).reshape(16, -1)
    f1 = np.moveaxis(a1, 2, 0).reshape(16, -1)
    boot = np.empty(B_)
    for b in range(B_):
        w = np.concatenate([np.bincount(rng.integers(8, size=8), minlength=8) for _ in range(2)]).astype(float)
        s0 = macro((w @ f0).reshape(n, 10, 5, 5))
        s1 = macro((w @ f1).reshape(n, 10, 5, 5))
        rs = rng.integers(n, size=n)
        d0 = rng.integers(10, size=(n, 10))
        d1 = rng.integers(10, size=(n, 10))
        boot[b] = (s1[rs[:, None], d1].mean(1) - s0[rs[:, None], d0].mean(1)).mean()
    return dict(mean_pp=point, ci95_pp=np.percentile(boot, [2.5, 97.5]).tolist())


out = {}
for base, new in [("kcenter", "coverage"), ("kmeans", "coverage"), ("entropy", "coverage"),
                  ("random", "kcenter"), ("random", "kmeans"), ("random", "entropy")]:
    r = contrast(base, new)
    out[f"{new} - {base}"] = r
    print(f"INDEPENDENT {new} - {base}: {r['mean_pp']:+.3f} [{r['ci95_pp'][0]:+.3f}, {r['ci95_pp'][1]:+.3f}]", flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=2) + "\n")
