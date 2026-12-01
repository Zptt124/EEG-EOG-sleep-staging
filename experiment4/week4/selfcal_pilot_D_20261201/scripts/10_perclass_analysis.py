"""D：1×30 vs 3×10 的补充分析（探索性）。读取 09_budget_perclass.py 的分进程输出。
加权：先在每个“被试 × 名单”组合内对方案（D0 候选 / D2 样本）取平均，再让组合等权（与 Codex 的口径一致）。
输出：五类 F1（各臂、自身标注段外、Δ=0）；整类漏标率；D2 抽样的 Monte Carlo 误差；
同晚配对分析：同一晚、同一名单内，某类“标到 ≥1 段”与“0 段”的方案，块外该类 F1 增益（校准后 − 校准前）之差。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ST = ["W", "N1", "N2", "N3", "REM"]
out = Path(sys.argv[1])
parts = [Path(p) for p in sys.argv[2:]]
out.mkdir(parents=True, exist_ok=True)
sc = pd.concat([pd.read_csv(p / "scheme_perclass.csv") for p in parts], ignore_index=True)
smp = pd.concat([pd.read_csv(p / "d2_samples.csv") for p in parts], ignore_index=True)
ab = pd.concat([pd.read_csv(p / "absolute.csv") for p in parts], ignore_index=True)
sc.to_csv(out / "scheme_perclass.csv", index=False)
smp.to_csv(out / "d2_samples.csv", index=False)
rng = np.random.default_rng(2026120171)


def boot(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    b = rng.integers(len(v), size=(10000, len(v)))
    return [round(float(x), 2) for x in np.percentile(v[b].mean(1), [2.5, 97.5])]


res = {}
# 0) 核对：与原 07 结果一致
prev = json.loads((out.parent / "out_budget" / "summary.json").read_text())["absolute"]
combo = sc.groupby(["roster", "record", "arm"]).macro_after.mean().unstack()
now = combo.groupby("record").mean().mean()
res["check_vs_07"] = {a: dict(now=round(float(now[a]), 2), before=prev[a]["after"]) for a in ["D0", "D1", "D2", "D3"]}

# 1) 五类 F1（组合等权）
cols_a = [f"f1_{c}_after" for c in ST]
cols_b = [f"f1_{c}_before" for c in ST]
g = sc.groupby(["roster", "record", "arm"])[cols_a + cols_b + ["macro_after"]].mean().reset_index()
tab = g.groupby("arm")[cols_a + ["macro_after"]].mean().round(2)
res["per_class_f1_after"] = {a: {c: float(tab.loc[a, f"f1_{c}_after"]) for c in ST} | {"macro": float(tab.loc[a, "macro_after"])} for a in tab.index}
tabb = g.groupby("arm")[cols_b].mean().round(2)
res["per_class_f1_before_same_mask"] = {a: {c: float(tabb.loc[a, f"f1_{c}_before"]) for c in ST} for a in tabb.index}
# 臂间逐类差值（按被试平均后重抽被试；各臂在自身标注段外评分）
subj = g.groupby(["record", "arm"])[cols_a].mean()
diffs = {}
for x, y in [("D3", "D1"), ("D2", "D0"), ("D3", "D2"), ("D1", "D0")]:
    diffs[f"{x}-{y}"] = {c: dict(mean=round(float((subj.xs(x, level="arm")[f"f1_{c}_after"] - subj.xs(y, level="arm")[f"f1_{c}_after"]).mean()), 2),
                                 ci95=boot(subj.xs(x, level="arm")[f"f1_{c}_after"] - subj.xs(y, level="arm")[f"f1_{c}_after"]))
                         for c in ST}
res["per_class_diff_own_masks"] = diffs

# 2) 整类漏标率（组合等权）
z = sc.assign(**{f"zero_{c}": (sc[f"n_{c}"] == 0).astype(float) for c in ST},
              n_stages=(sc[[f"n_{c}" for c in ST]] > 0).sum(1), le2=((sc[[f"n_{c}" for c in ST]] > 0).sum(1) <= 2).astype(float))
zg = z.groupby(["roster", "record", "arm"])[[f"zero_{c}" for c in ST] + ["n_stages", "le2"]].mean().groupby("arm").mean()
res["zero_label_rate_pct"] = {a: {c: round(100 * float(zg.loc[a, f"zero_{c}"]), 1) for c in ST}
                              | {"mean_stages": round(float(zg.loc[a, "n_stages"]), 2), "le2_stages_pct": round(100 * float(zg.loc[a, "le2"]), 1)}
                              for a in zg.index}

# 3) D2 抽样的 Monte Carlo 误差
mc = {}
for col in ["d2_minus_d0", "d3_minus_d2"]:
    s = smp.groupby(["roster", "record"])[col].agg(["mean", "var", "count"])
    per_combo_se = np.sqrt(s["var"] / s["count"])
    grand_se = float(np.sqrt((s["var"] / s["count"]).sum()) / len(s))
    mc[col] = dict(samples_per_combo=int(s["count"].median()), median_combo_mc_se=round(float(per_combo_se.median()), 3),
                   grand_mean_mc_se=round(grand_se, 4))
res["d2_monte_carlo"] = mc

# 4) 同晚配对：某类标到 vs 没标到（只用 D0 候选与 D2 样本，各自在组合内比较）
pair = {}
for arm in ["D0", "D2"]:
    a = sc[sc.arm == arm]
    pair[arm] = {}
    for c in ST:
        gain = a[f"f1_{c}_after"] - a[f"f1_{c}_before"]
        lab = a[f"n_{c}"] > 0
        t = a.assign(gain=gain, lab=lab, sup=a[f"sup_{c}"])
        t = t[t.sup > 0]                                     # 块外确有该类才比较
        d = t.groupby(["roster", "record", "lab"]).gain.mean().unstack()
        d = d.dropna()
        if len(d) == 0:
            continue
        per_subj = (d[True] - d[False]).groupby(level="record").mean()
        pair[arm][c] = dict(combos_with_both=int(len(d)), subjects=int(len(per_subj)),
                            labeled_minus_unlabeled_gain_pp=round(float(per_subj.mean()), 2), ci95=boot(per_subj))
res["same_night_labeled_vs_unlabeled"] = pair
(out / "perclass_summary.json").write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
print(json.dumps(res, indent=1, ensure_ascii=False))
