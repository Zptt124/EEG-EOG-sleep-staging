"""D：选块补强轮出分（C 的 analysis.py，v2 实验二口径：名单与两子队列评估者共同重抽，各臂名单内独立重抽 10 次重复）。

主比较：V(coverage) − kcenter。次要：V − kmeans、V − entropy。解释性：kcenter − R、kmeans − R、entropy − R。
参照：V − R（已发布）。全部为 BiGRU K1、head seed 0。另报各臂绝对分数、N1 精确率/召回率/F1、各阶段 F1。
--seed-check 时只算 V − R 的 head seed 1、2 敏感性。
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ARM_DIRS = {}


def main():
    ap = argparse.ArgumentParser()
    for n in ("c-src", "anchor", "v1-dir", "r2-dir", "entropy-dir", "out"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    ap.add_argument("--seed-check", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(a.c_src))
    from analysis import evaluate
    mem = defaultdict(set)
    for r in csv.DictReader(open(a.anchor, encoding="utf-8-sig")):
        mem[int(r["roster"])].add(r["subject_id"])
    ros = sorted(mem)
    members = [sorted(mem[r]) for r in ros]

    def arm(strat, seed=0):
        if seed:
            d = a.r2_dir / f"bigru_seed{seed}"
        else:
            d = {"coverage": a.v1_dir, "random": a.v1_dir, "kcenter": a.r2_dir / "bigru_seed0",
                 "kmeans": a.r2_dir / "bigru_seed0", "entropy": a.entropy_dir}[strat]
        return np.stack([np.stack([np.load(d / f"{r:02d}_{k:02d}_{strat}_k1_seed{seed}.npz")["counts"]
                                   for k in range(1, 11)]) for r in ros])

    def compare(base, new, seed=0):
        res = evaluate(np.stack([arm(base, seed), arm(new, seed)], axis=2)[:, None], members, paired=False)
        keep = ("mean_pp", "ci95_pp", "decision", "sensitivity_multi_membership_ci95_pp", "leave_one_range_pp",
                "subcohort_effects_pp", "head_means_pp")
        out = {k: res[k] for k in keep}
        out["rosters_positive"] = int(sum(x > 0 for x in res["roster_effects_pp"]))
        return out

    report = {}
    if a.seed_check:
        for s in (1, 2):
            report[f"seed{s}: coverage - random"] = compare("random", "coverage", s)
    else:
        report["primary"] = {"coverage - kcenter": compare("kcenter", "coverage")}
        report["secondary"] = {f"coverage - {b}": compare(b, "coverage") for b in ("kmeans", "entropy")}
        report["explanatory"] = {f"{b} - random": compare("random", b) for b in ("kcenter", "kmeans", "entropy")}
        report["reference"] = {"coverage - random": compare("random", "coverage")}
        arms = {}
        for s in ("coverage", "random", "kcenter", "kmeans", "entropy"):
            c = arm(s).sum(2)                      # roster, draw, 5, 5 (pooled evaluators)
            tp = np.diagonal(c, axis1=-2, axis2=-1).astype(float)
            prec = np.divide(tp, c.sum(-2), out=np.zeros_like(tp), where=c.sum(-2) > 0)
            rec = np.divide(tp, c.sum(-1), out=np.zeros_like(tp), where=c.sum(-1) > 0)
            f1 = np.divide(2 * tp, c.sum(-2) + c.sum(-1), out=np.zeros_like(tp), where=(c.sum(-2) + c.sum(-1)) > 0)
            arms[s] = dict(macro_f1_pp=float(100 * f1.mean(-1).mean()),
                           stage_f1_pp=dict(zip("W N1 N2 N3 REM".split(), (100 * f1.mean((0, 1))).round(2).tolist())),
                           n1_precision_pp=float(100 * prec[..., 1].mean()), n1_recall_pp=float(100 * rec[..., 1].mean()))
        report["arms"] = arms
    a.out.write_text(json.dumps(report, indent=2) + "\n")
    for grp, d in report.items():
        if grp == "arms":
            for s, v in d.items():
                print(f"  {s:9s} MF1 {v['macro_f1_pp']:.2f} | N1 F1 {v['stage_f1_pp']['N1']:.2f} P {v['n1_precision_pp']:.1f} R {v['n1_recall_pp']:.1f} | {v['stage_f1_pp']}")
            continue
        if grp.startswith("seed"):
            d = {grp: d}
            grp = "seed"
        for k, v in d.items():
            print(f"{grp:12s} {k:24s} {v['mean_pp']:+.3f} [{v['ci95_pp'][0]:+.3f}, {v['ci95_pp'][1]:+.3f}] {v['decision']} | "
                  f"membership {np.round(v['sensitivity_multi_membership_ci95_pp'], 3).tolist()} | leave-one "
                  f"{np.round(v['leave_one_range_pp'], 3).tolist()} | subcohorts {np.round(v['subcohort_effects_pp'], 2).tolist()} | "
                  f"rosters>0 {v['rosters_positive']}/26", flush=True)


if __name__ == "__main__":
    main()
