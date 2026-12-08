"""Render the HMC teacher gate and paired DOD pilot results."""
from pathlib import Path
import json
import numpy as np

OUT = Path(__file__).resolve().parent


def read(name):
    return json.loads((OUT / name).read_text(encoding="utf8"))


def report():
    gate = read("gate.json")
    lines = ["# HMC 多导联蒸馏与 DOD 掉线试验", "",
             "## HMC 教师验收", "",
             "| 模型 | Macro-F1 | N1 F1 | REM F1 |", "|---|---:|---:|---:|"]
    for label, key in (("多导联教师", "teacher"), ("双通道纯监督", "baseline")):
        v = gate[key]
        lines.append(f"| {label} | {v[0]:.2f} | {v[2]:.2f} | {v[5]:.2f} |")
    lines += ["", "HMC 按人划分为 40 人训练、10 人开发。每种模型按开发集平均 Macro-F1 选轮。"]
    if not (OUT / "summary.json").exists():
        lines += ["", "本轮未完成 DOD 评分。"]
        return lines
    rows, summary = read("participants.json"), read("summary.json")
    lines += ["", "## DOD 跨队列测试", "",
              "A 为纯监督，B 为仅掉线增强，C 为仅蒸馏，D 为蒸馏加增强。各臂使用同一模拟掉线位置。所有差值单位为百分点。",
              "", "| 队列 | 场景 | A | B | C | D | D−B [95% CI] | D 较 B 每夜低逾 1 点 |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for cohort in ("all", "dodo", "dodh"):
        keep = [r for r in rows if cohort == "all" or r["cohort"] == cohort]
        for scenario in ("drop_mean", "clean", "eeg_off", "eog_off"):
            cases = ("eeg_off", "eog_off") if scenario == "drop_mean" else (scenario,)
            means = [np.mean([r["scores"][c][a]["f1"][0] for r in keep for c in cases]) for a in "ABCD"]
            s = summary[f"{cohort}/{scenario}"]
            ci = s["ci95"]
            lines.append(f"| {cohort} | {scenario} | " + " | ".join(f"{m:.2f}" for m in means)
                         + f" | {s['delta_pp']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] | {s['degraded_fraction']:.1%} |")
    lines += ["", "## DOD 全体的掉线段及关键阶段", "",
              "| 场景 | 掉线位置错误率 D−B | N1 F1 D−B | REM F1 D−B |",
              "|---|---:|---:|---:|"]
    for scenario in ("clean", "eeg_off", "eog_off"):
        b = [r["scores"][scenario]["B"] for r in rows]
        d = [r["scores"][scenario]["D"] for r in rows]
        drop = 100 * np.mean([u["drop_error"] - v["drop_error"] for u, v in zip(d, b)])
        delta = np.mean([np.array(u["f1"]) - v["f1"] for u, v in zip(d, b)], axis=0)
        drop_text = "—" if scenario == "clean" else f"{drop:+.2f}"
        lines.append(f"| {scenario} | {drop_text} | {delta[2]:+.2f} | {delta[5]:+.2f} |")
    lines += ["", "单个配对训练种子。输入为紧凑频带谱特征和轻量时间卷积，掉线归一化仅使用该导联可用段，缺失位置使用零标准化值与缺失标志。结果适用于模拟掉线。"]
    return lines


if __name__ == "__main__":
    (OUT / "results.md").write_text("\n".join(report()) + "\n", encoding="utf8")
