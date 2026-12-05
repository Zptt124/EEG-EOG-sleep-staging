"""Render proportion-error summary JSONs as markdown tables, CSV and an
interpretation draft.

Usage (after `python proportion_error.py COHORT report`):

    python proportion_error_report.py hmc dod
"""
import argparse
import csv
import json

from proportion_error import OUT, STAGES, ARMS, MODELS

MAIN_DELTA = "15"


def fmt(value, digits=2):
    if value is None:
        return "—"
    return f"{value:.{digits}f}"


def estimate_text(entry):
    estimate = entry["estimate"]
    lo, hi = entry["ci95"]
    return [f"{fmt(e)} [{fmt(l)}, {fmt(u)}]" for e, l, u in zip(estimate, lo, hi)]


def tables(cohort):
    summary = json.loads((OUT / f"{cohort}_summary.json").read_text())
    lines = [f"# {cohort.upper()} 占比误差补充分析（共同掩码）\n"]
    groups = list(summary["groups"])
    # ---- MAE by arm ----
    lines.append("## 各期占比绝对误差（pp，主口径 Δ=15 分钟）\n")
    for group in groups:
        entry = summary["groups"][group][MAIN_DELTA]
        lines.append(f"### {group}（n={summary['groups'][group]['participants']}）\n")
        header = "| 模型 | 臂 | " + " | ".join(STAGES) + " |"
        lines += [header, "|---:|---:|" + "---:|" * len(STAGES)]
        for model in MODELS:
            for arm in ARMS:
                row = entry[model]["arms"][arm]["mae"]
                lines.append(f"| {model} | {arm} | " + " | ".join(estimate_text(row)) + " |")
        lines += [f"\n保留率 {entry['retained'] * 100:.2f}%，空掩码配对 {entry['empty_pairs']}"
                  f"（全层次合计），缺失受试者见 `dropped_subjects`\n"]
    # ---- D minus A (four-arm models only; YASA D-A is zero by construction) ----
    lines.append("## 覆盖三块减随机单块（D−A，配对差值）\n")
    for group in groups:
        entry = summary["groups"][group][MAIN_DELTA]
        lines.append(f"### {group}\n")
        header = "| 模型 | 指标 | " + " | ".join(STAGES) + " |"
        lines += [header, "|---:|---:|" + "---:|" * len(STAGES)]
        for model in ("K1", "SeqSleepNet"):
            for metric, label in (("mae", "占比 MAE 差值"), ("f1", "逐期 F1 差值（全部有效配对）"),
                                  ("signed", "有符号占比差值")):
                row = entry[model]["d_minus_a"][metric]
                lines.append(f"| {model} | {label} | " + " | ".join(estimate_text(row)) + " |")
        lines.append("")
    # ---- F1 truth-support table with the valid sample range ----
    lines.append("## 逐期 F1（真值支持口径；括号内为该期有效配对总数）\n")
    for group in groups:
        entry = summary["groups"][group][MAIN_DELTA]
        lines.append(f"### {group}\n")
        header = "| 模型 | 臂 | " + " | ".join(STAGES) + " |"
        lines += [header, "|---:|---:|" + "---:|" * len(STAGES)]
        for model in MODELS:
            for arm in ARMS:
                values = entry[model]["f1_support"][arm]
                support = entry[model]["present_pairs"][arm]
                cells = [f"{fmt(v)} ({s})" for v, s in zip(values, support)]
                lines.append(f"| {model} | {arm} | " + " | ".join(cells) + " |")
        lines.append("")
    # ---- Delta=0 appendix ----
    lines.append("## 附表：Δ=0 分钟隔离带\n")
    for group in groups:
        entry = summary["groups"][group]["0"]
        lines.append(f"### {group}\n")
        header = "| 模型 | 臂 | " + " | ".join(STAGES) + " |"
        lines += [header, "|---:|---:|" + "---:|" * len(STAGES)]
        for model in MODELS:
            for arm in ARMS:
                row = entry[model]["arms"][arm]["mae"]
                lines.append(f"| {model} | {arm} | " + " | ".join(estimate_text(row)) + " |")
        lines.append(f"\n保留率 {entry['retained'] * 100:.2f}%，空掩码配对 {entry['empty_pairs']}\n")
    (OUT / f"{cohort}_proportion_tables.md").write_text("\n".join(lines).rstrip() + "\n",
                                                         encoding="utf8")
    # ---- long-format CSV ----
    path = OUT / f"{cohort}_proportion.csv"
    with path.open("w", newline="", encoding="utf8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["cohort", "group", "delta", "model", "arm", "stage", "metric",
                         "estimate", "ci_lo", "ci_hi", "present_pairs"])
        for group in groups:
            for delta in ("0", "15"):
                entry = summary["groups"][group][delta]
                for model in MODELS:
                    for arm in ARMS:
                        for metric in ("mae", "signed"):
                            est = entry[model]["arms"][arm][metric]
                            for stage, (e, lo, hi) in enumerate(
                                    zip(est["estimate"], est["ci95"][0], est["ci95"][1])):
                                writer.writerow([cohort, group, delta, model, arm,
                                                 STAGES[stage], metric, e, lo, hi, ""])
                        for stage, (value, support) in enumerate(zip(
                                entry[model]["f1_support"][arm],
                                entry[model]["present_pairs"][arm])):
                            writer.writerow([cohort, group, delta, model, arm,
                                             STAGES[stage], "f1_support", value, "", "", support])
                for model in ("K1", "SeqSleepNet"):
                    for metric in ("mae", "signed", "f1"):
                        est = entry[model]["d_minus_a"][metric]
                        for stage, (e, lo, hi) in enumerate(
                                zip(est["estimate"], est["ci95"][0], est["ci95"][1])):
                            writer.writerow([cohort, group, delta, model, "D-A",
                                                 STAGES[stage], metric, e, lo, hi, ""])
    print(f"wrote {path.name} and {cohort}_proportion_tables.md", flush=True)


def interpret(cohort):
    """Deterministic interpretation draft from the summary JSON (面谈交付)."""
    summary = json.loads((OUT / f"{cohort}_summary.json").read_text())
    lines = [f"# {cohort.upper()} 占比误差结果解读（草稿）\n"]
    for group in summary["groups"]:
        entry = summary["groups"][group][MAIN_DELTA]
        k1_da = entry["K1"]["d_minus_a"]["mae"]
        k1_f1 = entry["K1"]["d_minus_a"]["f1"]
        lines.append(f"## {group}（n={summary['groups'][group]['participants']}）\n")
        improved, worsened, unclear = [], [], []
        for stage, (e, lo, hi) in enumerate(zip(k1_da["estimate"], *k1_da["ci95"])):
            if hi < 0:
                improved.append(STAGES[stage])
            elif lo > 0:
                worsened.append(STAGES[stage])
            else:
                unclear.append(STAGES[stage])
        agree = []
        for stage, (mae_hi, f1_lo) in enumerate(zip(
                k1_da["ci95"][1], k1_f1["ci95"][0])):
            if mae_hi < 0 and f1_lo > 0:
                agree.append(STAGES[stage])
        lines.append(
            f"- K1 覆盖三块减随机单块（D−A）的占比 MAE：区间明确为负（占比误差下降）的阶段 "
            f"{'、'.join(improved) or '无'}；明确为正（误差上升）的阶段 "
            f"{'、'.join(worsened) or '无'}；区间含 0 的阶段 {'、'.join(unclear) or '无'}。")
        lines.append(f"- 逐期 F1 的 D−A 与占比 MAE 方向一致且区间明确的阶段 "
                     f"{'、'.join(agree) or '无'}——这些阶段「分得更准」与「占比估得更准」相互印证。")
        yasa = entry["YASA"]["arms"]["D"]["mae"]
        k1d = entry["K1"]["arms"]["D"]["mae"]
        lower = [STAGES[s] for s in range(5)
                 if yasa["estimate"][s] < k1d["estimate"][s]]
        lines.append(f"- 在四臂共同掩码上，零样本 YASA 的占比 MAE 低于 K1 D 臂的阶段 "
                     f"{'、'.join(lower) or '无'}（绝对值对照，YASA 为固定模型）。")
        lines.append("")
    lines.append("（本段由脚本按区间与方向自动生成，供面谈前人工补充机制性解读。）")
    (OUT / f"{cohort}_interpretation.md").write_text("\n".join(lines) + "\n",
                                                     encoding="utf8")
    print(f"wrote {cohort}_interpretation.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohorts", nargs="+", choices=("hmc", "dod"))
    for cohort in parser.parse_args().cohorts:
        tables(cohort)
        interpret(cohort)
