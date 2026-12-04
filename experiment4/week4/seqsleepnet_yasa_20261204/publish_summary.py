"""Publish-only summaries from verified local artifacts."""
import argparse
import json

from inputs import CFG, HERE, WORK, digest, write


def read(path):
    return json.loads(path.read_text())


def format_estimate(result, signed=False):
    value, (low, high) = result["estimate"], result["ci95"]
    sign = "+" if signed else ""
    return f"{value:{sign}.2f} [{low:{sign}.2f}, {high:{sign}.2f}]"


def public_zero(out):
    report = read(WORK / "hmc_zero.json")
    assert report["participants"] == 50
    traces = []
    for row in report["seqsleepnet_checkpoints"]:
        seed, best = row["seed"], row["epoch"]
        path = WORK / "trained" / f"seed_{seed}_best.pt"
        trace = read(WORK / "trained" / f"seed_{seed}.json")
        assert len(trace) == CFG["epochs"]
        assert digest(path) == row["sha256"]
        expected = max(trace, key=lambda entry: entry["validation_macro_f1"])
        assert best == expected["epoch"] and all(x["labels"] == 112626 for x in trace)
        traces.append(dict(**row, development_macro_f1=expected["validation_macro_f1"], history=trace))
    assert [row["seed"] for row in traces] == CFG["seeds"]
    write(out / "hmc_zero.json", report)
    write(out / "training_receipt.json", dict(source=read(WORK / "source_receipt.json"), runs=traces))
    markdown = ["# HMC-50 零样本验收", "", "50 人等权。总分及差值采用 Macro-F1 百分制，括号为 95% 区间。",
                "", "| 模型 | 四臂共同掩码 Δ=15 | 灯灭至灯亮全部有效段 |",
                "| --- | ---: | ---: |"]
    for name in ("K1", "SeqSleepNet", "YASA", "SeqSleepNet-K1"):
        main, full = (report[key][name] for key in ("common_delta15", "full_valid_window"))
        markdown.append(f"| {name} | {format_estimate(main, '-' in name)} | {format_estimate(full, '-' in name)} |")
    markdown.extend(["", ("共同掩码区间下限高于零，按事前方案进入 HMC 校准小试。"
                           if report["start_four_arm"] else
                           "共同掩码区间下限未高于零，本轮到零样本验收为止。"),
                     "", "| 模型 | 五个种子在主口径的 Macro-F1 |",
                     "| --- | ---: |"])
    for name in ("K1", "SeqSleepNet"):
        values = " / ".join(f"{v:.2f}" for v in report["common_delta15"][name]["by_seed"])
        markdown.append(f"| {name} | {values} |")
    (out / "hmc_zero.md").write_text("\n".join(markdown) + "\n", encoding="utf8")


def public_calibration(out, cohort):
    report = read(WORK / f"{cohort}_calibration.json")
    write(out / f"{cohort}_calibration.json", report)
    metrics = report["effects_order"]
    md = [f"# {cohort.upper()} 四臂共同掩码分析", "",
          "主口径为 Δ=15。绝对分为五类 Macro-F1 百分制，效应为百分点。括号内为 95% 区间。", ""]
    for scope, group in report["groups"].items():
        md.extend([f"## {scope}（{group['participants']} 人）", "",
                   "| 指标 | K1 | SeqSleepNet | SeqSleepNet − K1 |",
                   "| --- | ---: | ---: | ---: |"])
        estimates = group["delta15"]["effects"]
        for i, metric in enumerate(metrics):
            cells = []
            for name in ("K1", "SeqSleepNet", "SeqSleepNet-K1"):
                row = estimates[name]
                value = dict(estimate=row["estimate"][i], ci95=[v[i] for v in row["ci95"]])
                cells.append(format_estimate(value, i >= 4 or name == "SeqSleepNet-K1"))
            md.append("| " + " | ".join([metric, *cells]) + " |")
        md.extend(["", f"共同掩码保留率为 {group['delta15']['retained']:.1%}。", ""])
        if "zero_delta15" in group:
            md.extend(["| 零样本模型 | 四臂共同掩码 | 全部有效真值段 |", "| --- | ---: | ---: |"])
            for name in ("K1", "SeqSleepNet", "YASA", "SeqSleepNet-K1"):
                cells = [format_estimate(group[key][name], "-" in name)
                         for key in ("zero_delta15", "zero_full")]
                md.append("| " + " | ".join([name, *cells]) + " |")
            md.append("")
    (out / f"{cohort}_calibration.md").write_text("\n".join(md).rstrip() + "\n", encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["zero", "hmc", "dod"])
    stage = cli.parse_args().stage
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    if stage == "zero":
        public_zero(out)
    else:
        public_calibration(out, stage)
