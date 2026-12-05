"""Check replayed primary estimates against the original data and publish tables."""
import json
from pathlib import Path
import sys

src, dest = (Path(p) for p in sys.argv[1:])
lines = [
    "# HMC 与 DOD 共同掩码构成及 Cohen’s κ",
    "",
    "基于原四臂和零样本预测缓存复算。整窗为原协议的有效真值窗口。前、中、后按该窗口在时间轴上的三等分定义。"
    "占比与保留率先在每个掩码内计算，再按配对、名单和受试者等权汇总。",
    "",
    "## 共同掩码构成（%）",
    "",
    "| 队列 | 评分范围 | 保留率 | W | N1 | N2 | N3 | REM | 前 | 中 | 后 |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
]
inputs = {}
for cohort in ("hmc", "dod"):
    info = json.loads((src / f"{cohort}_summary.json").read_text())
    original = json.loads((src.parent / f"{cohort}_calibration.json").read_text())["groups"]
    inputs[cohort] = info["groups"]
    for scope, group in inputs[cohort].items():
        label = {"hmc": "HMC-50", "dod": "DOD"}[cohort] if scope == "all" else scope.upper()
        for delta in ("0", "15"):
            for model in ("K1", "SeqSleepNet"):
                expect = original[scope]["delta" + delta]["effects"][model]["estimate"]
                actual = group[delta]["macro_calibrated"][model]["estimate"]
                assert max(abs(a-b) for a,b in zip(expect, actual)) < 1e-7, (cohort, scope, delta, model, expect, actual)
        if cohort == "hmc":
            rz = json.loads((src.parent / "hmc_zero.json").read_text())
            references = rz["common_delta15"], rz["full_valid_window"]
        else:
            references = original[scope]["zero_delta15"], original[scope]["zero_full"]
        for observed, expected in zip((group["15"]["macro_zero"], group["full_zero_macro"]), references):
            for model in ("K1", "SeqSleepNet", "YASA"):
                assert abs(observed[model]["estimate"] - expected[model]["estimate"]) < 1e-7, (cohort, scope, model)
        for name, retain, comp in (
            ("整窗", 1., group["full_composition"]),
            ("Δ=0", group["0"]["retained"], group["0"]["composition"]),
            ("Δ=15", group["15"]["retained"], group["15"]["composition"]),
        ):
            assert len(comp) == 8 and abs(sum(comp[:5])-1) < 1e-10 and abs(sum(comp[5:])-1) < 1e-10
            lines.append("| " + " | ".join((label, name, *(f"{v*100:.2f}" for v in [retain, *comp]))) + " |")
    (dest / f"{cohort}_mask_kappa.json").write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
lines.extend(["", "## 主结果的隔离带敏感性", "",
    "表中为 Macro-F1 百分点。A–D 沿用原四臂定义。校准前后的比较使用相同的共同评分片段。", "",
    "| 队列 | 模型 | 隔离带 | 布局 | 选位 | D−A | D−零样本 |",
    "|---|---|---|---:|---:|---:|---:|"])
for cohort, groups in inputs.items():
    group = groups["all"]
    for delta in ("0", "15"):
        for model, info in group[delta]["macro_effects"].items():
            formatted = [f"{x:+.2f} [{lo:+.2f}, {hi:+.2f}]" for x, (lo, hi) in zip(info["estimate"], zip(*info["ci95"]))]
            lines.append("| " + " | ".join((cohort.upper(), model, delta, *formatted))+" |")
lines.extend(["", "## Cohen’s κ", "",
    "零样本参照与 A–D 使用同一共同掩码。括号内为 95% 区间。A–D 四臂依次为随机单块、覆盖单块、随机三块和覆盖三块。", "",
    "| 队列 | 隔离带（分钟） | 模型 | 零样本 | A | B | C | D |",
    "|---|---|---|---:|---:|---:|---:|---:|"])
def cell(point, interval):
    return f"{point:.3f} [{interval[0]:.3f}, {interval[1]:.3f}]"
for cohort, groups in inputs.items():
    for scope, group in groups.items():
        label = cohort.upper() if scope == "all" else scope.upper()
        for delta in ("0", "15"):
            block = group[delta]
            for model, zero in block["kappa_zero"].items():
                fields = [label, delta, model, cell(zero["estimate"], zero["ci95"])]
                if model in block["kappa_calibrated"]:
                    values = block["kappa_calibrated"][model]
                    fields += [cell(x, i) for x, i in zip(values["estimate"], zip(*values["ci95"]))]
                else:
                    fields += ["—"] * 4
                lines.append("| " + " | ".join(fields) + " |")
lines.extend(["", "整窗零样本 κ、κ 的四臂派生效应和缺失诊断见对应 JSON。复算的全部队列、两种隔离带及两种骨干的四臂 Macro-F1 与原汇总一致。", ""])
(dest / "mask_kappa.md").write_text("\n".join(lines), encoding="utf-8")
