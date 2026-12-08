"""Render the HMC development comparison as a standalone report."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
data = json.loads((OUT / "results.json").read_text(encoding="utf8"))
macro = data["delta"][0]
n1, rem = data["delta"][2], data["delta"][5]
strong_stage = any(data["delta"][i] > 0 and data["positive"][i] > 5 for i in (2, 5))
pass_gate = macro >= 1.5 and data["positive"][0] > 5 and strong_stage

lines = ["# SeqSleepNet 教师体检｜HMC-50", "",
         "## 决策", "",
         ("本轮达到继续验证的参考门槛。下一步可直接比较仅掉线增强与蒸馏加增强。"
          if pass_gate else "本轮未达到继续投入蒸馏的参考门槛，建议优先转向纺锤波子题。"),
         f"多导减双导的整体 Macro-F1 差为 **{macro:+.2f} 点**，"
         f"N1 和 REM 分别为 **{n1:+.2f}** 和 **{rem:+.2f} 点**，"
         f"整体有 **{data['positive'][0]}/10** 名开发受试者提高。", "",
         "## 配对结果", "",
         "| 指标 | 双导 | 多导 | 多导−双导 [95% CI] | 提升人数 |",
         "|---|---:|---:|---:|---:|"]
for j, label in enumerate(data["classes"]):
    low, high = data["ci95"][j]
    lines.append(f"| {label} | {data['dual'][j]:.2f} | {data['multi'][j]:.2f} | "
                 f"{data['delta'][j]:+.2f} [{low:+.2f}, {high:+.2f}] | {data['positive'][j]}/10 |")

lines += ["", "## 逐人差值", "", "| 受试者 | 评分段数 | Macro-F1 | N1 F1 | REM F1 |",
          "|---|---:|---:|---:|---:|"]
for row in data["participants"]:
    d = row["delta"]
    lines.append(f"| {row['id']} | {sum(row['support'])} | {d[0]:+.2f} | {d[2]:+.2f} | {d[5]:+.2f} |")

lines += ["", "## 设计与判读范围", "",
          f"- 沿用此前 HMC 的 40 人训练、10 人开发划分，分别计入 "
          f"{data['train_labels']:,} 和 {data['dev_labels']:,} 个有效 30 秒标签。两模型使用同一标签和窗口。",
          "- 双导使用 F4-M1 和 E1-M2 减 E2-M2；多导另加 C4-M1、O2-M1、C3-M2、下颌 EMG 和 ECG。",
          "- 使用 PhysioEx 的原生 SeqSleepNet 类和现有 20 段序列配置。双导谱特征在两臂之间共享。"
          "网络结构配置一致，输入通道改变滤波器组和首层输入参数量。",
          f"- 两臂从零训练各 30 轮，使用单个共同种子，按各自开发集 Macro-F1 选轮；"
          f"双导最佳为第 {data['dual_epoch']} 轮，多导最佳为第 {data['multi_epoch']} 轮。",
          "- 逐人计算 F1 再等权平均，差值为百分点。95% 区间按同一批开发受试者配对重抽 10,000 次。"
          "区间描述这批开发受试者的变异，未包含重新选轮及训练种子的不确定性。",
          "- 推进的参考幅度为整体至少 +1.5 点，且整体和至少一个关键阶段呈多数夜晚改善；"
          "该幅度用于资源决策。开发集同时用于选轮，未使用 DOD、未训练学生。",
          f"- 本机流程耗时 {data['seconds'] / 60:.1f} 分钟。"]
(OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf8")
