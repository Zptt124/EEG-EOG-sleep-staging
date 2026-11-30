# EEG–EOG 实验总览

[项目首页](../README.md) · [数据与下载](downloads.md) · [复现指南](#复现指南) · [PR 与历史归档](pr-disposition.md)

| 实验 | 研究内容 | 结果与记录 | 下载 |
| --- | --- | --- | --- |
| A | 公平监督基线、标签预算、时间上下文 | [早期运行索引](../reports/run_index.md) · [CNN 与 ContraWR 基线](../reports/week3/a_w3_results.md) · [时间上下文](https://github.com/Zptt124/EEG-EOG-sleep-staging/pull/28) | [A 组 Releases](downloads.md#a-组) |
| B | 统一评估、预算核验、跨模态复评、数据预处理 | [评估与复核报告](../reports/b_summary.md) · [ISRUC 第 I 组预处理](https://github.com/Zptt124/EEG-EOG-sleep-staging/pull/34) | [B 组 Releases](downloads.md#b-组) |
| C | EEGDM 特征读出、标签预算、外部队列验证 | [实验目录](../experiment3/README.md) · [11 月 30 日 ISRUC 结果](https://github.com/Zptt124/EEG-EOG-sleep-staging/blob/f0419a86290fe7be71b75e0c5462ada94ee717b4/experiment4/week4/isruc_c_followup_20261130/results.md) | [C 组 Releases](downloads.md#c-组) |
| D | EOG 和跨模态半监督、融合、扩散预训练 | [第二周实验目录](../experiment4/week2) · [30 秒窗口实验](https://github.com/Zptt124/EEG-EOG-sleep-staging/pull/27) | [D 组 Releases](downloads.md#d-组) |
| C/D 联合 | 物理邻段读出、选块对照、交叉复核 | [K5–K1 主结果](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-context-c-primary-20261129) · [跨机抽查](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-context-c-spotchecks-20261129) | [联合和交接 Releases](downloads.md#cd-联合与交接) |

## 标签预算与外部验证

| 日期 | 实验 | 入口 |
| --- | --- | --- |
| 2026-11-30 | ISRUC 第 I 组 17 晚深睡排查与第 III 组 8 块 V 对 10 块 k-center | [报告](https://github.com/Zptt124/EEG-EOG-sleep-staging/blob/f0419a86290fe7be71b75e0c5462ada94ee717b4/experiment4/week4/isruc_c_followup_20261130/results.md) · [逐人计数和评分锁定方案](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/f0419a86290fe7be71b75e0c5462ada94ee717b4/experiment4/week4/isruc_c_followup_20261130) |
| 2026-11-29 | Sleep-EDF 冻结模型在 ISRUC 第 I 组的四臂比较 | [上轮四臂结果与复算](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/d9b4130c296646e13f6fb4eac5aa3c42d700f862/experiment4/week4/isruc_sleep_edf_external_20261129) |
| 2026-11-28 | Sleep-EDF 配对复验与 Ying 外部队列评估 | [Sleep-EDF](../experiment3/week3_budget_replication_20261128/README.md) · [Ying](../experiment3/week4_budget_external_ying/README.md) |
| 2026-11-28 | BiGRU 头、两档预算与关灯窗口复验 | [BiGRU](../experiment3/week5_budget_bigru_20261128/README.md) · [两档预算](../experiment3/week6_budget_extension_20261128/README.md) · [关灯窗口](../experiment3/window_budget_c_20261128/README.md) |
| 2026-11-26 至 27 | 加人、加深与原人另一夜 | [第 1 周 C 结果](../experiment3/week1_budget_20261126/results/README.md) · [第 2 周 C 结果](../experiment3/week2_budget_20261127/results/README.md) |

周计划和交接记录见 [W1](weeks/week-01.md)、[W2](weeks/week-02.md)、[W3](weeks/week-03.md)、[W5](weeks/week-05.md) 及 [HANDOFF](../HANDOFF.md)。

## 复现指南

- **复算最新 ISRUC 结果。** 在同一份提交快照中保留本次结果目录及相邻的上轮四臂目录。进入 [11 月 30 日实验目录](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/f0419a86290fe7be71b75e0c5462ada94ee717b4/experiment4/week4/isruc_c_followup_20261130)，用 Python 3.11 和 NumPy 1.26.4 执行 `python verify_results.py`，复算两臂 Macro-F1 与 10,000 次配对重抽样区间。完整 GPU 复跑所需输入见该目录说明。
- **复核预算和划分。** 参见 [公共协议 v2](week2/protocol_v2.md)、[名单与配置](../manifests)和[预算复核命令](../README.md#获取与复核预算)。
- **核对附件。** 在[下载清单](downloads.md#逐文件下载与校验)按文件名或 Release Tag 查找字节数和 SHA‑256。
