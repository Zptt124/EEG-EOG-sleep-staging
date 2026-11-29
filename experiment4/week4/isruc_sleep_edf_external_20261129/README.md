# Sleep-EDF 模型的 ISRUC 第 I 组预算复验

本轮由 C 单人执行。四个条件为原 V 8 块、k-center 8 块、k-center 10 块和原 V 5 块。每臂 26 份名单、每份 3 次重复。四臂共用 41 晚、36,197 个主评估中心，另报告 17 晚小量程组和 58 晚合并组。

- [两张主表](results.md)列出四臂绝对分数和三个注册对比。[结果解读](interpretation.md)说明预登记门槛及敏感性结果。[阶段明细](stages.csv)列出 N1、N3、REM 的绝对 F1、差值、区间、真值段数与覆盖人数。
- [运行配置](config.json)锁定选块、训练和统计规则。[评分配置](scoring_config.json)记录评分代码与全部权重的散列。每臂首单元已逐项复现归档的 Sleep-EDF 开发集混淆计数，ISRUC 标签仅用于权重冻结后的最终评分。
- [逐单元清单](units.csv)包含实际有效标签数。[队列纳排](cohort_exclusions.csv)记录排除范围及原因。[数据来源](source_provenance.json)记录训练集、特征提取器和跨库重叠核查的范围。
- participant_counts.npz 的 counts 维度依次为名单、重复、臂、受试者、真值阶段、预测阶段。样本均为 ISRUC 发布包中的编号。权重和逐段预测保存在本地运行目录，权重散列见 [frozen_weights.json](frozen_weights.json)。
- 共用评估索引来自 [ISRUC 评估归档](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/f63157d4181bb718d449adf18c20cc126176ffd7/experiment4/week4/cd_context_20261129/isruc_preflight/formal)，特征来自 [ISRUC 09 发布包](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-isruc-09-features-v01-20261129)。Sleep-EDF 训练输入来自 [预算扩跑和低预算归档](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/8fbcc8ebd33a1f733f26553572ac89557479aee3/experiment4/week4/sleep_edf_budget_pilot_20261129)。

## 复算和续跑

在本目录使用 Python 3.11 和 NumPy 1.26.4 执行 `python verify_results.py`，从逐人计数复算三个队列的点估计和 95% 区间。

复跑训练和评分需按 config.json 恢复原工作区的相对输入路径。从该工作区根目录执行以下命令。完整权重及评分结果都可按配置散列续跑。

```bash
bash output/isruc_sleep_edf_external_20261129/run_external.sh
```

运行使用 WSL 的 /opt/eegdm/venv/bin/python 和 CUDA。原始评分进程在读取 ISRUC 评分标签前因签出文件引用错误结束。评分重启核对 C 的联合签出与 D 签出的散列链，并沿用 312 个已冻结模型。两次启动及最终进度见 run.jsonl。
