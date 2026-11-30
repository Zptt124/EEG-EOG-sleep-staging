# ISRUC 深睡错分排查与第 III 组预算比较

[实验报告](results.md)汇总了 ISRUC 第 I 组 17 晚深睡错分与原始波形回放、ISRUC 第 III 组 8 块 V 对 10 块 k-center 的比较，以及 5 块方案的 REM 探索分析。[上轮四臂归档](../isruc_sleep_edf_external_20261129)提供原始比较、模型权重散列和预处理来源。

- [评分锁定方案](cohort_lock.json)和[队列资格核查](cohort_eligibility.json)记录评分前固定的两臂各 78 个模型、候选记录及纳排理由。[特征核对记录](feature_preflight.json)列出每晚的 384 维特征形状与评分窗口边界。
- [第 III 组逐人混淆计数](cohort_iii_counts.npz)的轴依次是名单、重复、方案、受试者、真值阶段和预测阶段。附有[逐人真值段数](cohort_iii_truth.csv)和[主结果数值](cohort_iii_results.json)。
- 第 I 组提供[深睡错分表](n3_confusion.csv)、[58 晚输入核对表](archived_input_audit.csv)、[6 晚回放](raw_replay.csv)和 [REM 错分表](rem_confusion_exploratory.csv)。受试者编号沿用公开数据集。

## 复算和完整复跑

在本目录使用 Python 3.11 和 NumPy 1.26.4 执行 `python verify_results.py`，即可从逐人计数复算第 III 组的两臂 Macro-F1 和 10,000 次配对重抽样区间。

完整复跑需要按归档脚本的相对路径恢复本地工作区。将本目录复制到工作区的 `output/isruc_c_followup_20261130`，准备第 I 组归档与第 III 组的 EDF、专家 1 TXT 和 XLSX，再按 [评分锁定方案](cohort_lock.json)准备冻结权重。GPU 评分使用 `cohort.py evaluate`，所需路径参数见 `cohort.py --help`。`archive_audit.py` 与 `raw_replay.py` 分别复算第 I 组错分表和回放。原始波形、逐段标签、逐段预测和模型权重保存在执行工作区。
