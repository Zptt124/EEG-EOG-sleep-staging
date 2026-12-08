# 预锁定：评分者风格适配可行性检验（D，2026-12-08，探索性）

- 状态：**已锁定**，2026-12-08（+08:00），在读任何风格或适配分数之前。
- 目的：两件事，任一不成立就停止这个方向。
  - A. 专家之间是否存在**稳定的个人判读风格**（只用标签，不用模型）。
  - B. 用某位专家 60 段标注做逐晚校准后，现成模型是否**更像这位专家**，而不只是整体变好。
- DOD 约束：DOD 只做 A（只看标签，不跑模型、不读任何校准分数），不影响 `prelock_external_dod.md` 的锁定确认。B 只在 ISRUC-I 上做；DOD 上的 B 要等 C 跑完 DOD 锁定确认之后，另写预锁定。

## 数据

- DOD：Dreem 官方 `dreem-learning-evaluation`（MIT，commit `1e4c142d`）`scorers/{dodh,dodo}/scorer_{1..5}/*.json`。DOD-H 25 晚，DOD-O 55 晚，−1 = 不可评分。两组分开分析，因为两组的 scorer_k 是否为同一人无法核实。
- ISRUC-I：B 的 release `isruc_I_b_release_v01`（npz 内 `labels` = 专家 1，`labels_scorer2` = 专家 2；信号 100 Hz、F4-A1 与 (LOC-A2)−(ROC-A1)）。主分析 82 晚（排除 8 号和 17 晚低幅度，与第四、五轮相同），窗口 [lights_off, lights_on)。
- 假设（无法核实）：同一数据集里同一编号的专家是同一个人。

## A. 风格是否存在（01_style_labels.py）

- 参照：DOD 上，专家 s 的参照是其余 4 人的共识。用 Dreem 的 `build_consensus_hypnogram` 规则：多数票，平票时取排名第一者；排名按其余 4 人在本组的平均 soft agreement（对其余 3 人）。ISRUC 上，参照是另一位专家。
- 掩码：s 与参照都 ≥ 0 的段。
- 风格向量：每 (s, 晚)，d_k = s 判为 k 期的比例 − 参照判为 k 期的比例（百分点，k = W/N1/N2/N3/REM）。
- A1 系统性：每 (s, k) 在晚上取平均，按晚重抽 10,000 次，PCG64(20261208)，95% 百分位区间。
- A2 稳定性：DOD 每组把晚随机分成两半（1,000 次，PCG64(20261208)），两半各算 25 个 (s, k) 均值，求 Pearson r，报告中位数与 2.5–97.5 百分位。另报逐晚同号率：每 (s, k) 中，与全组均值同号的晚的比例。
- **判读 A**（每个数据组分开判）：
  - DOD-H、DOD-O：至少 3 个 (s, k) 满足 |均值| ≥ 2 pp 且区间不含 0，**并且**拆半 r 中位数 ≥ 0.6 → `style_present`。
  - ISRUC：至少 1 个 k 满足 |均值| ≥ 2 pp 且区间不含 0 → `style_present`。
  - 其余 → `style_absent`。

## B. 少量标签适配（ISRUC-I；02 YASA 概率，03 适配）

- 底座：YASA 0.8.1 `clf_eeg+eog_lgb_0.5.0`（sha256 `86d726a3…`），整晚输入，单位 V，无效段置 0；自检 proba 的 argmax = predict()。
- 校准：v02 引擎 `calibrate`（Linear(5,6)）与 `bias_only`，超参不变（Adam 3e-3，200 步，平滑 0.1，回放 α = 1，L2-SP λ = 0.1）；Sleep-EDF 回放用 replay v02 与 B 的 `replay_index.csv.gz`，8 套名单（1, 5, 9, 13, 17, 21, 26, 30）。
- 标注位置：每 (名单, 晚) 在窗口内抽 10 组 60 段随机散点，种子 `SeedSequence([20261208, 51, roster, night_index])`；**两位专家用同一组位置**（配对）。
- 评分掩码：窗口内除去标注段及其前后各 1 段（d1）。
- 组：Y0（零样本）；Lin→s、Lin→s′（分别用目标专家 s、另一位专家 s′ 的标签校准）；Bias→s、Bias→s′；Human = 专家 s′ 本人的标注。全部以专家 s 为真值评分。
- 指标：Macro-F1（五类等权，`f1_batch` 全类版）为主；κ、N1 F1 为辅。
- 汇总：每晚对 (名单, 抽签) 取平均，再对两位目标专家取平均 → 按晚重抽 10,000 次，PCG64(20261208)。另报每位目标专家各自的值。
- 估计量：
  - **B2 特异性（主）**：Lin→s − Lin→s′。
  - B1 增益：Lin→s − Y0。
  - B3 人类对照：Lin→s − Human。
  - Bias 版同样报告。
- **判读 B2**：均值 ≥ 1 pp 且下限 > 0 → `promising`；下限 > 0 但均值 < 1 → `weak`；其余 → `not_supported`。

## 总判读

- A 在 DOD 两组都是 `style_absent` → 停止。
- B2 是 `not_supported` → 停止（说明适配只修整体偏移，与专家个人无关）。
- A 至少一组 `style_present` 且 B2 为 `promising` → 继续：写 DOD-B 预锁定，等 C 的确认跑完再做。
- 其余 → 汇报，由组里决定。

## 补充：DOD-B（2026-12-08 锁定，在任何 DOD 模型分数读出之前；由 C 执行）

- **顺序**：C 先按 `prelock_external_dod.md` 完成 DOD 锁定确认（C1/C2），再运行本节。这一节会读到“校准到某位专家”的分数，与共识校准相关，所以必须排在确认之后。
- 数据：DOD 全部 80 晚（与 C 的 DOD 实验相同，去掉无共识文件 `5d8e93a5…`）；专家标签同第 A 节；与信号对齐用作者的居中补齐规则。
- 评分范围：每晚所有信号有效、且 5 位专家都 ≥ 0 的段（不用 HMC 的关灯窗口）。
- 方法：`06_adapt_k.py`，K = 5，规则与 ISRUC 的 B 完全相同（同一引擎、超参、8 套名单、每晚 10 组 60 段随机散点、种子方案、d1 掩码、重抽方式）。Lin_o、Bias_o、Human 为对其余 4 位专家逐一计算后取平均。
- 运行三次：全部 80 晚（主）、DOD-H 25 晚、DOD-O 55 晚（分组只报告）。
- **主判读**：全部 80 晚的 B2（Lin_s − Lin_o，Macro-F1），规则同上（均值 ≥ 1 且下限 > 0 → `promising`；下限 > 0 → `weak`；否则 `not_supported`）。另报 B1、B3、κ、N1 与每位专家的值。
- 门槛：`05_dod_yasa_proba.py` 的自检（argmax = predict、长度可居中对齐、重建共识与 h5 共识一致率 ≥ 99%）；`06_adapt_k.py` 在 ISRUC 上与 `03_isruc_adapt.py` 的全部汇总数值逐项相同（D 已核对，日志 210、211）。
- 代码 sha256：`05_dod_yasa_proba.py` `78b7524f…`；`06_adapt_k.py` 见执行记录；`yasa_ext_common.py` `bca8571d…`（与困难夜晚各轮相同）。

## 执行记录

- 锁定时 sha256：本文件 `e6234a53…`，`01_style_labels.py` `77dd8212…`。
- A（日志 204）：DOD-H `style_present`（6 格，拆半 r 中位数 0.79 [0.54, 0.92]）；DOD-O `style_present`（13 格，r 0.90 [0.75, 0.97]）；ISRUC `style_present`（3 期）。
- B：`02_isruc_yasa_proba.py` sha256 `a3153288…`（日志 205，82 晚，argmax 自检通过）；`03_isruc_adapt.py` sha256 `e838e167…`。小试（日志 206）只用 2 晚、名单 1 看耗时，分数行被过滤，没有读。正式运行（日志 207）：B2 = +1.35 [1.09, 1.64] → `promising`。
- 没有在 DOD 上跑任何模型，也没有读任何 DOD 校准分数。
- DOD-B 准备（12-08）：`06_adapt_k.py` sha256 `151733f0…`。在 ISRUC 上与 03 的全部汇总数值逐项相同（日志 210；加入同目录导入后重跑，日志 211，仍相同）。`05_dod_yasa_proba.py` 只做过语法检查，本机没有 DOD 信号，未实际运行；DOD 下载已按用户要求停止并删除残留。
- 12-09 修正（C 在开跑前的输入核对中发现，未运行任何实验、未读任何分数）：C 本地 h5 文件名已带 `dodo_`/`dodh_` 前缀，原 `05_dod_yasa_proba.py` 又加一次前缀，导致输出文件名与 `dod_subgroups.csv` 不匹配。改为先去掉已有前缀（只改第 82 行，计算逻辑不变），新 sha256 `78b7524f6e3837c68ff3bc32019b760b512a85a1cbe347a96d805c7c1938fdbb`。D 用 80 晚合成 DOD 格式文件（带前缀、含居中补齐）测试：输出 80 个、分组表 80/80 匹配、重建共识门槛正常（日志 212）；`06_adapt_k.py` K = 5 流程在合成数据上跑通（日志 213）。
