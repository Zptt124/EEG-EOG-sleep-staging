# 评分者风格适配：可行性检验（D，2026-12-08，探索性）

## 问题

同一晚的数据，不同专家判出来不一样。我们想回答两件事：
1. 每位专家是否有**稳定的个人判读风格**？
2. 让现成的分期模型（YASA）只看某位专家标的 60 段（约 30 分钟），它能否变得**更像这位专家**，而不只是整体变好？

文献检索（12-08）：最接近的工作是 arXiv 2608.12446。它用多位专家的混淆矩阵合成更好的共识标签，没有让模型适配某一位专家，也没有研究标注预算。Phan 等的综述（arXiv 2111.08446）和 SLEEPYLAND 都把“适配个别专家的风格”列为未来工作。检索不保证穷尽。

规则全部预先锁定，见 [prelock_scorer_style.md](prelock_scorer_style.md)。

## 数据

- DOD-H（25 晚）、DOD-O（55 晚）：Dreem 官方 `dreem-learning-evaluation`（MIT，commit `1e4c142d`）中五位专家各自的标注。**第 A 部分只用标签，DOD 上没有跑任何模型。**
- ISRUC-I：B 的 release，2 位专家，主分析 82 晚（排除 8 号和 17 晚低幅度），窗口 [关灯, 开灯)。
- 假设（无法核实）：同一数据集里同一编号的专家是同一个人。

## A. 风格是否存在（只用标签，`01_style_labels.py`，日志 204）

风格向量 = 某专家各期占比 − 参照各期占比，单位是百分点。DOD 的参照是其余 4 人的共识（Dreem 规则），ISRUC 的参照是另一位专家。

| 数据 | 满足“\|均值\| ≥ 2 pp 且 95% CI 不含 0”的 (专家, 期) 格数 | 拆半相关 r（中位数 [2.5%, 97.5%]） | 判读 |
|---|---:|---|---|
| DOD-H | 6 / 25 | 0.79 [0.54, 0.92] | style_present |
| DOD-O | 13 / 25 | 0.90 [0.75, 0.97] | style_present |
| ISRUC-I | 3 / 5 | — | style_present |

例子：DOD-O 第 4 位专家比其余 4 人的共识多判 N1 5.0 pp [4.0, 6.1]，98% 的晚同号；第 2 位专家少判 N2 8.0 pp、多判 N3 8.3 pp。ISRUC 专家 1 比专家 2 多判 N1 2.3 pp [1.4, 3.2]。完整结果见 [results/A_style_summary.json](results/A_style_summary.json)。

## B. 少量标签适配（ISRUC-I，`02`、`03`，日志 205–207）

- 底座：YASA 0.8.1，零样本。校准：v02 引擎（Linear(5,6)）与只调偏置，超参、回放与 YASA 困难夜晚各轮相同。
- 每晚 60 段随机散点，8 套回放名单 × 10 组抽签，两位专家共用同一组位置。评分在其余段上（去掉标注段 ±1），以目标专家 s 为真值。
- 区间：按晚重抽 10,000 次。

| 组（以专家 s 为真值） | Macro-F1 | κ×100 | N1 F1 |
|---|---:|---:|---:|
| Y0 零样本 | 66.99 | 66.86 | 24.76 |
| Lin→另一位专家 o | 71.99 | 69.17 | 41.31 |
| **Lin→本专家 s** | **73.34** | **71.12** | **42.95** |
| 另一位真人专家 | 78.23 | 74.74 | 52.20 |

| 对比（82 晚，两位目标专家平均） | Macro-F1 差 [95% CI] | 为正的晚 |
|---|---|---:|
| **B2 特异性：Lin→s − Lin→o（主）** | **+1.35 [1.09, 1.64] → promising** | 97.6% |
| B1 总增益：Lin→s − Y0 | +6.35 [5.42, 7.34] | 97.6% |
| B3 对真人：Lin→s − 另一位专家 | −4.90 [−5.96, −3.90] | 14.6% |
| 只调偏置的特异性 | +0.36 [0.27, 0.47] | 89.0% |

- 每位目标专家分开看，B2 也都为正：专家 1 +1.54 [1.16, 1.97]，专家 2 +1.16 [0.89, 1.45]。κ 上的特异性为 +1.96 [1.53, 2.47]。
- N1 F1 的特异性：专家 1 +3.33 [2.38, 4.32]，专家 2 −0.03 [−0.78, 0.76]。
- 完整结果见 [results/B_isruc_adapt_summary.json](results/B_isruc_adapt_summary.json)。

## 判读与局限

- 两个止损关都过了：风格存在且稳定；适配有专家特异性。
- 总增益约 6.3 分中，约 5.0 分不管用哪位专家的标签都能得到（适应数据本身），只有约 1.35 分是专家特有的部分。
- 适配后仍比另一位真人专家低约 4.9 分。所以“借专家半小时，模型就和另一位专家一样像他”**目前不成立**。
- 只有一个底座（YASA）和一个数据集（ISRUC）测了适配，是回顾性模拟；同一晚内适配，没有测“学一次、用多晚”。

## DOD 版（待 C 执行）

`05_dod_yasa_proba.py` 与 `06_adapt_k.py`，规则见预锁定的“补充：DOD-B”一节，执行步骤见 [README_for_C.md](README_for_C.md)。`06_adapt_k.py` 在 ISRUC 上与 `03` 的全部汇总数值逐项相同（日志 210、211，`results/B_isruc_adapt_summary_k_check.json`）。`05` 在 D 的电脑上没有运行过（本机没有 DOD 信号）。

## 复跑

```bash
python 01_style_labels.py --dod-root <dreem-learning-evaluation>/scorers --isruc-release <isruc_I_b_release_v01> --out <out>/A
python 02_isruc_yasa_proba.py --isruc-release <isruc_I_b_release_v01> --out <out>/isruc_yasa          # 环境 yasa
python 03_isruc_adapt.py --proba-dir <out>/isruc_yasa --replay-dir <replay_v02>/sleepedf --replay-index replay_index.csv.gz --out <out>/B   # 需 CUDA
```
