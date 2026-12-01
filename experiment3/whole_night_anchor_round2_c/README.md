# 整夜锚点第二轮 C｜开发联调

联调检验五臂全局重训、伪标签接纳、配对计数和统计流程，并给 D 提供更新功效模拟的方差估计。本次评分使用 Sleep-EDF 的 16 名开发评估者、32 晚、41,498 个可评分中心。HMC 的 101 人独立队列保留给模型冻结后的正式评分。

## 联调设置

- 名单 01、08、16、24，每份新增 8 人。训练种子为 0、1、2，A/B 共用 B 锁定的前 3 组随机抽块。C/D 共用覆盖块，E 使用基础模型熵最高块。各固定块臂每名单、每种子拟合一次。
- 各臂从同一名单首轮 B v02 的 K1 BiGRU 和标准化参数出发。全头 AdamW，学习率 0.001、权重衰减 0.0001，固定 300 次更新，每次从该臂样本池有放回均匀抽 128 段。这些是联调参数。
- B、D、E 复用 B 发布的逐候选末层校准。只在所选 60 段以外的同夜可用中心接纳伪标签。采用 B 的阈值及类别权重，逐批以权重和归约交叉熵。只在选中块内提取新增训练真值。
- 对每名被试先合并两晚的五类混淆计数，再算 Macro-F1。名单和被试等权，A/B 的重复在名单内等权。区间重抽 10,000 次，各臂共用被试、名单和种子索引，A/B 另共用每份名单的随机重复索引。另给仅重抽被试的区间。开发估计仅用于联调与功效情景。

## 交接文件

108 次开发拟合全部完成。逐段预测重建了 1,728 张逐人混淆矩阵，与导出计数逐项一致。D 臂减 B 臂为 +0.75 个百分点，95% 多层配对区间为 [−1.65, +3.79]。A/B/C/D/E 的绝对 Macro-F1 分别为 58.47%、57.30%、59.07%、58.04%、59.31%。

D 臂平均接纳 337.2 段，B 臂平均接纳 385.3 段，差 −12.5%。本次开发抽样超过 B 建议的 10% 差异阈值，正式量匹配按锁定的判据及全部正式名单和重复计算。实际拟合加开发预测共 169 秒，剔除首次 CUDA 启动后单次中位耗时 1.51 秒，90% 分位数 1.59 秒。

- `pilot_protocol.json` 记录输入散列、样本和训练配置。
- `developer_receipt.json` 记录开发对照、计数复核、训练耗时、分离的种子和抽块波动，以及名单和被试的观测波动。
- `fits.csv` 索引训练种子、权重散列和每次拟合耗时。`selection_and_acceptance.csv` 记录选块、可评分真值段数和各类伪标签接纳量。
- `subject_counts.csv` 提供逐人混淆矩阵与分数。`development_predictions.npz` 用 `record`、`epoch` 标识物理评分中心，每个权重文件的主名对应一条预测数组。类别依次为 W、N1、N2、N3、REM。

## 复跑

从本地实验根目录执行以下命令，使用带 CUDA 的 PyTorch 环境。首轮工作区资产目录沿用 `experiment3/whole_night_anchor_c/verify_handoff.py`。将 B Release 的 `b2_results.tar.gz` 解到 `output/whole_night_anchor_round2_c_20261201/b/experiment4/anchor_round2_b_20261201/`，`b2_calib_outputs.tar.gz` 解到其 `outputs/`，并按 Release 的 SHA256 清单核验两个归档。

```bash
python experiment3/whole_night_anchor_round2_c/run_development.py
python experiment3/whole_night_anchor_round2_c/finalize_development.py
```

正式拟合等待 C/D 用本联调方差更新功效回执并锁定名单、随机重复数、训练种子、量匹配判据和统计配置。独立评分还需锁定 HMC 质检标记的处理和评分交接。

[B 第二轮发布](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/b-anchor-round2-v01-20261201) · [D 独立队列和功效草稿](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/b5d15e5/experiment4/week4/anchor_r2_D_20261201)

[C 开发联调完整归档及 SHA256](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-anchor-round2-dev-v01-20261201)
