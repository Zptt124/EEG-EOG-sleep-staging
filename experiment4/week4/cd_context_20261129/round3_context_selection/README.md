# 第三轮 C → D 交接

本轮比较 Sleep-EDF 开发集上新 V 与三段 k-center 的表现。C 负责三段 k-center 的 260 个 K1 BiGRU 拟合，使用 30 轮、head seed 0。两臂共用同一组 41,498 个评估中心。原 V、混合随机 R 沿用已归档的 seed 0 拟合。

C 在打开本轮混淆计数或预测前核验了 D 的 5,200 行选块、两种策略在名单 1 重复 1 的全部十步轨迹，以及训练缓存和评估索引。D 的分支记录显示其新 V 拟合先于 C 的签出完成，D 同时记录了签出前未计算比较。C 的正式拟合在运行锁提交之后启动。[D 的锁表与签出](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/5ddad3ab90269a6a980c065c1187ff9d0c71123a/experiment4/week4/cd_context_20261129/round3_context)

## 下载并复算

[下载 C 的数据和拟合 Release](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-cd-round3-ctxkcenter-v01-20261129)。包内 SHA256SUMS.txt 列出所有资产的散列。

- C_ctxkcenter_input.npz 是带固定评估中心的复跑输入，散列见 [运行锁](round3_C_D_signed.json)。
- C_round3_ctxkcenter_counts_seed0.npz 的 counts 轴为名单、重复、评估者、真值、预测。类别顺序为 W、N1、N2、N3、REM。
- C_round3_ctxkcenter_predictions_seed0.npz 的 pred 轴为名单、重复、评估中心。sample_id 对应最后一轴。
- C_round3_ctxkcenter_fits_seed0.zip 包含各单元的模型、预测、概率和计数。C_fit_manifest.csv 记录逐文件散列。
- [C 主表](round3_C_main_table.md) 包含主比较、次要比较、参照、稳健性和诊断。D 端已独立复算。

## D 端跨机抽查

在使用 CUDA 的实验环境中，下载 C 的输入、逐段预测和运行锁。将以下文件路径指向实际下载位置。--c-src 指向同一版本的共享训练器目录，脚本会核对训练器和 ContextHead 的散列。[共享训练器](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/4074173aa68372f49faff9f7227c97d7f95c10f9/experiment3/context_readout_20261129)

```bash
python replay_spotchecks.py \
  --arm ctxkcenter \
  --input C_ctxkcenter_input.npz \
  --reference C_round3_ctxkcenter_predictions_seed0.npz \
  --lock round3_C_D_signed.json \
  --c-src /path/to/experiment3/context_readout_20261129 \
  --output D_replay_C_spotchecks.json
```

脚本重跑名单 1 重复 1、名单 30 重复 10，核对逐段一致率是否达到 99.9%，记录差异段数和 Macro-F1 差，并保存同序预测。本轮两组指定单元的跨机复跑均已完成。

## 第三轮结果签出

C 与 D 已核对全部五项比较。锁定的分析及稳健性指标一致，D 独立重抽的点估计和判读一致，95% 区间端点最大差约为 0.021 个百分点。双方跨机各复跑两个单元，每单元 41,498 个中心均逐段一致。

本轮已结束，按停止规则在这 16 名开发评估者上停止更换选块配置。[C 结果签出](round3_C_result_signoff.json) · [D 结果签出](https://github.com/Zptt124/EEG-EOG-sleep-staging/blob/48d953530aef40eaf797fadebef5818290a0277b/experiment4/week4/cd_context_20261129/round3_context/round3_D_result_signoff.json)
