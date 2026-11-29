# 第三轮 C → D 交接

本轮比较 Sleep-EDF 开发集上新 V 与三段 k-center 的表现。C 负责三段 k-center 的 260 个 K1 BiGRU 拟合，使用 30 轮、head seed 0。两臂共用同一组 41,498 个评估中心。原 V、混合随机 R 沿用已归档的 seed 0 拟合。

C 在打开本轮混淆计数或预测前核验了 D 的 5,200 行选块、两种策略在名单 1 重复 1 的全部十步轨迹，以及训练缓存和评估索引。D 的分支记录显示其新 V 拟合先于 C 的签出完成，D 同时记录了签出前未计算比较。C 的正式拟合在运行锁提交之后启动。[D 的锁表与签出](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/5ddad3ab90269a6a980c065c1187ff9d0c71123a/experiment4/week4/cd_context_20261129/round3_context)

## 下载并复算

[下载 C 的数据和拟合 Release](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-cd-round3-ctxkcenter-v01-20261129)。包内 SHA256SUMS.txt 列出所有资产的散列。

- C_ctxkcenter_input.npz 是带固定评估中心的复跑输入，散列见 [运行锁](round3_C_D_signed.json)。
- C_round3_ctxkcenter_counts_seed0.npz 的 counts 轴为名单、重复、评估者、真值、预测。类别顺序为 W、N1、N2、N3、REM。
- C_round3_ctxkcenter_predictions_seed0.npz 的 pred 轴为名单、重复、评估中心。sample_id 对应最后一轴。
- C_round3_ctxkcenter_fits_seed0.zip 包含各单元的模型、预测、概率和计数。C_fit_manifest.csv 记录逐文件散列。
- [C 主表](round3_C_main_table.md) 包含主比较、次要比较、参照、稳健性和诊断。D 端按同一协议独立复算。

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

脚本重跑名单 1 重复 1、名单 30 重复 10，核对逐段一致率是否达到 99.9%，记录差异段数和 Macro-F1 差，并保存同序预测。两人核对主表、独立复算及跨机回执后进行结果签出。
