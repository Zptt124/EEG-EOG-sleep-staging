# ISRUC 第 I 组 09 特征与跨机复提交接

## 数据纳排与评估

C、D 在提取前共同锁定 82 晚主分析队列，41 晚进候选池、41 晚进独立评估池。另有 17 晚小量程记录，仅作额外评估，保留原始 µV。三套评估按同一批模型报告 41、17、58 晚。合并组先汇总混淆计数，再算 Macro-F1。三臂选块表与正式拟合的签出在跨机 9 段验收后进行。[C 签出](round4_inclusion_protocol_C_signoff.json) · [D 签出](https://github.com/Zptt124/EEG-EOG-sleep-staging/blob/4be53e676a126b6e0d0f05a6bcf1a15684a7617a/experiment4/week4/cd_context_20261129/round4_isruc/round4_inclusion_protocol_D_signoff.json)

## 09 特征

Sleep-EDF 历史训练缓存的首、下中位和末三段已回放，384 维全部逐位一致。ISRUC 适配沿用归档的 `transform_uv`、`gate_activations` 和 `pooled`。配置为 30k EMA、t=1、无噪、gate、1 秒标准差池化、最后三层，EEG 192 维在前，EOG 192 维在后。批次为 32 段，原始预处理输入为 float32、µV、100 Hz。全量 ZIP 按晚存放 `night_features/ISRUC_I_NNN.npy`，数组行号即 0 基物理段号。索引和特征包无分期标签。[历史回放回执](sleep_edf_replay.json) · [B 的预处理发布](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/b-isruc-I-prep-v01-20261129) · [09 原脚本](https://github.com/Zptt124/EEG-EOG-sleep-staging/blob/76779eac317b7d219da9c62841e184ecb08bc869/experiment4/week4/src/09_extract_shared_cache.py)

## D 异机复提

在 82 晚通过主分析质控的记录中按数值 ID 取首、下中位、末三晚，各取首、下中位、末完整段。`replay_9_manifest.csv` 给出段键、B 源 NPZ 的路径与散列以及批起点、长度和段内偏移。`replay_9_batches.npz` 提供这 9 段各自所在的原始 32 段批次（保留记录末尾的实际批长）。`replay_9_reference.npy` 是 C 生成的 9 × 384 float32 参考值。四个文件（包括提取回执）一起解压至同一目录。D 可对照 B 的原始 NPZ 重新读取指定批次，或使用包内对应原始预处理批次。

[下载复提输入、参考值和全量特征](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-isruc-09-features-v01-20261129) · [C 提取、本机复提和名单核验回执](round4_results/)

核对段键、顺序、维数和有限性，先查逐位相等。不同硬件的方案容差为每维 `|差| <= 1e-5 + 1e-4 * |参考值|`。回执记录逐位结果、最大绝对差和超限维数。以下命令也可用于检查交接包和本机环境。

```bash
python extract_09.py --archive /path/to/76779eac-checkout \
  --vendor /path/to/vendor/EEGDM --checkpoint /path/to/ckpt_step30000.pt \
  replay --package /path/to/unpacked-replay --receipt /path/to/replay-receipt.json
```

全量提取时使用同一组脚本、权重和依赖，将上述 `replay ...` 参数换成 `extract --release /path/to/B-release-files --signoff round4_inclusion_protocol_C_signoff.json --out /path/to/output`。B 发布目录需有四个 NPZ ZIP、`isruc_I_metadata.csv`、`SHA256SUMS.txt` 和 `release_assets_SHA256SUMS.txt`。
