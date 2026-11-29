# Sleep-EDF 等权 V 无标签预检查

对 26 份历史起点名单各做 10 次配对选块。原 V 与等权 V 共用候选块、起点、时段配额、单段特征、目标段与随机位次。原 V 按目标段平均覆盖增益，等权 V 按每人的目标段先求均值，再按人平均。只使用 Sleep-EDF 训练池数据。原 V 的 260 条完整选块路径均与历史锁表一致。

| 指标 | 结果 |
| --- | ---: |
| 名单内平均替换数再跨名单取中位数 | 5.85 / 10 块 |
| 预检查工程门槛 | 2 块 |
| 每次配对平均替换数 | 5.83 / 10 块 |
| 平均覆盖人数，原 V / 等权 V | 7.49 / 6.67 |
| 平均覆盖夜数，原 V / 等权 V | 7.79 / 6.72 |
| 原 V 路径每步前 3 名共享 0 / 1 / 2 / 3 块 | 501 / 505 / 679 / 915 步 |

每份名单的目标段覆盖 10 人，缺席人数为零。原 V 单人权重为 6.21%–14.63%，等权 V 单人权重为 10%。详细权重、逐步排名、配对选块与构成见 [results](results/)。

按修订稿建议的 2 块门槛，C 的预检查结果达到 HMC 准备条件，待 D 独立复核。本轮未拟合分期模型，也未测量 HMC 或 ISRUC 的 Macro-F1。

## 复跑

在 `experiment4/week4/cd_context_20261129` 下运行。起点和配额来自 4074173 的 C/D 交接，补提特征来自 round 2 的本地 `entropy_supplement.npz`。补提缓存只使用与本轮起点或候选块匹配的键和向量。输入与输出的 SHA-256、种子及依赖版本见 [summary.json](results/summary.json)。[起点及配额](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/4074173/experiment3/context_readout_20261129) · [冻结 384 维完整缓存](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-w6-shared-cache-v01-20261126)

```bash
python equal_v_precheck/run.py \
  --candidates round2_baselines/frozen_candidates.csv \
  --anchors /path/to/anchor_blocks.csv --quotas /path/to/mixed_quotas.csv \
  --split ../../../manifests/split_subjects.csv \
  --cache /path/to/full --supplement /path/to/entropy_supplement.npz \
  --out /path/to/results
```
