# 整夜锚点实验 · B 单块校准与强度验证

依据 11-30《整夜锚点实验工作安排》第 3 页。输入采用 A 的交付（分支 `feat/a-w4-anchor`，commit `1107d6b`）：

- 调试人员按 `roster_isolation.csv` 逐名单隔离：SC412、SC441、SC443、SC476 共 8 夜，每份名单可用 2–4 人、4–8 夜。
- 评估区取自 `night_masks.csv`：每夜 3 段，各 40 段。
- 调试夜上的候选块：A 的候选表只覆盖各名单的候选夜，所以 B 直接调用 A 的 `scripts/52_a_w4_anchor_plan.py` 里的几何函数生成。与 A 表中同一记录的 2,027 行比对，状态 0 处不一致（`outputs/prep_A/crosscheck.json`）。

在 A 交付之前，B 用自建的暂定输入（每份名单 58–60 个调试夜）先跑通流程并调参，结果在 [`results/provisional/`](results/provisional/)。两套输入的结论一致。

## 锁定配置

| 项 | 值 |
| --- | --- |
| 可训练参数 | 末层 `Linear(128,5)` 共 645 个；投影层和 GRU 冻结；eval 模式 |
| 优化器 | Adam（betas 0.9/0.999，eps 1e-8），每试一块都从 w0、全新状态开始 |
| 学习率 / 步数 | 3e-3 / 200 |
| 块内交叉熵 | 块内可评分中心取平均，标签平滑 0.1 |
| 回放交叉熵 | 权重 α = 1，每步回放批内取平均，不加平滑 |
| 参数惩罚 | λ = 0.01 × 645 个参数差值的平方和（含偏置） |
| 回放索引 | 每份名单每步从起点中心中按实际存在的阶段各抽 16 个（等额、有放回），PCG64(20261130 + 名单号)，用前 200 步 |

配置文件见 [`results/calibration_config.json`](results/calibration_config.json)，回放说明见 [`results/replay_meta.json`](results/replay_meta.json)。

**选择理由：** 50 步以后增益进入平台，各组合相差不到 0.3 pp，名单间 SD 为 3.7 pp。这一组在暂定输入（+7.99 pp）和正式输入（+8.31 pp）上都处在最高区；与暂定阶段选的 lr 1e-2、100 步相比，两套输入上都不低，末层改动也更小（0.85 对 0.94 倍 ‖w0‖）。

## 三种配置对照（正式调试夜）

先对每人合并该名单下各夜评估区的混淆计数，再算五类 Macro-F1（分母为零的类记 0）。名单内对人取平均，再对 26 份名单等权平均。

| 配置 | Macro-F1 | 相对未校准（pp） | 名单间 SD（pp） |
| --- | ---: | ---: | ---: |
| 未校准 | 46.99 | — | — |
| 单块校准，所有合法块的期望 | 55.30 | **+8.31** | 3.70 |
| 事后最佳单块（用调试评分区回看，仅作参考） | 68.77 | +21.78 | 5.56 |
| 预留区外全部合法标签校准 | 63.41 | +16.42 | 5.83 |

逐人结果（[`per_person_summary.csv`](results/per_person_summary.csv)，各名单平均）：

| 调试人员 | 名单数 | 未校准 | 单块期望增益 | 事后最佳单块 | 全部合法标签 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SC412 | 22 | 49.97 | +3.63 | +15.22 | +10.34 |
| SC441 | 24 | 48.97 | +8.52 | +22.22 | +15.19 |
| SC443 | 22 | 59.28 | +5.89 | +19.66 | +15.38 |
| SC476 | 23 | 29.94 | +15.29 | +30.50 | +25.28 |

逐名单、逐人的结果和各阶段支持数见 [`per_person_by_roster.csv`](results/per_person_by_roster.csv)。

## 分阶段召回变化（pp）

逐块在该夜评估区上计算后取平均（[`stage_recall_change.csv`](results/stage_recall_change.csv)）：

| 阶段 | 块内有该阶段 | 块内无该阶段 | 事后最佳单块 | 全部合法标签 |
| --- | ---: | ---: | ---: | ---: |
| W | +3.2 | −3.4 | +10.9 | +10.8 |
| N1 | +5.9 | +3.7 | +22.0 | −0.4 |
| N2 | +9.6 | −4.8 | +16.3 | +19.0 |
| N3 | +12.7 | +11.3 | +19.9 | +10.5 |
| REM | +35.8 | −1.0 | +42.9 | +29.0 |

## 需要组里注意

1. **两种参考收益都不小**（+16.4 pp 和 +21.8 pp），和安排里“两组参考收益都很小”的预期不同。可能的原因是基础模型只用起点 20 块（1,200 个标签）训练，对新人的夜晚欠拟合。未校准时，调试夜评估区的 REM 召回只有 29.8%（N1 为 30.3%），用全部合法标签校准后 REM 升到 68.5%；块内有 REM 时，REM 召回平均提高 36 pp。
2. **回放是必需的。** 不加回放时，单块期望增益最高 +7.7 pp，块内缺失阶段的召回下降 3 pp；暂定输入上下降 7–18 pp。α = 1 时缺失阶段召回没有下降（+1.4 pp），α = 3 则过度约束（+7.6 pp）。
3. **单块校准有约 30% 的块会让该夜评估区变差。** 块内阶段越多，增益越大：只含 1 个阶段的块平均 +1.4 pp，含 2 个以上阶段的块 +5～6 pp（夜级）。
4. **末层改动约为 ‖w0‖ 的 0.85 倍。** 如果需要更保守，λ = 0.1 可以把改动量降到约 0.43 倍，增益基本不变（+8.12 pp，lr 3e-3、200 步）。
5. **只有 4 个调试人员**，逐人增益从 +3.6 到 +15.3 pp 不等，所以名单间 SD 较大。暂定输入的 37 人结论与此一致（单块期望 +7.98 pp）。
6. **K1 口径：** 合法性判断沿用 A 的“特征连续段”口径。模型输入沿用 C 的物理邻段口径，特征取 C 的 `physical_context.npz` 和 D 的 w6 缓存的并集（两者在 110,460 个共同段上逐位相同）。这样调试夜评估区的可用中心比只用 w6 缓存多（例如 SC4121 是 120 段，A 表中为 98 段）。如果组会把 K1 改为纯物理位置口径（A 提到的另外 531 块），需要重跑。

## 其他核对

- **基础模型：** 每份名单用起点 20 块训练 K1 BiGRU，配置照搬 C 的 `train_bigru.py`。26 份名单的可评分起点中心全部包含在 C 的单元里，标签与 C 的 `train_y` 有 0 处不一致。名单号集合与 A 的 26 份可配对名单相同。
- **整夜标签：** 从 PhysioNet 的 Hypnogram.edf 逐段解析（已核对 SHA-256），与既有 NPZ 在 134,149 + 1,078 段上完全一致。SC4411 不在 C 的特征包里，它的记录长度取自 PSG 头部（Range 请求下载），特征来自 w6 缓存。
- **可复现：** 正式运行与网格中同一配置的结果一致（+8.307 pp）。

## 文件与复跑

```bash
python 01_prepare.py                                   # 整夜标签与暂定输入（需 xlrd）
python 01b_prepare_from_A.py --a-dir <A 交付目录> --a-script <A 的 52_a_w4_anchor_plan.py>
python 02_base_models.py                               # 26 份名单的基础 K1 BiGRU
python 03_replay_index.py                              # 固定回放索引（300 步）
python 04_calibrate.py --prep prep_A --lr 3e-3 1e-2 3e-2 --alpha 0 1 3 --lam 0 0.01 0.1 \
       --checkpoints 10 25 50 100 200 --tag A_grid
python 04_calibrate.py --prep prep_A --lr 3e-3 --alpha 1 --lam 0.01 --checkpoints 200 --final --tag A_final
python 05_report.py --tag A_grid
python 06_deliverables.py --final A_final --grid A_grid --grid-coarse "" \
       --eps-tags A_eps0 A_final A_eps0.2 --out results --config-name calibration_config.json --status "..."
```

`results/` 进 git。`outputs/`（基础模型、逐块结果、回放索引全表）放在 Release `b-anchor-calib-v01-20261130`。输入来源：Release `cd-context-readout-preflight-20261129`（`physical_context.npz`，sha256 `4993959e…`）、`d-w6-shared-cache-v01-20261126`（index sha256 `1ac6de0a…`，与 A 审计一致）、PhysioNet sleep-edfx 1.0.0。运行环境：torch 2.14.1，CPU，确定性算法。
