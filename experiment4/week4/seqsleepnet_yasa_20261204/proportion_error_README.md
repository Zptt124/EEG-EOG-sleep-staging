# 睡眠分期占比误差补充分析（冻结预测）

在原四臂实验的同一批评分片段上，补算各睡眠期占比的绝对误差，与逐期 F1 对照，检查同样的 30 分钟标注换一种分配方式后，哪些阶段分得更准、哪些阶段占比估得更准。

## 1. 问题与指标

- **主指标**：共同评分时段内各期占比的平均绝对误差（pp）。对每个配对、每个阶段 s：
  - 占比绝对误差 = 100 × |P_s − T_s| / N
  - 有符号占比误差 = 100 × (P_s − T_s) / N（正值 = 高估，仅作解释列）
  - 逐期 F1 = 200 × 正确段数 / max(T_s + P_s, 1)（分母零类按原评分器计 0）
  - N 为该配对共同掩码内有效真值段数，T_s / P_s 为掩码内真值 / 预测段数
- **主对比**：覆盖三块减随机单块 D−A，**先按配对算差值再汇总**。占比 MAE 差值为负 = 误差下降；逐期 F1 差值为正 = 提高。
- **主口径**：原四臂共同掩码，排除四臂标注并集及两侧各 15 分钟（各 30 epoch），并排除不可评分 epoch；另加算 Δ=0 分钟敏感性（附表）。
- **模型**：K1 四臂（A/B/C/D）与零样本 YASA（固定模型，每次按该次四臂共同掩码评分；仅重抽受试者，不把缓存里的重复种子当独立模型）。SeqSleepNet 四臂一并计算，作为辅助。

## 2. 与 mask_kappa.py 的关系

完全复用 `mask_kappa.py` 的选块与配对（`placements` / `blocks_and_pairs`）、共同掩码（`excluded`）、码前缀（`prefix` / `count_prefix`）与审计口径。每晚先核验：

- 掩码真值计数 = 原四臂分片审计的 `truth_support`；
- 保留段数直方图 = `retained_hist`；
- 用同一批混淆矩阵复算的原评分器 Macro-F1 = 原分片 `macro`（atol 1e-8）。

任何不一致直接报错退出。聚合顺序：**每晚先按配对平均 → 八套固定名单平均 → 受试者等权 → 五个 K1 种子平均**；DOD 合并按 55/80、25/80 固定权重。95% 区间复用 `zero.bootstrap` 的受试者与 K1 种子重抽，DOD 按队列分层。

## 3. 输入依赖（开工前与 C 对齐本机路径）

| 输入 | 位置 |
|---|---|
| 四臂选块与配对 | `calibrate.placements(cohort)`（HMC 取历史分片，DOD 取 `selected_before_labels.json`） |
| K1 四臂逐段预测 | `EEG_PROJECT/output/c_strong_layout_20261203`（HMC）或 `output/c_dod_external_20261203`（DOD）下 `shard_{名单:02}_{种子}.npz` |
| SeqSleepNet 四臂预测与审计 | `EEG_SEQ_RUN/{cohort}_four_arm/shard_{名单:02}_{种子}.{json,npz}` |
| HMC 真值与窗口 | `EEG_PROJECT/output/c_strong_start_20261201/features/{夜}.npz` |
| HMC YASA 零样本 | `EEG_SEQ_RUN/hmc_features/{夜}.npz` 的 `predictions`（第 11 行起） |
| DOD 真值与零样本 | `EEG_SEQ_RUN/dod_cache_{种子}/{夜}.npz` 的 `y` 与 `zero`（并核对 YASA 行跨种子缓存一致） |

GitHub 上只有汇总 JSON，**取绝对值需要配对粒度的预测缓存**；手上只有汇总混淆矩阵时，先找 C 取对应预测缓存。

## 4. 运行

```bash
export EEG_PROJECT=<项目绝对路径>
export EEG_SEQ_RUN=<本地写入目录>          # 与 mask_kappa 同一套
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd experiment4/week4/seqsleepnet_yasa_20261204

python proportion_error_selftest.py        # 合成数据全量自检（无需真实数据）

python proportion_error.py hmc pilot       # HMC 小试：SN086/SN140、名单01、种子0
python proportion_error.py hmc run         # 分片可加 --worker i --workers k
python proportion_error.py hmc report
python proportion_error.py dod run         # HMC 确认输出后同一流程
python proportion_error.py dod report

python proportion_error_report.py hmc dod  # 表格 md + 长表 CSV
python proportion_error_plot.py hmc dod    # 占比 MAE 对比图（含 D−A）
```

输出全部在独立目录 `EEG_SEQ_RUN/proportion_error_20261206/`（与旧的 κ 分片隔离，不会触发原脚本的跳过逻辑）：

| 文件 | 内容 |
|---|---|
| `{cohort}_pilot.json` | 小试两晚、逐配对直数与前缀和逐项核对通过后的记录 |
| `{cohort}_shard_{名单:02}_{种子}.json` | 逐晚：各臂 / YASA 的占比 MAE、有符号误差、逐期 F1（真值支持口径）、`present_pairs`、保留率、空掩码数 |
| `{cohort}_summary.json` | 分队列（HMC-50 / DOD-O / DOD-H / DOD 合并）汇总与 95% 区间；含名单数、种子数、分片数、空掩码总数、逐期有效配对总数与缺失受试者记录 |
| `{cohort}_proportion_tables.md` | 主表（Δ=15）+ D−A 表（K1 / SeqSleepNet）+ 逐期 F1 表（含有效配对总数）+ Δ=0 附表 |
| `{cohort}_proportion.csv` | 长表，供画图与进一步核对 |
| `{cohort}_interpretation.md` | 结果解读草稿（逐期 D−A 方向、区间是否含 0、与 F1 的一致性、YASA 绝对值对照） |
| `{cohort}_{组}_delta{隔离带}_proportion.png` | 面谈图：上 = 各期占比 MAE（K1 四臂实心 + YASA 空心），下 = K1 的 D−A 差值（负 = 误差下降，蓝；正 = 上升，红） |

YASA 的 D−A 在构造上恒为 0（同一批预测、同一配对掩码），因此只报绝对值，不进 D−A 表与图。

## 5. 缺类与空掩码规则

- 某期真值占比为 0 时**仍进入 MAE**（错误预测成该期的比例就是误差）。
- 逐期 F1 附表沿用原四臂表的**真值支持规则**（只对 T_s > 0 的配对平均），并在表中标明该期有效配对总数（`present_pairs` 全层次合计）。
- 空掩码（N = 0）记缺失并报告次数（`empty` / `empty_pairs` 全层次合计），不进入平均；整夜全空导致夜间均值为缺失时，该受试者从对应指标中剔除并记入 `dropped_subjects`，不会中断整队汇总。
- 占比误差在 0–100 pp 内逐对断言；D−A 符号解释由自检中的定向构造逐项验证；掩码几何越界（选块起点超出夜长）会在 `excluded()` 后立即以明确报错指出。

## 6. 验收记录

1. **HMC 小试**：SN086、SN140、名单 01、种子 0，首/中/尾三个配对布尔掩码直数与前缀和逐项核对（`night(..., pilot=True)` 内置），全量配对核对由 `proportion_error_selftest.py` 的独立直数实现覆盖。
2. **对齐原结果**：掩码保留段数与五期真值计数、同掩码 Macro-F1 复算（每晚断言，见第 2 节）。
3. **全量**：HMC-50 → DOD（55/25 分开报告 + 合并）；分片处理不常驻内存；结束后记录人数、名单数、种子数、空掩码数与缺失受试者（写入 summary 的 `participants` / `rosters_used` / `seeds_used` / `empty_pairs` / `dropped_subjects`）。
4. **面谈交付**：主图 + 逐期 F1 表 + 脚本 + 汇总 CSV/JSON + 结果解读（见第 4 节输出）。

## 7. 汇报句式

> 在原实验的同一批评分片段上，我补算了各睡眠期的占比绝对误差，并和逐期 F1 对照，检查同样的 30 分钟标注换一种分配方式后，哪些阶段分得更准，哪些阶段的占比估得更准。
