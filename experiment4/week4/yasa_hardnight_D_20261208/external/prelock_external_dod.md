# 预锁定：YASA 困难夜晚逐晚校准的 DOD 外部确认（D 起草，C 执行）

- 状态：**已锁定**，2026-12-08（+08:00），D 起草。在 C 读出任何 DOD 校准分数之前生效。规则、方法、随机数、超参与 HMC 开发集三轮完全相同，只换数据。
- 执行：C。复核：D 独立复算。任何偏离（包括数据准备上的不同）都写在本文件末尾的"执行记录"里，不改主规则。
- 代码：同目录 `run_external.py` + `yasa_ext_common.py`。D 已在 HMC-50 上用这份代码复现开发集的正式结果（`hmc_check/`，见 README）。

## 1. 数据

- DOD 全部 80 晚：DOD-O 55 晚 + DOD-H 25 晚，与 C 的 `dod_external_C_20261203` 和 `seqsleepnet_yasa_20261204` 使用的晚完全相同。
- 真值：与 C 的 DOD 实验相同的共识标签；不可评分段为 −1。
- 评分窗口：每晚所有 `y >= 0`、信号有效、YASA 有预测的段（即 C 的"全部有效真值段"口径），按原顺序重新编号。DOD 没有关灯 / 开灯时间，所以不能用 HMC 的关灯窗口。
- YASA：0.8.1，`clf_eeg+eog_lgb_0.5.0.joblib`（sha256 `86d726a3…`），输入与 C 的 `external.py::dod_signal / yasa_predict` 完全相同。唯一改动：同时保存 `predict()` 返回的 `Hypnogram.proba`，列顺序统一为 W, N1, N2, N3, REM（参考 `../dev_hmc/01_yasa_proba.py::yasa_proba`）。
- 回放：B 的 `replay_index.csv.gz`（sha256 `1932233d…`）+ D 的 Release 里 33 晚 Sleep-EDF 回放夜的 YASA 概率（与 HMC 各轮相同，不重算）。

## 2. 方法（全部固定，不调参）

见 `run_external.py` 文件头。线性校准 = v02 引擎（Adam 3e-3，200 步，平滑 0.1，回放 α=1，L2-SP λ=0.1），每晚 60 段，8 套名单（01,05,09,13,17,21,26,30）。

- 免费方法：Y0、L_SRC、BEM、BBSE；OR（oracle）只作解释。
- 标注位置：SR（随机散点 40 组）、U（把握度最低 60 段）、STR_eq（等额分层 40 组）、B12x5 / B6x10 / B3x20（40 组）。
- 整晚：Def_U、AC_SR_lin、AC_SR_bias、AC_U_lin。
- **L\* 固定为 L_SRC**（HMC 上选定，DOD 上不重新挑）。

## 3. 困难夜晚

H = YASA 平均把握度（窗口内最大类概率的均值）最低的 ceil(25% × 80) = **20 晚**，其余 60 晚为 E。不看标签。另报 DOD-O / DOD-H 分组以及各组内的 H。

## 4. 判读（τ = 1 pp）

统计：每 (名单, 晚) → 名单等权 → 人；分组内对人重抽 10,000 次，PCG64(20261210)，95% 百分位；H − E 两组独立重抽。

| 代号 | 比较 | 确认条件 |
|---|---|---|
| **C1（主）** | 困难夜晚 H 上，剩余片段 **Ylin_SR − L_SRC**（Macro-F1） | 区间下限 ≥ +1 → `confirmed` |
| **C2（主）** | 困难夜晚 H 上，整晚 **AC_SR_lin − Def_U**（Macro-F1） | 区间下限 ≥ +1 → `confirmed` |
| C3 | C1 的 H − E | 区间下限 > 0 → 困难夜晚收益更大，得到复现 |
| C4 | B12x5 − SR（掩码交集，全部） | 上限 < 0 → "连成块会变差"得到复现 |
| C5 | STR_eq − SR（掩码交集，全部） | 区间在 ±1 内 → "分层没有实质提升"得到复现 |

其他判读标签：`equivalent`（区间在 ±1 内）、`helps_below_tau`（下限在 0 到 1 之间）、`worse`（上限 < 0）、`unresolved`。

探索性（只报告）：AC_U_lin − AC_SR_lin 的 H − E（HMC 上的提示：困难夜晚散点更好）、临床指标（各期分钟总误差、TST、WASO、REM 潜伏期）、Spearman（平均把握度 vs Y0、vs C1 的逐晚收益）、DOD-O / DOD-H 分组。

**论文表述约定**：C1 与 C2 都 `confirmed`，才写"外部数据确认"；只过一个就如实写过了哪个；都没过就写"开发集结果未能外推"。

## 5. 复现门槛（不过就停，不读分数）

1. `--expect-zero 71.4274226154342`：YASA 零样本逐人 Macro-F1 的 80 晚均值，必须等于 C 的 `dod_calibration.json` → groups/all/zero_full/YASA（±0.02）。
2. 每晚 proba 的 argmax 与 YASA `predict()` 逐段一致（脚本自动检查）。
3. 小试：`--records` 取 2 晚、`--rosters 1`，只看门槛与耗时。

## 执行记录（C 填写）

- 
