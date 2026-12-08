# 预锁定：代码审计修订轮（D，HMC-50 开发集，探索性；DOD 之前）

- 状态：**已锁定**，2026-12-08（+08:00），在任何修订后分数读出之前。起因是外部代码审计提出的 4 点（跨模型那一点按用户决定本轮不做）。
- 性质：HMC-50 开发集上的修订与补充检验；**同时决定 DOD 确认用的 L\* 和困难夜晚定义**（DOD 之前定，之后不改）。
- 代码：在 `run_external.py` / `yasa_ext_common.py` 原文件上加功能；原有输出（v1 部分）必须与 `hmc_check/summary.json` 逐键相同，否则停。
- 输入：HMC 每晚 npz 与 12-08 检查相同；回放夜改用 `yasa_sleepedf_replay_proba_v02`（在 v01 的每个 npz 里加 `y`：K1 index 里该段的 `y_true`，不在 index 里的段为 −1；proba/pred/valid/lo 与 v01 逐字节相同）。由 `make_replay_v02.py` 生成。

## 审计核对结果（锁定前已核对）

1. **属实**。BCTS、BBSE 的混淆矩阵 C 和 pi_s 都拟合在回放批上：每套名单 16,000 行，只有约 1,200 个不重复段（5 晚），被均衡成 5 类各 0.2；不重复段里 N3 只占 2–11%。b_bcts 的 N3 项在名单间从 +0.47 漂到 −1.82。BEM −15.8、BBSE −17.4、LP_SR 的结果都受此影响。另外 L_SRC 只有 5 个参数，Ylin 有 30 个，容量不对等。
2. （跨模型）本轮不做。
3. **属实，需要检验**。YASA 特征含 2 分钟和 7.5 分钟滚动窗；60 个散点平均间隔约 7 分钟，d1（±1 段）掩码下几乎所有剩余段都在某个标注段的滚动窗内。
4. **属实**。H 漏掉零样本最差夜 SN071（Y0 45.6），并收进了 SN068（Y0 81.8，Ylin_SR − L_SRC −0.63）；Hnt 抓到 SN071、剔掉 SN068，开发集上 Hnt 的 C1 为 +6.17 [5.16, 7.19]，13/13。
5. **属实**。整晚只放了 AC_SR_lin / AC_U_lin / AC_SR_bias / Def_U，没有块状标注的整晚结果。

## 修订内容

### A. 免标签基线重做（第 1 点）

- **自然源分布拟合**：把 33 晚回放夜在 K1 index 窗口内、信号有效、有标签的全部段（47,072 段，自然比例 W .405 / N1 .103 / N2 .302 / N3 .057 / REM .133）合在一起，拟合一次 BCTS（T, b）、pi_s 和混淆矩阵 C（BCTS 后 argmax × 真值，联合归一化），所有名单共用。
- 新方法（后缀 `_nat`）：`BEM_nat`（EM 先验校正）、`BBSE_nat`、`MAPEM_nat`（阻尼 EM：先验更新为 (Σr + A·pi_s)/(N + A)，A = 120 段，即 1 小时伪计数）、`LP_SR_nat`（60 个散点标签的计数 + 5·pi_s 伪计数估计先验，再做先验校正；属于用标签的方法）。
- **`L_SRC_lin`**：与 Ylin 同样的 `Linear(5,6)`、同一 v02 引擎、同一名单回放与 L2-SP，**目标标签数为 0**（只用源域回放训）。与 Ylin 的唯一差别就是有没有 60 个目标标签，容量对等。
- 原 v1 方法（BEM、BBSE 等，回放批拟合）原样保留，用于复现与对照。

### B. 远隔外推检验（第 3 点）

- 每晚评分窗口对半分（mid = ⌊N/2⌋）。折 A：60 个随机散点只在前半夜，评分在后半夜且离分界 ≥ 30 段（15 分钟）；折 B 反过来。每折 20 组，共 40 组，种子 `SeedSequence([20261209, 31, roster, rec_index, fold])`。所有评分段离任何标注段都 ≥ 15 分钟，超出 YASA 7.5 分钟滚动窗的覆盖范围。
- 臂：`Ylin_half`、`Ybias_half`（同一引擎），以及免标签臂 Y0、L_SRC、L_SRC_lin、OR、`*_nat`，都在同一远隔掩码上评分。
- 注意：标签只来自半夜，会遇到前后半夜分期比例不同的问题（N3 多在前半夜、REM 多在后半夜），所以这是**偏严格**的检验。
- 判读（探索性）：`Ylin_half − L*`、`Ylin_half − OR`、`Ylin_half − Ybias_half` 的区间下限 > 0，就说明 Ylin 学到的东西能外推到 15 分钟以外，不是只靠近邻；同时报告它和近邻版（d1 掩码下 Ylin_SR − L*）的比值。

### C. 困难夜晚定义（第 4 点）

- 输出同时给 H（平均把握度）和 **Hnt**（只用非转换期段：预测与前后两段都相同），各取最低 ceil(25%)。分组 H/E、Hnt/Ent 都报告，H − E、Hnt − Ent 都报告。
- **DOD 的主定义改为 Hnt**，H 降为次要。理由：开发集上 Hnt 抓到了最差夜、去掉了假阳性。这个选择是在开发集上做的，DOD 用来确认。

### D. 块状标注的整晚结果（第 5 点）

- 新增整晚臂 `AC_B12x5_lin`、`AC_B6x10_lin`、`AC_B3x20_lin`（标注段换成真值，其余用对应块布局的线性校准），报告相对 Def_U 和 AC_SR_lin 的 Macro-F1、κ，以及临床绝对误差（各期分钟总误差、TST、WASO、REM 潜伏期）。

## L\* 的选择（本轮在 HMC 上定，DOD 不再挑）

- 候选：L_SRC、L_SRC_lin、BEM_nat、BBSE_nat、MAPEM_nat。
- 规则：HMC 全部 50 晚、SR d1 剩余掩码上，相对 Y0 的 Macro-F1 平均提升最大的那个就是 L\*。若最大者与 L_SRC 的差 < 0.1 分，仍用 L_SRC（不为极小差距改口径）。
- 选定后写进本文末尾，并在 `prelock_external_dod.md` 的修订记录里写明。

## DOD 主比较（修订后，替换原 C1/C2 的分组与基线）

- **C1**：Hnt 上，剩余片段 Ylin_SR − L\*，下限 ≥ +1 → confirmed。
- **C2**：Hnt 上，整晚 AC_SR_lin − Def_U，下限 ≥ +1 → confirmed。
- 原 H 版、L_SRC 版照常报告，作为次要比较。C3–C5 不变；新增 C6（远隔检验 Ylin_half − L\*，全部 80 晚，下限 > 0 → 复现）、C7（AC_B12x5_lin − Def_U，全部，下限 ≥ +1 → 折中块长在整晚上也胜过纯替换）。

## 复现门槛

1. v1 部分：新 summary 里原有的每个键与 `hmc_check/summary.json` 完全相同（最大差 0）。
2. 回放 v02 的 proba/pred/valid/lo 与 v01 相同；y 在回放批的 16,000 × 8 行上与 replay_index 的 stage 完全一致。
3. 小试：`--records` 2 晚、`--rosters 1`，只看门槛与耗时。

## 锁定记录

- 回放 v02：`make_replay_v02.py`，日志 199：33 晚，47,072 个有标签有效段；128,000 行回放批 y 与 stage 完全一致。
- 小试（日志 200）：SN002、SN013，名单 01；门槛通过（YASA 零样本 68.2801），9.5 秒；自然源拟合 T=1.0887。没有读任何修订后的分数。（日志 200 第一次因环境里没有 torch 失败，换 eegdm 环境重跑，同一编号。）
- 正式运行前 sha256：`run_external.py` 175fef61030c4034bae06d7da20230ed571f3c9155dbd55458ab230cc49b790c；`yasa_ext_common.py` bca8571d53db023f2b68b9a10d5f8377d9ea4797ace613b5d8c4448ea1c761f5；`make_replay_v02.py` b1f9f6b4e82c6be4b07ffbb7e6febfadbdc8156046f191cf17bdb4ac59e41bf4；
- 正式运行：日志 201，356 秒。v1 部分 1,024 个叶子键与 `hmc_check/summary.json` 完全相同（`check_v1_keys.py`，0 处不同）。
- **L\* 选定：L_SRC**（全部 50 晚 SR d1 相对 Y0：L_SRC +0.96，L_SRC_lin −3.12，MAPEM_nat −10.70，BEM_nat −14.81，BBSE_nat −17.58）。DOD 用 `--lstar L_SRC`。
