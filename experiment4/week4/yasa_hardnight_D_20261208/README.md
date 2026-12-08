# YASA 新主线：固定标注预算下的逐晚校准与选片（D，2026-12-05 至 12-08）

课题问题：**每晚只标 60 段（约 30 分钟）的固定预算下，怎样选片、怎样用这些标签，才能改善强模型（YASA）在困难夜晚上的分期？**

- 强模型：YASA 0.8.1，`clf_eeg+eog_lgb_0.5.0.joblib`（sha256 `86d726a3…`），概率列统一为 W, N1, N2, N3, REM。
- 开发集：HMC-50（dev，50 晚）；8 套名单 01, 05, 09, 13, 17, 21, 26, 30；每晚 60 段。
- 校准：v02 引擎（Adam 3e-3，200 步，label smoothing 0.1，Sleep-EDF 回放 α=1，L2-SP λ=0.1），线性 `Linear(5,6)` 初始化为 [I|0]。
- 每一轮都先写预锁定（`prelock_*.md`），锁定后才读分数；脚本的 sha256 记在预锁定里，入库时已核对未变。
- **以下结论全部只来自 HMC-50 开发集**，外部确认（DOD）尚未进行，见 `external/`。

## 目录

| 路径 | 内容 |
|---|---|
| `dev_hmc/01_yasa_proba.py` | 生成 YASA 逐段概率（HMC dev + Sleep-EDF 回放夜，12-05） |
| `dev_hmc/calib/` | 第 0 轮：YASA 强起点上的 60 段校准，线性 + 只调偏置，并与 K1 对比（12-05） |
| `dev_hmc/fusion/` | 第 0b 轮：YASA + K1 融合校准（12-05，探索） |
| `dev_hmc/labelfree/` | 第 1 轮：免标签对照（12-07） |
| `dev_hmc/hardnight/` | 第 2 轮：困难夜晚筛查（12-08） |
| `dev_hmc/selection/` | 第 3 轮：选片方式（分层、块长，12-08） |
| `external/` | 外部确认包：`run_external.py` + `yasa_ext_common.py` + DOD 预锁定 + HMC 复现检查 |
| `logs/170–178、191–203` | 各轮日志（本地路径已替换成 `~`） |

每轮目录：`prelock_*.md`（方案）、脚本、`results_*.md`（中文结果）、`results/`（gate.json、summary.json 等小文件）。逐（名单, 晚）明细表在 Release 里。

> `dev_hmc/` 下的脚本依赖 D 本机的模块（如 `bsn_control/bsn_common.py`、K1 特征）和数据路径，入库时为保持 sha256 与预锁定一致没有改动，目录位置也和本机不同（本机 `02/03` 在 `yasa_start/` 根目录、`04_fusion.py` 在其子目录），**只作记录，不能直接在别的电脑上跑**。要在新数据上复现，请用 `external/`（不依赖本机模块）。

## 结果摘要（HMC-50 dev，8 套名单；Δ 为 Macro-F1 百分点，括号为按人 bootstrap 95% CI，10,000 次）

### 第 0 轮：YASA 强起点 + 60 段校准（详见 `dev_hmc/calib/results_calib_20261205.md`）

- 零样本整窗：YASA 68.28 vs K1 55.87（Y0 − K0 +12.41 [9.94, 14.95]，K1 seed 0–4）。
- 主比较 Y_D3 − Y0（三块覆盖 + 校准）：线性 +2.14 [1.03, 3.25]，只调偏置 +2.05 [1.49, 2.65]，均 `calibration_helps`。
- 线性校准下随机散点比三块高 +2.81 [2.06, 3.59]；只调偏置时只差 +0.23。K1 上"覆盖三块优于随机三块"在 YASA 上没有复现（+0.12 [−0.47, 0.69]）。

### 第 0b 轮：YASA + K1 融合（探索，详见 `dev_hmc/fusion/results_fusion_20261205.md`）

- 主比较 F_D3 − Y_D3（加 K1 输出概率）+0.04 [−0.63, 0.71]，`no_meaningful_increment`。
- 次要：FH（加 K1 隐层 128 维）FH_D3 − Y_D3 +1.22 [0.69, 1.75]，FH_SR − Y_SR +2.06 [1.54, 2.62]；只是提示，要成为结论需另做预锁定和外部确认。

### 第 1–2 轮：标签的作用与困难夜晚

困难夜晚 H = YASA 平均把握度最低的 13 晚（ceil 25%，不看标签），其余 37 晚为 E。

| 比较 | 全部 50 | 困难 H | H − E | 判读（τ = 1） |
|---|---|---|---|---|
| 剩余片段 Ylin_SR − L_SRC（60 段随机散点 + 线性校准 vs 免标签最好方法） | +4.00 [3.13, 4.89] | **+5.58 [4.09, 6.93]** | +2.14 [0.37, 3.83] | H 上 go |
| 整晚 AC_SR_lin − Def_U（散点+校准 vs 只把最不确定 60 段换成真值） | +1.79 | **+3.79 [1.53, 5.96]** | — | H 上 go |
| Ylin_SR − OR（oracle 先验） | +2.92 | | | 标签的作用超过"知道真实分期比例" |

- 免标签的先验估计方法在 YASA 上反而变差：BCTS-EM −15.8，BBSE −17.4（相对 L_SRC）。
- 整晚临床指标：各期分钟总误差从 112.9 分钟（Y0）降到 61.7 分钟（AC_SR_lin）。
- YASA 平均把握度和零样本 F1 的 Spearman ρ = 0.44（把握度能部分找出困难夜晚）。
- 探索性：AC_U − AC_SR 的 H − E 为 −2.38 [−4.12, −0.56]，提示困难夜晚上"挑最不确定的段"不如散点。
- 更正：12-07 写过的"标签≈先验估计、只 +1.2"只在 D3 三块布局 + 只调偏置时成立，不能推广到散点 + 线性校准。

### 第 3 轮：选片方式（掩码交集比较，相对 SR）

| 方式 | 全部 | 困难 H | 判读 |
|---|---|---|---|
| STR_eq_w（等额分层 + 逆概率加权） | −0.05 [−0.13, 0.03] | −0.18 | equivalent |
| STR_eq / STR_prop / STR_ney | +0.32 / +0.06 / +0.20 | +0.33 / +0.01 / +0.16 | 均 < 1 分 |
| B12x5（12 块 × 5 段） | −1.17 [−1.32, −1.03]，0/50 晚变好 | −1.28 | worse |
| B6x10 / B3x20 | −2.03 / −2.92 | −2.39 / −3.50 | worse |

- 分层抽样没有实质提升；"覆盖整晚越分散越好"非常稳定（块数每减半约掉 0.9 分）。
- 注意：各方式若用**自己的**剩余掩码比，分层会虚高约 1 分（稀有期段被标掉、剩下的变容易）；必须用掩码交集。

局限：单一开发集、单一强模型、没有实测标注耗时。

### 代码审计修订轮（12-08，详见 `external/results_audit_fix_20261208.md`）

外部代码审计指出 4 处问题（跨模型那一点本轮不做），核对后都属实，已修复或补做检验。原有结果 1,024 个数值不变。

- **免标签基线**：改用 33 晚回放夜的自然分布重新拟合后，BEM / BBSE 仍是 −14.8 / −17.6，阻尼 EM −10.7；容量对等的 L_SRC_lin −3.1（相对 Y0）。L\* 仍是 L_SRC。Ylin_SR − L_SRC_lin = +8.07 [6.99, 9.21]，说明收益来自目标标签，不是参数多。
- **远隔外推**：标签只在半夜里、评分离标签 ≥ 15 分钟时，Ylin_half − L_SRC = +1.81 [0.87, 2.76]，约为近邻口径的 45%；剩下的一半是近邻信息还是半夜之间分期比例的差异，本轮分不开。
- **困难夜晚改用 Hnt**（去转换期把握度）：C1 +6.17 [5.13, 7.23] 13/13，C2 +4.55 [2.59, 6.47]，都比 H 版更强。DOD 主定义已改为 Hnt。
- **块状标注整晚**：AC_B12x5_lin − Def_U，全部 +0.57 [−0.51, 1.66]（不确定），Hnt +3.13 [1.18, 5.11]；各期分钟总误差 74 分钟（Def_U 102，散点 62）。

### 代码审计第二轮（12-08，详见 `external/results_audit_fix2_20261208.md`）

- **C1 加 Y0 下界**：Hnt 上 Ylin_SR − L_SRC +6.17 [5.13, 7.23]、Ylin_SR − Y0 +7.01 [5.47, 8.59]，两个都过，仍是 confirmed。
- **不跨源的免标签先验校正**（YASA 原始概率 + 队列留一先验）：EM −5.88，阻尼 EM（A=120）−3.09，A=600 −1.06，全部不如零样本。**更正**：第一轮里 −15 分的量级主要来自 Sleep-EDF 与 YASA 训练源（NSRR）不匹配。
- **C7 改到 Hnt**：AC_B12x5_lin − Def_U +3.13 [1.18, 5.11]，过线。**C8 交互**：AC_U_lin − AC_SR_lin 的 Hnt − Ent −2.69 [−4.30, −0.94]（困难夜晚分散更好、简单夜晚挑不确定段更好），成立。
- **ALT4 四等分交替远隔检验**：Ylin_alt4 − Y0 +3.47 [2.60, 4.35]，保住近邻效应的 70%（HALF 为 60%）；相对 L_SRC 保住 58%（HALF 为 45%）。

## 外部确认包（`external/`）

- `run_external.py`：通用队列运行器。输入每晚一个 npz（`proba` [N,5] 列序 W..REM、`pred`、`y`，不可评分 −1，可选 `valid`），输出 C1–C5 判读、临床指标、分组结果。方法、随机数（SR 种子 `SeedSequence([20261205, 11, roster, rec_index])`，选片 `SeedSequence([20261208, id, roster, rec_index])`）、超参与 dev 三轮完全相同；`calibrate` 与 `f1_batch` 和 dev 版本逐字相同（AST 核对）。
- `make_hmc_inputs.py` + `hmc_check/`：D 用这份包在 HMC-50 上重跑，**所有 dev 均值与正式结果的最大差为 0，H 组完全相同**（日志 198）。
- `prelock_external_dod.md`：DOD 80 晚（DOD-O 55 + DOD-H 25）确认方案，**已锁定**，由 C 执行、D 复算。L\* 固定为 L_SRC；复现门槛 `--expect-zero 71.4274226154342`（C 的 `dod_calibration.json` → groups/all/zero_full/YASA）。**12-08 审计后两次修订**（文末"修订""修订二"两节）：困难夜晚主定义改为 Hnt（20 晚），回放改用 v02，命令加 `--lstar L_SRC`；C1 加 Y0 双下界，C6 改用 ALT4，C7 改到 Hnt，新增 C8。
- 审计第二轮：`prelock_audit_fix2.md`、`results_audit_fix2_20261208.md`、`audit2_hmc/`（HMC 上的 gate、summary、night_groups）。
- 审计修订轮：`prelock_audit_fix.md`、`results_audit_fix_20261208.md`、`make_replay_v02.py`（生成回放 v02，依赖 D 本机 K1 index）、`check_v1_keys.py`（核对原有结果不变）、`audit_hmc/`（HMC 上的 gate、summary、night_groups）。

### 需要的外部文件

| 文件 | 来源 | sha256 |
|---|---|---|
| **`yasa_sleepedf_replay_proba_v02.zip`**（v01 + 每晚 `y`；审计修订后 `--replay-dir` 必须用它） | Release `d-yasa-hardnight-v01-20261208` | `01e8443ea733561760f144e32d6456ee18a1847b65117b874dfb989eb3c8c0a6` |
| `yasa_hmc_audit_tables_v01.zip`（审计修订轮 HMC 逐行明细） | Release `d-yasa-hardnight-v01-20261208` | `3f2704f210baae884b77fa0fef6f412cd5a58b78aa9daf688a76c6d3c4d2f29b` |
| `yasa_sleepedf_replay_proba_v01.zip`（33 晚回放夜 YASA 概率；修订后已不能直接用于 `run_external.py`） | Release `d-yasa-hardnight-v01-20261208` | `e26d756fd6ca96151518726c1f1297007e20190da20da15ff5443ae222f875c1` |
| `yasa_hmc_dev_tables_v01.zip`（dev 三轮逐行明细 + HMC 检查） | Release `d-yasa-hardnight-v01-20261208` | `9e7b28ad9353e5f877e65901b0923dce951b98b1f7ce983210c9b95eb7a9489b` |
| `yasa_hmc_dev_tables_early_v01.zip`（第 0 / 0b 轮 calib、bias、fusion 的逐行明细） | Release `d-yasa-hardnight-v01-20261208` | `fdda85c39baa09d2c8ffa900cf78e98c0fc1b2df857b9c9538048ffb07692490` |
| `replay_index.csv.gz`（`--replay-index`） | B 的 Release `b-anchor-calib-v02-20261201` | `1932233dd16fcf3068f88885587c3f911d240828410f9eab539f9fa9d1e081ba` |

两个 D 的 zip 也登记在 `../registry/artifact_index_D.csv`。
