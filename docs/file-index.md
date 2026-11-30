# 第二周新增入口（2026-10-27）

原第一周清单保留在下方。第二周以[WEEK2.md](weeks/week-02.md)、[公共协议v2](week2/protocol_v2.md)及[源PDF](week2/work_plan_W2_v1.1.pdf)为准。

- `docs/week2/github_audit.md`：与GitHub当前交付的差异、更新范围及限制。
- `docs/week2/budget_provenance.json`：固定来源commit与输入/输出SHA。
- `manifests/label_subsets_v1.csv`：B固定提交的原始v1逐字节副本。
- `manifests/label_subsets_v2.csv`、`label_counts_v2.csv`、`label_record_counts_v2.csv`：前5人label10及四档人数/夜晚/片段/类别统计，供B核验发布。
- `scripts/build_week2_budgets.py`及`tests/test_week2_budgets.py`：预算重建与隔离/错误检查。
- `reports/week2/README.md`及CSV：任务核查状态、实际run、指标、配对、资源、编码器、大产物、窗口及伪标签接口；空表不表示已有成绩。

# 文件清单:每个文件是什么、干什么用、给谁用

> A 整理,2026-10-18。仓库里所有文件的用途速查。逐段预测大表、完整运行记录与预处理数据
> 同时收录在 `experiment1/delivery-20261018/` 目录(见第三部分),与团队开发目录(`scripts/` 等)内容一致。

## 一、仓库文档与协作入口

| 文件 | 是什么 | 用途 | 给谁 |
|------|--------|------|------|
| `README.md` | 仓库总说明 | 课题目标、分工、共同协议、目录约定、当前状态 | 全组 |
| `docs/weeks/week-01.md` | 第一周工作清单 | 四个实验的检查项(勾选进度) | 全组 |
| `HANDOFF.md` | 交接登记表 | 每次交付的 commit/版本/run_id/位置登记 | 全组 |
| `CONTRIBUTING.md` | 协作规则 | 分支、PR、共用接口、提交前检查 | 全组 |
| `docs/templates/run-template.md` | 运行记录模板 | 每个 run 的 README 要填的字段 | 全组 |
| `docs/templates/predictions_val.template.csv` | 预测表表头模板 | 统一 11 列格式(sample_id..p_REM) | 全组 |
| `docs/templates/split_subjects.template.csv` | 划分表表头模板 | 统一 4 列格式 | 全组 |
| `docs/templates/protocol.example.yaml` | 配置示例(未定稿) | 团队待确认的配置模板 | 全组 |
| `.gitignore` | 忽略规则 | 原始数据/权重/运行目录不入库(交付包除外) | 全组 |
| `docs/file-index.md` | 本文件 | 全仓库文件用途速查 | 全组 |

## 二、A 的成果(交付包已在main,commit 02f120e)

### manifests/ — 版本化划分(交接点①)

| 文件 | 是什么 | 用途 | 给谁 |
|------|--------|------|------|
| `split_subjects.csv` | **真实划分 v1**(2026-10-18 00:52 发布,种子 42) | 78 人 → 54/8/16,按年龄分层;全组唯一依据,不再修改 | **B、C、D** |
| `dataset_manifest.csv` | 数据清单 | 153 晚的 record/subject/night/文件对应表 | **B、C、D** |

### scripts/ — A 的完整流水线

| 文件 | 是什么 | 用途 | 给谁 |
|------|--------|------|------|
| `download_data.py` | 数据下载 | 从 PhysioNet 公开 S3 桶下载 SC(国内快 ~600 倍),逐文件 sha256 校验 | 需要原始 EDF 的人 |
| `01_make_manifest.py` | 清单生成 | 从文件名生成 dataset_manifest.csv | 复现/审计 |
| `02_make_split.py` | 划分生成 | 按年龄分层划分 + 自检,可复现种子 42 的 v1 | 复现/审计 |
| `03_check_mne.py` | 数据检查 | 读 2–3 晚核对通道/采样率/标签,生成 preprocess.yaml | 复现/审计 |
| `04_preprocess.py` | 预处理 | 变长 hypnogram→30s 网格、截取、剔 M/?、存 npz;`--full/--missing` | **B、C**(数据重建) |
| `05_train_cnn.py` | 训练 | 小 CNN EEG/EOG 训练(结构/超参一致),含过拟合检查 | **B**(25% 标签复用) |
| `common.py` | 公共常量 | 路径、标签映射、sample_id 定义(被其他脚本 import) | 全组 |
| `metrics.py` | 指标计算 | Macro-F1、每类 P/R/F1/support、混淆矩阵 | 全组 |
| `evaluate.py` | **临时版**评估脚本 | 预测表→指标;B 官方版交付后弃用 | B(参考接口) |

### reports/ — 小体积结果汇总

| 文件 | 是什么 | 用途 | 给谁 |
|------|--------|------|------|
| `结果报告.md` | 实验①完整报告 | 指标、初步现象、交接状态、遗留注意 | **全组(复盘会)** |
| `run_index.md` | 运行索引 | run_id、成绩、预测表 sha256、交付包位置 | **B、D** |
| `data_checks.md` | 数据检查记录 | 完整性、对齐验证、类别分布、三个数据坑 | **B、C、D** |
| `preprocess.yaml` | 预处理协议定稿 | 通道/采样率/截取/标签/sample_id 规则 | **B、C、D** |
| `metrics_E1_EEG_label100_seed0_v01.json` | EEG run 指标 | Macro-F1 0.7645 等全部指标 | **D** |
| `metrics_E1_EOG_label100_seed0_v01.json` | EOG run 指标 | Macro-F1 0.6827 等全部指标 | **D** |
| `config_E1_*.yaml` ×2 | 两个 run 的配置 | 复现用(两模型仅通道与归一化参数不同) | B(复现) |
| `figs/`(7 张图) | 混淆矩阵、训练曲线、对齐检查图 | 复盘会展示、对齐验证证据 | 全组 |

## 三、交付包(完整分发版,含数据与运行记录)

[`experiment1/delivery-20261018/`](../experiment1/delivery-20261018/) —— 与 D 盘原交付包内容一致(不含各子文件夹的手动 zip 副本)。

| 路径 | 是什么 | 用途 | 给谁 |
|------|--------|------|------|
| `0_使用说明_先读我.md` | 交付包总索引 | 谁拿哪个文件夹、三个数据坑、版本约定 | **全组(先读)** |
| `1_全组共用_给BCD/` | 划分+清单+协议+数据检查(4 文件+说明) | 全组公共依据 | **B、C、D** |
| `2_预处理数据与脚本_给B和C/` | **153 晚 npz 数据(4.4GB)** + 脚本副本 + 说明 | 交接点③;拷到本地后脚本开箱即用 | **B、C** |
| `3_验证集预测_给D/` | 两个 predictions_val.csv(21,186 行)+ metrics + 说明 | 交接点⑤;sample_id 已对齐 | **D** |
| `4_结果报告/` | 结果报告 + 图表 | 复盘会材料 | 全组 |
| `5_运行记录_完整run文件夹/` | 两个 run 的完整 6 件套(含 best.ckpt、predictions) | B 引用 run_id;全组备查 | **B、全组** |

## 四、仓库里没有的东西(有意为之)

| 没有的 | 原因 | 去哪拿 |
|--------|------|--------|
| 原始 EDF(7.1GB) | 体积大;可一键重下 | `scripts/download_data.py`(S3 源,sha256 校验) |
| 主压缩包 zip | 与交付包内容重复 | 桌面 `睡眠/实验①交付包_20261018.zip`(2.09GB) |
| 各子文件夹手动 zip | 与交付包内容重复 | D 盘 `D:\实验①交付包_20261018\` |
| 团队工作文档 PDF / 聊天截图 | 内部资料 | 桌面 `睡眠/` 文件夹 |

## 五、B 的成果(分支 `feat/b-evaluation`,2026-10-22)

| 路径 | 是什么 | 用途 | 给谁 |
|------|--------|------|------|
| `src/evaluation/evaluate.py` | **官方评估入口 v1** | 预测表→Macro-F1/每类 P·R·F1·support/N1/混淆矩阵;可选按受试者 bootstrap 与配对差 | **全组** |
| `tests/test_evaluate.py` | 假数据检查(8 项) | 手算用例 + sklearn 交叉检查 + 格式校验;`python tests/test_evaluate.py` | 全组(改指标前先跑) |
| `scripts/06_make_label_subset.py` | 少标注名单生成 | 按训练受试者抽样,前 k 人嵌套 25%⊂50%⊂100%,输出统计 | A/C/D(复用名单) |
| `scripts/07_train_cnn_fewlabel.py` | 少标注 CNN 训练 | 复用 A 的 SmallCNN;只用名单内受试者;输出 run 六件套 | B(复现) |
| `scripts/08_summarize_fewlabel.py` | 对比与不确定性汇总 | 生成 `b_summary.md/csv` | B |
| `manifests/label_subsets_v1.csv` | **25% 名单(主,抽样种子 2024)** | 14/54 人;含 50%/100% 列 | **A/C/D** |
| `manifests/label_subsets_v1-s2025/s2026.csv` | 名单重复(抽样种子 2025/2026) | 仅用于估计名单抽样波动 | B |
| `reports/label_budget_v1*.md` | 各档类别数、实际人数、未标注对象 | 说明标签预算 | 全组 |
| `reports/b_summary.md` / `b_summary.csv` | 25% vs 100% 对比、区间、逐人、限制 | 复盘会 | 全组 |
| `reports/b_week1_review.md` | B 第 7 天复盘 | run_id、sha256、现象、障碍、下一步 | 全组 |
| `reports/b_recompute_check.md` | 官方 evaluate 重算 A 的 E1 | 与 A 临时版数值完全一致 | A、全组 |
| `reports/metrics_official_E1_*.json` | 官方版对 A 预测的指标(含 bootstrap) | 取代 A 临时版分数 | D |
| `reports/runs_E2/` | 6 个 25% run 的 config / metrics / README 副本 | 小文件追溯;完整 run 在 B 本地 `runs/` | 全组 |
| `reports/predictions_E2/` | 6 个 25% run 的验证集逐段预测(各 21,186 行)+ 说明 | 主结果为 sseed2024 两个;sample_id 与 A 的 E1 预测一致 | **D** |
