# 实验A｜整夜锚点周：名单、候选与评分掩码（2026-11-30）

任务书《整夜锚点实验_四人工作安排》A 线交付。构建脚本 `scripts/52_a_w4_anchor_plan.py`，
交叉核对 `scripts/53_a_w4_anchor_crosscheck.py`，锁 `audit.json`。

## 交付文件

| 文件 | 内容 | 连接键 |
| --- | --- | --- |
| `people.csv` | 16 名开发评估者（dev8 + pretrain_eval8）、各名单起点人员并集、新人并集、调试人员、held-out；逐人记录数、合格夜数、名单出现次数（一人一行，角色可叠加） | subject_id |
| `roster_isolation.csv` | 26 份名单的隔离核对：起点/新人与评估者、held-out 无交集；逐名单可用调试人员 | roster |
| `candidate_blocks.csv` | 逐夜候选块：名单、受试者、记录、块号、起止 epoch、候选状态（valid / excluded_anchor_overlap / excluded_k1_reserve）、块内特征覆盖数 | (roster_id, record_id, block_id) |
| `night_masks.csv` | 每晚评分掩码与核对：窗口、三分段界、三个预留区（各 40 段）、可用物理特征范围、候选数与评分区中心数、排除原因与索引标志 | (roster_id, record_id, night_source) |
| `audit.json` | 规则、种子与输入输出 SHA-256、假设、K1 缺口敏感性、HMC/SHHS 待查登记 | — |
| `crosscheck.json` | 与 C 锁定元数据的 74 条逐项核对 + 独立重推导不变量自检 | — |
| `candidate_blocks_evaluator.csv` | **评估者夜候选补表（v03）**：32 晚、3,296 块（合法 2,240），规则同 v02，供 C 的块外评分与覆盖分查询（B 复核提出；评估者夜不参与任何训练） | (record_id, block_id) |

## 关键口径

- **夜间窗口**：SC-subjects.xls（SHA `93d65494…`）LightsOff 对齐；关灯后首个完整 epoch 起，
  最多 9 小时，截于记录末尾；跨午夜沿 PSG 时间轴（`% 86400`）。窗口重算与 C 锁定的
  `recording_metadata.csv` 74/74 逐项一致。
- **候选块**：60 段（30 分钟）、起点步长 10 段（5 分钟），块号 = (start−first)//10+1。
  排除规则：与起点块重叠 → `excluded_anchor_overlap`；候选中心 K1 输入与预留中心 K1 输入
  相交 → `excluded_k1_reserve`；其余 `valid`。共 40,097 行，valid 24,219（v02）。
  每行附 `n_epochs_in_cache`（块内 60 段中有缓存特征的段数）。
  **特征覆盖注意**：9 小时窗口比缓存的"入睡前 30 分~醒后 30 分"裁剪范围长，
  350/390 个候选夜在窗口首尾缺特征（`index_partial`）；valid 候选里 8.0%（1,973 块）
  完全没有缓存特征、8.5%（2,099 块）部分覆盖（0<n<60）——C 侧按块读取校准标签与
  特征、计算覆盖分时须参考 `n_epochs_in_cache` 与 night_masks 的 `cache_epochs_in_window`。
- **评分区**：9 小时窗口三等分，每分段中点前后各 10 分钟（40 段，左闭右开），三个区。
  评估者与调试夜的评分掩码 = 区内特征 epoch（主比较），区外并列报告；候选夜行同样给出
  区内特征数（`scoring_center_count`）。截于记录末尾的夜（2 条记录）按实际窗口长度等分。
- **K1 输入（v02）**：中心及前后各 1 段（3 段输入），依据 C/D 联合实验发布
  `cd-context-readout-preflight-20261129` 的 k1_neighbors.csv（prev/next = 中心±1，
  物理邻段）；**k1_physical：中心读 c−1/c/c+1，只在记录两端夹取**，不按特征缓存段
  断开。v02 修复：评估区落在 w6 缓存范围外时，v01 特征连续段口径算不出 K1 输入、
  漏检直接重叠（531 块应多排除，其中 **394 块直接压在评估区上**——与 B 的
  `a_valid_excluded_by_physical_k1.csv` 逐块一致）。C 的特征包补齐这些段后，用旧表
  校准会读到评估区标签（泄漏），请以 v02 表为准。修复清单 [k1_physical_fix.csv](k1_physical_fix.csv)。
- **名单**：上一轮关灯窗口 26 份可配对名单及其 15 个（人员, 记录）候选夜单元；4 份退出
  名单与原因见 audit.json。
- **调试人员**：SC441、SC476、SC412、SC443（训练池内、排除 16 评估者、≥2 个有窗夜，
  按名单出现次数最少优先选取，各只出现在 2–4 份名单，最大化逐名单可用性）。
  严格全隔离（额外排除全部名单人员）仅 0 人可用，故采用**逐名单隔离**
  口径：roster_isolation.csv 给出每份名单可用的调试人员。
- **HMC/SHHS**：仓库与桌面均无 HMC 原 50 人名单原件，登记为待查（audit.json
  `hmc_shhs`），需向课题存档索取后补核。

## 复算

```bash
.venv-eegdm 解释器，python 3.11 / numpy 1.26.4 / xlrd
python scripts/52_a_w4_anchor_plan.py --xls <SC-subjects.xls> \
  --index cache/w1_temporal/w6_d_main30k_l10_12_v01/W6_D_main30k_l10_12_v01/index.csv \
  --out experimentA/w4_anchor_20261130
python scripts/53_a_w4_anchor_crosscheck.py --xls <SC-subjects.xls> \
  --index cache/w1_temporal/w6_d_main30k_l10_12_v01/W6_D_main30k_l10_12_v01/index.csv \
  --plan experimentA/w4_anchor_20261130
```
