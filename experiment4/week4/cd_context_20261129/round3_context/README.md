# 第三轮 · 三段上下文覆盖选块 · D 的选块锁定与签出

依据修订版实验安排（2026-11-29 14:11 PDF）。

- 两个新臂的选块已锁定：`context_blocks.csv`（新 V = ctxcoverage，三段 k-center = ctxkcenter；26 份名单 × 10 次 × 2 臂 × 10 块 = 5,200 行），SHA-256 `9d694700b1941e00fb0219f45c34dff1e5965dd863de66f1e8ccbf766b420bd6`。种子：新 V 2026112941，三段 k-center 2026112942；目标子样本沿用 2026112921。
- 三段相似度实现：u_i = [0.5·z_(i−1), √0.5·z_i, 0.5·z_(i+1)]，s = u_i · u_j，与 0.25 / 0.5 / 0.25 加权的三个位置余弦相似度完全等价；物理邻段，记录两端夹取；`16_lock_context.py`。
- 审计：三段 k-center 无回退、无距离并列，平均每步跳过 0.29 个无法改善的最远目标。来源构成：新 V 原夜 0.85 / 另一夜 3.51 / 新人 5.64，7.59 人，7.91 夜；三段 k-center 1.62 / 3.60 / 4.78，6.61 人，7.30 夜。
- 三段邻段补提：只缺 1 段（SC4742 第 2092 段），已用同一 checkpoint 补提。
- 预先指定的抽查单元：两臂各取名单 1–重复 1、名单 30–重复 10。
- 原 V、R 的复用凭据（选块、有效监督中心、评估索引、K1 配置的散列）写在 `round3_signoff_D.json`。
- 新 V 输入缓存：260 个单元，SHA-256 `92a4c954a77954dc4b664bf287e5bc1ce8f0e4ea16cbae9b4dab3e2a09f32d4f`（C 的 `make_d_input.py`；无缺失邻段）。新 V 拟合已开始，签出前不出分。
- **D 签出**：`round3_signoff_D.json`。待 C 核对与批准；签出前不计算任何新比较。

## 新 V 拟合（已完成，签出前未出分）

260 个 K1 BiGRU 拟合（seed 0）已完成，无错误。Release [`d-cd-round3-ctxcoverage-v01-20261129`](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-cd-round3-ctxcoverage-v01-20261129)：逐评估者混淆计数 `D_round3_ctxcoverage_counts_seed0.npz`（轴：名单、重复、评估者、真值、预测）；带评估中心 ID 的逐段预测 `D_round3_ctxcoverage_predictions_seed0.npz`（按锁定的 41,498 个中心对齐）；全部拟合与可复跑输入。
