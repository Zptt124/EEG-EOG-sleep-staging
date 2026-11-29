# ISRUC 三臂锁表复算与 K1 拟合

C 独立重建了候选网格和目标子样本。名单 1、第 1 次的 V、k-center、R 三臂共有 30 块，全部对上 D 锁表。V 和 k-center 的逐步顺序也一致。全表 780 个单元通过块数、配额和起点隔离检查。[C 选块签出](C_arm_lock_signoff.json) · [复算回执](C_first_units_receipt.json) · [D 选块锁表](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/197e83910dad3b21b6f4566a69fcb2ca8ae22797/experiment4/week4/cd_context_20261129/round4_isruc/arm_lock)

## 冻结输入

在同一晚的完整物理段网格上取中心段和左右各一段。邻段在记录两端夹取。训练中心来自该名单的 20 个起点块及该臂的 10 个追加块，按记录和物理段号排序，保留专家 1 可评分中心。评估中心按关灯至开灯的半开区间取专家 1 可评分段。41 人主评估组和 17 人小量程组共用每个已拟合模型。候选池与评估者人员隔离。

训练沿用共享 K1 读出，head seed 0、30 轮。构建输入时使用 4074173 的 `train_bigru.py` 及同一提交的 `scripts/13_context_head.py`。把 D 锁表、锚点、名单和两份纳排签出按 `verify_arms.py` 参数提供，再运行：

```bash
python fit_isruc_k1.py --trainer /path/to/4074173/experiment3/context_readout_20261129/train_bigru.py \
  prepare --d-lock /path/to/d-lock --features /path/to/C-features --release /path/to/B-release \
  --inclusion ../round4_inclusion_protocol_C_signoff.json \
  --c-arm-signoff C_arm_lock_signoff.json --out /path/to/prepared
```

输入回执登记评估索引、输入 NPZ、适配脚本和共享训练代码散列。主区间使用单一 41 人评估池，名单和评估者在两臂间共同重抽，名单内的试次由两臂独立重抽。正式比较用 10,000 次和统计 seed 0。模拟计数回执用于开跑前检查门槛和零效应覆盖率。

## 正式拟合

双签记录绑定 `arm_blocks_sha256`、`evaluation_index_sha256`、`fit_input_sha256` 和 `adapter_sha256`。`approved_by` 下记录 C、D 各自的签出，两方的 `approved` 均为 `true`，`scores_seen` 为 `false`。先核对签出，再启动：

```bash
python fit_isruc_k1.py --trainer /path/to/4074173/experiment3/context_readout_20261129/train_bigru.py \
  run --input /path/to/prepared/fit_input.npz --receipt /path/to/prepared/fit_input_receipt.json \
  --joint-lock /path/to/joint-lock.json --out /path/to/C-fits --role C
```

C 运行 V 和 k-center，D 用同一入口设置 `--role D` 运行 R。每个单元的预测数组沿用共同评估中心索引。混淆计数保留每位评估者，合并组汇总计数后再算 Macro-F1。

## 结果与独立复算

三臂结果汇总时，`report_isruc.py` 逐单元核对预测、评估中心索引和逐人混淆计数。三臂计数包的轴依次为臂、名单、重复、评估者、真值、预测。评估角色和起点人员也在包内。D 可按 `evaluation_roles` 取主评估的 41 晚进行独立复算。17 晚和 58 晚另报沿用同批拟合的描述性点估计。

[主表](results/main_table.md) · [逐拟合散列](results/fit_manifest.csv) · [双签记录](https://github.com/Zptt124/EEG-EOG-sleep-staging/blob/0a660d7f1f7ff5a69b003207a8281d1a3710c5fb/experiment4/week4/cd_context_20261129/round4_isruc/formal/joint_formal_fitting_lock.json) · [C 拟合、预测与三臂计数下载](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-isruc-V-kcenter-fits-v01-20261129)

C 侧另用独立实现复算了两个主比较及 41、17、58 晚的点估计。两项固定顺序判定一致，D 签字待补。[复算回执](results/C_independent_recompute.json)

```bash
python recompute_isruc.py --counts /path/to/isruc_three_arm_counts_v01.npz \
  --published results/main_results.json --out /path/to/recompute_receipt.json
```
