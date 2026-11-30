# Sleep-EDF 整夜锚点实验 C

在 A 锁定的 16 名开发评估者、32 晚上比较信号覆盖分与同夜均匀随机选块。26 份名单各自复用 B 锁定的起点 20 块 K1 BiGRU，并对同一个 2,240 块的合法候选池逐块模拟标注和校准。共完成 58,240 次末层校准。

| 评分范围 | 覆盖选块增益（pp） | 随机期望增益（pp） | 配对差值（pp） | 95% CI（pp） |
| --- | ---: | ---: | ---: | --- |
| 固定预留区（主比较） | +7.02 | +5.51 | +1.51 | [+0.16, +2.88] |
| 全部块外时段 | +7.14 | +6.15 | +0.99 | [+0.13, +1.90] |

指标为五类等权 Macro-F1。每份名单先对同一被试合并各夜的混淆计数，再计算增益。随机期望来自 10,000 次同夜均匀抽块。同一被试的 26 份名单等权，区间只按 16 名被试重抽 10,000 次。结论限于本轮开发队列和已锁定的校准配置。

固定预留区的夜级负增益比例为覆盖 23.3%、随机期望 26.6%，以名单与夜等权计。全部块外时段对应 12.1% 与 15.5%。

## 输入与核对

- 候选取 A v03 的评估者表，全部 3,296 行与独立重建一致，其中 2,240 行合法。合法候选与对应评估区的物理 K1 输入交集为零。
- 沿用 A 固定的 3,572 个预留区评分中心和 41,498 个总评分中心。块外比较逐候选排除其 60 段。覆盖分使用起点训练集的均值和标准差、整体 L2 归一化及块内最近邻余弦均值。覆盖计算前已验证实际特征支撑，使用 C 与 w6 缓存并集和从冻结 W4 EMA 补提的 2,554 段。候选同分取更早的块。
- 校准按 B v02 锁定配置，每块从同一起点末层和新 Adam 状态开始，运行 200 步，λ = 0.1。B 用过含 37 人的暂定输入挑配置，其中含 3 名正式调试者、34 名其他名单的起点人员，开发评估者为 0 人。
- 正式运行使用 CUDA。名单 01 的 SC4091 单晚 CPU 核对中，79,240 个校准后预测有 1 个与 CUDA 不同，预留区混淆矩阵一致。发布前从正式预测逐项重建 232,960 个 5×5 矩阵，与导出计数全部一致。

[A v03 锁定交付](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/c77728f/experimentA/w4_anchor_20261130) · [B v02 锁定资产](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/b-anchor-calib-v02-20261201) · [C 逐候选结果包](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-whole-night-anchor-v01-20261201)

## 复算与交接

完整结果包包含每份名单的候选计数 CSV、逐候选预测 NPZ、逐人结果、统计摘要和校验文件。预测按“名单、记录、候选块、物理 epoch”连接。各 NPZ 的 `<record>_before` 是可按候选复用的校准前预测，`<record>_after` 的行轴与 `<record>_block_id` 对齐，列轴与 `<record>_epoch` 对齐。`<record>_reserved` 标识主评分中心。块外掩码可用 CSV 的左闭右开边界复建。矩阵行是真值、列是预测，顺序为 W、N1、N2、N3、REM。

从解压的结果包直接复算，需 Python 3.11 或更新版本及 NumPy。

```sh
python experiment3/whole_night_anchor_c/finalize.py <解压目录>
```

原始拟合使用项目的 C/D 缓存、A 和 B 两个精确提交的归档及 B Release v02 资产。各资产的 SHA-256、种子和评分口径见 `results/protocol_lock.json`。在保留既有数据与特征目录的 C 工作区根目录顺序执行以下命令。脚本顶部列出缓存和交接包路径，`a` 为 A v02 归档，`a_v03` 为 A v03 归档，`b` 为 B 锁定提交归档。

```sh
python experiment3/whole_night_anchor_c/verify_handoff.py
python experiment3/whole_night_anchor_c/complete_features.py
python experiment3/whole_night_anchor_c/run.py
python experiment3/whole_night_anchor_c/finalize.py output/whole_night_anchor_c_20261201/formal
```
