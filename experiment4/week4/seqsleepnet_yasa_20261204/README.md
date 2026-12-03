# 双通道 SeqSleepNet 与 YASA 跨模型验证

本分支记录已知 DOD 原四臂结果之后的跨模型补充验证。研究问题是在固定 60 个 30 秒标签的预算下，更换分期模型后，时间布局和信号代表性对 Macro-F1 的收益各自保留多少。

## 事前判据

- SeqSleepNet 独立训练五次，种子 0–4。唯一选轮指标是 Sleep-EDF 16 位开发被试等权的五类 Macro-F1，平局取最早轮。每个模型使用最佳轮，旧 K1 使用原冻结第 30 轮。
- 主验收在 HMC-50 原四臂共同掩码上，排除标注并集以及两侧各 15 分钟。按固定的 A 全枚举与 C 40 次交叉配对、八套名单及被试等权计算。另报旧灯灭至灯亮窗口的全部有效真值段。
- 共用被试重抽，K1 和 SeqSleepNet 各自重抽五个训练重复，固定 YASA 只重抽被试。固定 10,000 次百分位区间。只有 SeqSleepNet 减 K1 的主口径 95% 区间下限大于 0，才启动四臂。
- 过线后先用 HMC 的 SN086、SN140、种子 0、名单 01，核对固定选块、特征和分类头、直接预测与掩码整数计数。初始参数和原 K1 一致。使用全部 HMC-50 作为校准开发阶段，验证原参数。如果确需调整，先追加候选及判据记录，只用 HMC 选择，平局优先原值。HMC 开发结果及活动校准配置先冻结到 GitHub，然后才生成 DOD 预测与分数。
- 正式四臂复用八套固定名单、每晚选块与源回放索引。A 为原长块网格全枚举，B 为原覆盖长块，C 为原前中后三段的 40 次随机抽样，D 为原前中后三段覆盖。未知段仍占预算，全无有效标签回退至初始头。评分另报 Δ=0 和共同掩码中真值出现类，保留率和五类 F1。旧历史逐被试成绩须先核对同一掩码。
- 主效应为布局 `((C-A)+(D-B))/2` 与选位 `((B-A)+(D-C))/2`，另报 `D-B`、`D-C`、`D-A` 及交互。新旧差共用被试抽样，分别独立重抽训练重复。DOD 两队列按 55/80 和 25/80 固定加权，并分队列报告。DOD 更强起点的判读还依赖 DOD 本身的零样本结果。

## 物理输入和时钟

| 队列 | EEG / EOG（保留原极性） | 原采样率 |
| --- | --- | --- |
| Sleep-EDF 源域 | Fpz−Cz / 原水平 EOG | 100 Hz |
| HMC-50 | F4−M1 / (E1−M2)−(E2−M2) | 256 Hz |
| DOD-O | (F4−O2)+(O2−M1) / EOG1−EOG2 | 250 Hz |
| DOD-H | F4−M1 / EOG1−EOG2 | 250 Hz |

| 模型 | 单位、预处理和标准化 |
| --- | --- |
| 冻结 K1 | EDF 由 MNE 读出 V 并转 µV；DOD 数值沿用原管线。HMC / DOD 连续多相重采样至 100 Hz，Sleep-EDF 已为 100 Hz。源、目标由原提取器逐 30 秒再多相上采样至 200 Hz，除以 100 后做 staged µ-law 压缩。原 EEGDM EMA 特征用原源统计均值和标准差标准化，再送入三段上下文 BiGRU。 |
| SeqSleepNet | 由物理 V 恢复 µV，PhysioEx `seqsleepnet` 预设。连续信号先做五阶零相位 0.3–40 Hz Butterworth 带通，再 FFT 重采样至 100 Hz（原为 100 Hz 时保持）。各 30 秒段做 2 秒 Hamming、1 秒步长、256 点 FFT、功率 dB。特征缓存以 FP16 存储，无 z-score，模型推断 FP32。 |
| YASA | 未预滤波、未标准化的原采样率 V 输入，使用 MNE 的 EEG/EOG 通道类型。YASA 自行重采样至 100 Hz、换算成 µV、执行其滤波和特征标准化。固定 EEG+EOG 分类器，无人口学信息及 EMG。 |

DOD HDF5 原字段为 `mV`。发布者 EDF 转换器将原数组直接在 `uV` 物理范围编码，相同数值的抽查幅值也与 µV 一致。因此两队列沿用原数值量纲，MNE 入口 x10⁻⁶，到 YASA 内部只转换一次。抽查含源路径、极性、原始采样长度及与 K1 入口波形的一致性。DOD 真值按原共识的对称留白对齐。此条验收只接触原信号和元数据。[发布者转换器](https://github.com/Dreem-Organization/dreem-learning-open/blob/8b332d6827f5ae6a22f4bb97b4deef4273238ec3/convert_data_to_edf.py)

Sleep-EDF 的 30 秒索引与标签逐段比对原 EDF 和 K1 训练清单。源只在原 K1 每晚索引首尾间构造窗口，历史缺标签的中间段仍可做真实连续信号上下文，损失屏蔽这些位置。外域使用同晚完整信号上下文，评分只使用原窗口及掩码。连续信号以 20 段步进，尾窗对齐完整区间的末端，重叠只由早窗计入。短于 20 段的区间复制末端，填补位置不计损失和评分。

## 本地运行

使用锁定提交的 PhysioEx checkout，持有本地源 EDF、K1 权重、原 HMC / DOD 输入和八套名单与回放资产，具体在 `inputs.py`。环境版本见 `acceptance.json`。设置 `EEG_PROJECT` 为项目绝对路径、`EEG_SEQ_RUN` 为本地写入目录，把 PhysioEx checkout 加到 `PYTHONPATH`。设置 `CUBLAS_WORKSPACE_CONFIG=:4096:8`。在此目录运行：

```bash
python source.py prepare --smoke
python source.py train --smoke --seeds 0
python external.py preflight
python source.py prepare
python source.py train
python zero.py prepare
python zero.py gate
```

工程试跑状态与正式训练隔离；正式恢复使用每轮状态，最终推断使用每种子最佳权重。原始临床信号、标签、逐段预测和大型缓存只写入本地工作目录。公开产物为协议、可复现代码、输入验收、依赖与权重散列和匿名汇总。`publish_summary.py` 可从本地汇总复核并生成这些公开结果。

HMC 门槛通过后，依次运行 `python calibrate.py hmc pilot`、`python calibrate.py hmc run`、`python calibrate.py hmc aggregate`、`python calibrate.py hmc freeze`。把生成的 `calibration_freeze.json` 放在脚本目录，连同 HMC 匿名汇总推到实验分支。验证冻结提交后运行 `python calibrate.py dod run` 和 `python calibrate.py dod aggregate`。

原参数的有效性检查要求权重及 logits 有限，并要求每个 HMC 分片有效校准中头部参数 L2 移动量的中位数至少为 0.0001。小试额外检查更新前后的完整前向与缓存路径，logits 浮点绝对和相对容差均为 0.00001。
