# 共同评分时段内的睡眠期占比误差

A 编写分析、自检、表格和作图代码。C 提供原实验冻结预测与审计缓存，执行两晚小试、HMC-50 和 DOD 全量计算。分析以 `99af929` 为基底，沿用原四臂选块、配对、评分规则与回放名单。

在每个四臂配对的同一共同掩码上，计算 W、N1、N2、N3 和 REM 的预测占比与真值占比的绝对差，再按配对、固定名单、受试者和模型种子汇总。主口径为两侧各 15 分钟隔离带，另报 Δ=0 敏感性。K1 和 SeqSleepNet 报四臂及配对 D−A。YASA 报固定零样本参照。占比误差的 D−A 为负表示误差下降，单位为百分点。结果范围是共同掩码中的评分片段。

| 队列 | 人数 | 表 | 图 |
|---|---:|---|---|
| HMC-50 | 50 | [HMC 主表与附表](hmc_proportion_tables.md) | [HMC-50](hmc_all_delta15_proportion.png) |
| DOD | 80 | [DOD 主表与附表](dod_proportion_tables.md) | [合并](dod_all_delta15_proportion.png) · [DOD-O](dod_dodo_delta15_proportion.png) · [DOD-H](dod_dodh_delta15_proportion.png) |

汇总 JSON、长表 CSV 和自动生成的解读草稿与表图同目录。逐段预测和记录级分片存放于原运行环境。验收包括合成自检、HMC 两晚直接计数、各分片的原掩码和 Macro-F1 核对，以及独立复核汇总的保留率和 D−A 点估计。详情见 [运行说明](../../proportion_error_README.md) 和 [验收摘要](validation.json)。
