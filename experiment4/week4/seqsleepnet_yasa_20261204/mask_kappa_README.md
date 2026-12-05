# HMC 与 DOD｜共同评分掩码和 Cohen’s κ

本补充分析使用原四臂实验的连续块起点、逐段预测和标签。每个四臂配对分别重建 0 与 15 分钟隔离带，按原口径复算 Macro-F1。K1 和 SeqSleepNet 保留 A–D 四臂，YASA 为零样本参照。

- [汇总结果](results/mask_kappa.md)
- [HMC 机器可读结果](results/hmc_mask_kappa.json)
- [DOD 机器可读结果](results/dod_mask_kappa.json)

分期和时段占比先在每个有效掩码内归一化，再依次平均配对、固定名单与受试者。整窗为原协议认可的有效真值窗口。前、中、后夜按该窗口的时间索引三等分。表中保留率是同样按受试者等权得到的比例。原稿的 44.2% 与 46.6% 使用按符合条件的片段和配对数加权的保留率。

Cohen’s κ 在每次配对的混淆矩阵上计算并按主分析汇总。95% 区间沿用既有患者与模型种子重抽规则。空掩码或期望一致率为 1 的 κ 记缺失，汇总 JSON 报告有评分片段但 κ 不可定义的次数。

沿用原跨模型实验的 EEG_PROJECT 与 EEG_SEQ_RUN。每个队列依次运行 mask_kappa.py COHORT pilot、mask_kappa.py COHORT run 与 mask_kappa.py COHORT report。COHORT 取 hmc 或 dod。中间分片和汇总存于 EEG_SEQ_RUN 下的 mask_kappa_20261205。
