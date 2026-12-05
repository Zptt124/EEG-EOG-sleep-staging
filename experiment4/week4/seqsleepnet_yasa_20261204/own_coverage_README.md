# HMC-50 SeqSleepNet 自有特征选位补充实验

固定前中后 3×10 分钟，比较 SeqSleepNet 自有特征与 K1 特征的覆盖选位。两臂用同一 SeqSleepNet 检查点做末层校准。主结果来自两臂共同掩码，隔离带为 15 分钟。随机 C 臂使用归档的逐段预测，在三臂共同掩码上重新评分。

- [实验方案](own_coverage_protocol.md)
- [结果报告](results/own_coverage.md)
- [汇总 JSON](results/own_coverage.json)
- [同批归档的 HMC-50 时段配额实验](../hmc_quota_20261205/README.md)

沿用本目录原跨模型实验的 CUDA 环境、EEG_PROJECT 与 EEG_SEQ_RUN。检查点、特征缓存、回放索引和原 HMC 四臂预测可用后，依次运行 own_coverage.py pilot、own_coverage.py run 和 own_coverage.py aggregate。输出路径为 EEG_SEQ_RUN 下的 hmc_own_coverage。
