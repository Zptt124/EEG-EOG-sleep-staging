# HMC-50 时段配额探索

固定 3×10 分钟，比较前中后各随机取一块与全夜均匀随机取三个合法不重叠块。主分析为两臂共同掩码加 15 分钟隔离带上的配对 Macro-F1 差值。

- [实验方案](protocol.md)
- [结果报告](results/report.md)
- [汇总 JSON](results/summary.json)
- [匿名逐人差值图](results/subject_differences.png)

复现使用同目录树下 strong_layout_C_20261203 的冻结输入和先前生成的 K1 逐段预测。设置 EEG_PROJECT 为本地资产根目录，在原 CUDA 环境依次运行 quota.py pilot、quota.py full 和 quota.py summary。复现实验会把输出写入 EEG_PROJECT 下的 output/hmc_quota_reproduction_20261205。
