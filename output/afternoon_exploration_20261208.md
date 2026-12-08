# 2026-12-08 下午探索实验

四项实验均为探索性分析。指标差值单位为百分点。

| 实验 | 主结果 | 判读 |
|---|---|---|
| [HMC-50 复核选块](hmc_joint_selection_20261208/summary.json) | V2 相对全夜高熵 B，直接替换 −0.38，校准后共同块外 +0.64，整夜交付 +0.24 | 平方覆盖改变了选块，未确认整夜优势。平均每晚 0.30 类触顶，V2 与 B 重合 38.7%。 |
| [HMC 多导联蒸馏与模拟掉线](hmc_multilead_distillation/results.md) | DOD 掉线条件下，“蒸馏＋增强”减“仅增强”为 −0.28 [−0.70, +0.11] | 轻量频带谱和时间卷积原型。当前蒸馏配方未改善掉线鲁棒性。 |
| [SeqSleepNet 多导教师体检](seqsleepnet_teacher_check/report.md) | HMC 开发集多导减双导，整体 +2.05 [−0.72, +5.07]，N1 +8.13 [+1.31, +15.51] | 单种子，开发集同时用于选轮。整体仅 5/10 人改善，N1 7/10。 |
| [SeqSleepNet 双导 N1 蒸馏](seqsleepnet_n1_distill/results.json) | DOD 干净输入下，蒸馏减监督的 N1 −2.41 [−3.33, −1.53]，整体 −7.84 [−9.15, −6.57] | 80 晚、单种子。未达到预设的 N1 与整体推进标准。 |

## 复算入口和本地依赖

从仓库根目录运行。下面的原始信号、历史逐晚结果、特征缓存和权重需从原运行环境准备。仓库内的 [权重指纹](afternoon_checkpoint_sha256.json) 用于核对本地权重。运行结果写入各实验目录，部分入口会生成逐晚输出与权重，提交时遵循根目录的协作规则。

| 入口 | 本地依赖 |
|---|---|
| `python output/hmc_joint_selection_20261208/run.py` | NumPy、SciPy。历史 YASA 的 `output/yasa_selection_20261208/inputs/hmc/` 和 `hmc_participant.json`。同目录的复用脚本已收录。 |
| `python output/hmc_multilead_distillation/run.py` | NumPy、SciPy、MNE、h5py、PyTorch、YASA。HMC EDF 放在 `output/sleep_edf_hmc_confirmation_20261130/raw/`，DOD H5 放在 `output/c_dod_external_20261203/local_h5/`，另需历史 YASA 的 HMC/DOD 标签缓存。 |
| `python output/seqsleepnet_teacher_check/run.py` | CUDA PyTorch、MNE 和已有 PhysioEx 实现（提交见配置）。另需 HMC 原始 EDF、历史 YASA 标签缓存以及 `EEG_SEQ_RUN/hmc_inputs/` 的双导谱特征。 |
| `python output/seqsleepnet_n1_distill/run.py` | 前项生成的 HMC 多导特征缓存、29 轮教师最佳权重、历史 DOD 标签和 `EEG_SEQ_RUN/dod_inputs/` 的双导谱特征。另需 scikit-learn。 |

多导与 SeqSleepNet 脚本所用环境中，`EEG_PROJECT` 指向带本地资产的工作区根目录，`EEG_SEQ_RUN` 指向原 SeqSleepNet 运行目录，`EEG_TEACHER_CACHE` 指向教师体检生成的多导特征目录。PhysioEx 需可被 Python 导入。代码中的 `ROOT` 相对本仓库定位本地输入，复跑时应将依赖放到对应相对位置或链接到本地已有位置。
