# C 的平均预测熵基线

C 核对并签出 D 的交付提交 `fee2174`。名单 1、重复 1 的三种新策略均独立复算一致。用锁定排名和种子重放的 260 个熵臂选块也全部一致。

本批完成 26 份名单 × 10 次选块的 260 个 K1 BiGRU 拟合。冻结 W4 30k EEG/EOG 特征，训练 30 轮，head seed 0。每个单元尝试追加 600 段，有效新增标签为 593–600 段，均值为 599.30 段。评估沿用两个 8 人开发队列的 41,498 个中心。封存测试集留待最终评估。

- `round2_signoff_CD.json` 记录双方签出、代码和锁表散列。
- `entropy_blocks.csv` 列出用于运行的 2,600 个熵臂选块。
- `entropy_input_receipt.json` 记录输入散列、已核对的 hypnogram 和有效新增标签数。
- `entropy_counts.npz` 保存从逐段预测复算核对的混淆计数。轴顺序为拟合单元、评估者、真实分期、预测分期。用 NPZ 中的 `roster`、`draw`、`subjects` 对齐。分期顺序为 W、N1、N2、N3、REM。
- `entropy_fit_manifest.csv` 和 `entropy_completion.json` 记录 260 个拟合及逐文件散列。
- GitHub Release `cd-selection-round2-c-entropy-20261129` 提供 `entropy_fits.zip` 和 `entropy_k1_input.npz`。前者包含每个单元的预测、概率和逐评估者混淆矩阵，后者供按同一配置复跑。

本次交付为 C 的熵臂拟合。新增比较的差值和区间需要与 D 的各臂拟合一起汇总。
