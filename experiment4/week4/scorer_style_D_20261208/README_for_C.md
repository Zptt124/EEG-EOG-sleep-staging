# 评分者风格适配：DOD 版执行说明（给 C）

## 这是在做什么

同一晚的数据，不同专家判出来不一样，而且每位专家有自己固定的偏向（比如总是多判 N1）。我们想知道：让现成模型（YASA）只看某位专家标的 60 段，它能不能变得更像这位专家，而不只是整体变好。

D 已经在 ISRUC-I（82 晚、2 位专家）上做完：
- 风格存在且稳定：DOD 只看标签，五位专家拆半相关 r：DOD-H 0.79，DOD-O 0.90。
- 适配有专家特异性：学这位专家比学另一位专家多 +1.35 [1.09, 1.64] Macro-F1，98% 的晚上为正。
- 但适配后仍比另一位真人专家低约 4.9 分。

现在需要在 DOD（80 晚、5 位专家）上做同样的检验。规则已写死在 `prelock_scorer_style.md` 的“补充：DOD-B”一节。

## 顺序（重要）

1. **先完成 DOD 锁定确认**（`../yasa_hardnight_D_20261208/external/prelock_external_dod.md`，C1/C2）。
2. 再跑下面第 2、3 步。原因：第 3 步会读到“校准到某位专家”的分数，与共识校准相关，必须排在确认之后。

## 需要准备

| 东西 | 来源 |
|---|---|
| DOD 80 晚 h5 | C 本地的 `local_h5/`（文件名 `dodo_<id>.h5` / `dodh_<id>.h5` 或 `<cohort>/<id>.h5` 都可以） |
| 五位专家标注 | `git clone https://github.com/Dreem-Organization/dreem-learning-evaluation`（MIT，D 用的 commit `1e4c142d`），用其中的 `scorers/` |
| Sleep-EDF 回放概率 | Release `d-yasa-hardnight-v01-20261208` 里的 `yasa_sleepedf_replay_proba_v02.zip`（sha256 `01e8443e…`），解压后用 `sleepedf/` |
| 回放索引 | B 的 `replay_index.csv.gz`（sha256 `1932233d…`，与 DOD 确认用的是同一份） |
| 环境 | 第 2 步：yasa 0.8.1 + h5py（与 C 的 YASA 环境相同）；第 3 步：任一带 CUDA 的 PyTorch 环境 |

## 第 2 步：YASA 概率 + 专家标签（约 10–20 分钟）

先小试 2 晚看门槛：

```bash
python -u 05_dod_yasa_proba.py --h5-dir <local_h5> --scorers <dreem-learning-evaluation>/scorers --out <work>/dod_yasa --records 2
```

再跑全部（已完成的晚会跳过）：

```bash
python -u 05_dod_yasa_proba.py --h5-dir <local_h5> --scorers <dreem-learning-evaluation>/scorers --out <work>/dod_yasa
```

门槛（不过会报错退出）：proba 的 argmax 与 YASA `predict()` 一致；按官方规则（每晚去掉最不一致的一位专家，4 人多数票）重建的共识，能在专家标注窗口内找到与 h5 共识一致的偏移（每晚 ≥ 0.99，比次佳高 ≥ 0.02）；全部合计一致率 ≥ 99%。

## 第 3 步：适配（每次约 5–10 分钟）

```bash
python -u 06_adapt_k.py --proba-dir <work>/dod_yasa --pattern "*.npz"    --expect-nights 80 --replay-dir <v02>/sleepedf --replay-index replay_index.csv.gz --out <work>/dod_adapt_all
python -u 06_adapt_k.py --proba-dir <work>/dod_yasa --pattern "dodh_*.npz" --expect-nights 25 --replay-dir <v02>/sleepedf --replay-index replay_index.csv.gz --out <work>/dod_adapt_dodh
python -u 06_adapt_k.py --proba-dir <work>/dod_yasa --pattern "dodo_*.npz" --expect-nights 55 --replay-dir <v02>/sleepedf --replay-index replay_index.csv.gz --out <work>/dod_adapt_dodo
```

`yasa_ext_common.py` 要和 `06_adapt_k.py` 放在同一目录。

## 交回给 D

- 三个 `adapt_summary.json`（只有汇总数字），以及第 2、3 步的日志。逐晚的 `scores.npz` 和 `dod_yasa/` 留在本地，不进 git。
- 运行前后脚本的 sha256：`05_dod_yasa_proba.py` `f903312f64c405d9095ef446fff142a1cdfdf9435c201f313865943526681f8b`，`06_adapt_k.py` `151733f05e637ad3e3fed43a76756487b9ae6837cc93b57573a5aa17ada63397`，`yasa_ext_common.py` `bca8571d53db023f2b68b9a10d5f8377d9ea4797ace613b5d8c4448ea1c761f5`。
- 与说明不同的地方，都写进 `prelock_scorer_style.md` 末尾的执行记录。

## 判读（已锁定）

全部 80 晚的 B2（Lin_s − Lin_o，Macro-F1）：均值 ≥ 1 且下限 > 0 → `promising`；下限 > 0 → `weak`；否则 `not_supported`。脚本会直接打印判读结果。
