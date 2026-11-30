# 数据与下载

[项目首页](../README.md) · [实验总览](experiment-index.md) · [GitHub Releases](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases)

按实验浏览 Releases。报告和轻量结果文件可从[实验总览](experiment-index.md)进入各提交归档。

## ISRUC 数据与模型

| 内容 | 入口 |
| --- | --- |
| 第 I 组预处理数据和质控 | [B 组预处理 Release](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/b-isruc-I-prep-v01-20261129) |
| 第 I 组冻结特征和回放参考 | [C 组 09 特征 Release](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-isruc-09-features-v01-20261129) |
| 第 I 组拟合与混淆计数 | [C 组三臂拟合](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-isruc-V-kcenter-fits-v01-20261129) · [D 组随机臂拟合](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-isruc-R-fits-v01-20261129) |
| 第 III 组输入来源 | [ISRUC 官方数据](https://sleeptight.isr.uc.pt/index.html@page_id=48.html) · [评分锁定方案](https://github.com/Zptt124/EEG-EOG-sleep-staging/blob/f0419a86290fe7be71b75e0c5462ada94ee717b4/experiment4/week4/isruc_c_followup_20261130/cohort_lock.json) |
| 第 III 组实验结果与复算 | [11 月 30 日归档](https://github.com/Zptt124/EEG-EOG-sleep-staging/tree/f0419a86290fe7be71b75e0c5462ada94ee717b4/experiment4/week4/isruc_c_followup_20261130) |

早期实验①的预处理数据、预测及运行记录见[原交付目录](../%E4%BA%A4%E4%BB%98%E5%8C%85/%E5%AE%9E%E9%AA%8C%E2%91%A0%E4%BA%A4%E4%BB%98%E5%8C%85_20261018)。

## 逐文件下载与校验

[附件清单 CSV](release-assets.csv)逐项列出 Release Tag、文件名、字节数、SHA‑256 和原始下载地址。下载后可用 PowerShell 的 `Get-FileHash -Algorithm SHA256` 或 Linux 的 `sha256sum` 核对文件。

截至 2026-11-30，清单覆盖 **52 个 Release、228 个附件**。SHA‑256 来自 GitHub Release 附件元数据。

## A 组

| 发布日期（北京时间） | Release | 附件数 |
| --- | --- | ---: |
| 2026-11-27 | [A W2 原人另一夜头 v01(01/07/09)](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/a-w2-other-night-heads-v01-20261127) | 4 |
| 2026-11-26 | [AB W1 时序线预训练权重 v01(A1 真实邻接 / A2 同夜随机)](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/a-w1-temporal-v01-20261126) | 3 |
| 2026-11-26 | [A W6:logitnormal 30k 筛查资产(负面结果,停止)](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/a-w6-tlogit-30k-v01-20261126) | 4 |
| 2026-11-23 | [A W4 全量结果 v01:LFT 五 run 权重与十组池化特征](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/a-w4-results-v01-20261121) | 13 |
| 2026-11-19 | [A W4 同窗EEG 30k checkpoint与运行记录](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/a-w4-xmodal-same-30k-v01-20261119) | 1 |
| 2026-11-09 | [A 第三周 v02:训练侧选轮 21 run 六件套(CNN dual/eeg + ContraWR)](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/a-w3-baselines-v02-20261109) | 1 |
| 2026-11-08 | [A 第三周:ContraWR 9 run 六件套(实验A 主矩阵) v01 (2026-11-08)](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/a-contrawr-w3-v01-20261108) | 1 |
| 2026-10-31 | [实验① A 公平监督CNN W2交付 v01 (2026-10-31)](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/a-cnn-w2-v01-20261031) | 2 |

## B 组

| 发布日期（北京时间） | Release | 附件数 |
| --- | --- | ---: |
| 2026-11-29 | [B · ISRUC-Sleep 第 I 组预处理数据 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/b-isruc-I-prep-v01-20261129) | 15 |
| 2026-11-27 | [B · 第二周原人另一夜（02、08）](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/b-budget-week2-other-night-v01-20261127) | 2 |
| 2026-11-24 | [B W5: 跨模态三组补 head seed 3、4 的 12 个探针 run v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/b-w5-xmodal-seeds-v01-20261124) | 1 |
| 2026-11-21 | [B W4: 跨模态三组正式汇总 18 个探针 run v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/b-w4-xmodal-formal-v01-20261121) | 1 |
| 2026-11-10 | [B 第三周 14 个 run 六件套 v01 (2026-11-10)](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/b-week3-runs-v01-20261110) | 2 |
| 2026-10-31 | [B 第二周 40 个 run 权重 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/b-week2-runs-v01-20261031) | 1 |

## C 组

| 发布日期（北京时间） | Release | 附件数 |
| --- | --- | ---: |
| 2026-11-29 | [C · ISRUC-I V and k-center fits, three-arm results](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-isruc-V-kcenter-fits-v01-20261129) | 3 |
| 2026-11-29 | [C · ISRUC-I 09 frozen features and nine-segment handoff](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-isruc-09-features-v01-20261129) | 3 |
| 2026-11-29 | [实验 C · 第三轮三段 k-center 拟合与主表 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-cd-round3-ctxkcenter-v01-20261129) | 12 |
| 2026-11-27 | [实验 C · 第二周另一夜配对与模型交接](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-budget-week2-results-v01-20261127) | 3 |
| 2026-11-26 | [实验 C · 标注预算 01–05 正式结果](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-budget-week1-results-v01-20261126) | 2 |
| 2026-11-26 | [实验 C · 标注预算配对交接 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-budget-week1-v01-20261126) | 2 |
| 2026-11-24 | [C W5 · 后层读出的 24 组 probe 与补充 LFT](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-w5-readout-v01-20261124) | 2 |
| 2026-11-19 | [C W4: twelve four-cell runs and final heads](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-fourcell-w4-v01-20261119) | 3 |
| 2026-11-09 | [C → B 第三周 EEGDM 池化特征（六组）](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-b-w3-pooled-features-20261109) | 7 |
| 2026-11-02 | [C追加验证：EEG-only多名单与按受试者留出](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-additional-validation-v01-20261102) | 5 |
| 2026-10-31 | [C→B 原始冻结 EEG/EOG 池化特征：154124×2560](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/c-pooled-features-v01-20261031) | 6 |

## D 组

| 发布日期（北京时间） | Release | 附件数 |
| --- | --- | ---: |
| 2026-11-29 | [实验 D · ISRUC 第四轮 混合随机 R 正式拟合 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-isruc-R-fits-v01-20261129) | 1 |
| 2026-11-29 | [实验 D · 第三轮 新 V（三段上下文覆盖）拟合 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-cd-round3-ctxcoverage-v01-20261129) | 5 |
| 2026-11-29 | [实验 D · 选块补强轮 k-center / K-means 拟合 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-cd-round2-baselines-v01-20261129) | 9 |
| 2026-11-29 | [实验 D · C/D 上下文实验二结果 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-cd-context-exp2-v01-20261129) | 12 |
| 2026-11-29 | [实验 D · C/D 上下文实验二输入缓存 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-cd-context-input-v01-20261129) | 4 |
| 2026-11-28 | [实验 D · 候选筛选实验：锁定选块包与跨机抽查 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-filter-exp-v01-20261128) | 3 |
| 2026-11-28 | [实验 D · 分层随机组（新人减随机）v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-random-arm-v01-20261128) | 2 |
| 2026-11-27 | [实验 D · 第二周原人另一夜（04、06）与旧头交接](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-budget-week2-other-night-v01-20261127) | 2 |
| 2026-11-26 | [D · 标注预算 06–10 结果 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-budget-week1-results-v01-20261126) | 2 |
| 2026-11-26 | [D · 新一轮第 1 周共享特征缓存 v01（W4 30k EMA，第 10–12 层，384 维）](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-w6-shared-cache-v01-20261126) | 5 |
| 2026-11-24 | [D W4: self-cond 30k 分层特征 v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-w4-selfcond30k-feat-v01-20261124) | 1 |
| 2026-11-19 | [D W4: probe run files + same-window EOG features (re-extracted) v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-w4-probe-extras-v01-20261119) | 2 |
| 2026-11-19 | [D W4: main pretraining 35k-240k checkpoints v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-pretrain-w4-main240k-v01-20261119) | 1 |
| 2026-11-19 | [D W4: shifted-EEG 30k (for B) + 30k features v01](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-w4-xmodal-shifted30k-v01-20261119) | 3 |
| 2026-11-17 | [D W4 main run: no-EEG 30k control checkpoints (v01)](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-pretrain-w4-main30k-v01-20261117) | 1 |
| 2026-11-12 | [D W3 pretrain checkpoints and probe extras (v01)](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-pretrain-w3-v01-20261112) | 2 |
| 2026-11-01 | [Experiment 4 (D) W2 semi-supervised artifacts v01 (2026-11-01)](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/d-ssl-w2-v01-20261101) | 1 |

## C/D 联合与交接

| 发布日期（北京时间） | Release | 附件数 |
| --- | --- | ---: |
| 2026-11-29 | [C · Sleep-EDF 开发集选块补强 · 平均预测熵基线](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-selection-round2-c-entropy-20261129) | 6 |
| 2026-11-29 | [C · 实验一全部拟合的标准 11 列预测](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-context-c-predictions11-20261129) | 11 |
| 2026-11-29 | [C → D · 实验一 K1/K5 种子敏感性](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-context-c-seeds-20261129) | 12 |
| 2026-11-29 | [C → D · 实验一 K10 和阶段均衡采样](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-context-c-extensions-20261129) | 10 |
| 2026-11-29 | [C → D · 实验一六个跨机抽查参考](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-context-c-spotchecks-20261129) | 2 |
| 2026-11-29 | [C → D · 实验一主比较 K5 − K1](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-context-c-primary-20261129) | 10 |
| 2026-11-29 | [C → D · 新版 K1 共用基线（实验二 R/P 第 1–5 次）](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-context-c-k1-20261129) | 10 |
| 2026-11-29 | [C → D · 物理邻段与 3 段 BiGRU 预检](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-context-readout-preflight-20261129) | 3 |
| 2026-11-28 | [C → D · Ying 实验三前置交接与 EDF 起点敏感性分析](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-ying-exp3-handoff-v01-20261128) | 6 |
| 2026-11-28 | [C → D · 睡眠分期候选筛选交接与复核](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/cd-screening-handoff-v01-20261128) | 3 |
