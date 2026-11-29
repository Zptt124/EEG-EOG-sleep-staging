# 09 号提取流程交接（ISRUC 外部验证 · 阶段一）

依据：《CD 工作安排：ISRUC 独立验证与等权 V 预检查（修订版，2026-11-29）》第 4 页“09 号流程与异机复提”。本目录由脚本提供方（D）交给 C。

## 1. 代码在哪里

- 原脚本与依赖都在团队仓库分支 `feat/d-w6-shared-cache`，commit `76779ea`（方案里写的 “76779eac” 就是这个 commit 号，不是文件散列），目录 `experiment4/week4/src/`。
- 需要的文件：`09_extract_shared_cache.py`、`04_extract_features.py`（09 用 importlib 加载它的 `load_model` / `gate_activations` / `pooled`）、`w4d_common.py`、`w4d_model.py`；`w4d_train.py` 只是被 import 链引用。
- 官方 EEGDM 代码：C 第一周交付包里的 `vendor/EEGDM`（上游 commit `003b5a2`），实际用到 4 个文件，散列见 `file_sha256.csv`。
- 权重：W4 主实验 30k `ckpt_step30000.pt`，取 `ema_model`，SHA-256 `21c8514e…`（Release 已登记）。
- 逐文件 SHA-256：`file_sha256.csv`；本机环境：`environment.txt`。
- 环境变量（不改代码即可换路径）：`SLEEP_DATA`（NPZ 目录）、`EEGDM_VENDOR`、`SLEEP_W4_BIG`（输出与 `runs/` 根目录）。

## 2. 读出口径（ISRUC 必须完全沿用）

冻结 30k EMA；t = 1、不加噪；query = gate；空开关（无 self-cond、无跨模态）；先算全 12 层 768 维，再取第 10–12 层（列 576:768）；每 1 秒求 std（correction = 1），在 30 个位置上平均；EEG、EOG 分别送入模型（各用自己的 modality ID），各 192 维，拼接顺序 EEG 后接 EOG，float32。

输入约定（`w4d_common.transform_uv`）：每段 `(n, 3000)`、单位 µV、100 Hz；函数内部再 `resample_poly(2,1)` 到 200 Hz、除以 100、官方 `staged_mu_law`。所以 ISRUC 需按任务书先抗混叠降到 100 Hz 再进入此函数，不要直接送 200 Hz 原始信号，否则长度检查会报错。

## 3. ISRUC 只需改什么

只适配“读信号”和“段索引”两处：09 现在按 Sleep-EDF 的 `pretrain_epoch_index.csv` / `val_reference_v1.csv` 定行序并读 `C.DATA/<record>.npz` 的 `signal`（通道 0 = EEG，1 = EOG）、`labels`、`epoch_index`。ISRUC 版本应换成 ISRUC NPZ 与它的元数据索引，`extract()` 内部调用（`transform_uv` → `gate_activations` → `pooled` → 取列）保持不动。建议另存为新文件并登记散列，不改原 09。

## 4. Sleep-EDF 3 段回放（D 本机先做了一遍）

按方案：训练缓存中 `split = train` 的 132,938 行按（记录号，段号）排序，取首、下中位、末：

| 取位 | sample_id |
| --- | --- |
| 首 | SC4001_0961 |
| 下中位（第 66,468 行，0 起） | SC4412_1560 |
| 末 | SC4822_2109 |

D 在原机器上用 09 原脚本（`--records SC4001,SC4412,SC4822`）重提这 3 晚，与共享缓存 `W6_D_main30k_l10_12_v01` 比较：3 个指定段 384 维逐位相等；3 晚共 3,131 段 EEG、EOG 全部逐位相等，最大绝对差 0，float32，全部有限（`replay_check.json`、`replay3_features_info.json`，日志 117 号）。

`replay_reference_3seg.csv` 给出这 3 段的 384 维参考值（EEG 0–191 后接 EOG 0–191，按 float32 的 repr 写出），C 回放后可直接逐位比；若硬件不同不逐位相等，按方案容差 |差| ≤ 1e-5 + 1e-4 × |参考值| 判，并分别记录逐位结果、最大绝对差和超限维数。

## 5. 一处容易踩的坑

09 会核对 `val_reference_v1.csv` 的散列 `0f71748d…`，这是 **LF 换行**的版本。团队仓库检出的副本在本机是 `9ad48c0d…`（换行不同），直接用会报 `SHA mismatch` 退出。请用 LF 版本（或在自己的克隆里确认换行后再比散列）。D 第一次回放就因此被拦下（日志 116 号），换 LF 版本后通过。

## 6. 之后的跨机复提（ISRUC 全量提取完成后）

C 交 ISRUC 适配脚本、预处理后的 NPZ（或其散列与来源）和输出后，D 在本机用同一原始预处理输入独立复提 9 段：合格记录按数值 ID 取首、中（下中位）、末三晚，每晚取首、中（下中位）、末完整段。检查段键、顺序、形状、float32、全维有限，先查逐位，再按上面的容差判，出具回执。
