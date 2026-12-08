请在 DOD 上执行 D 准备的两项实验：先跑「DOD 锁定确认」，再跑「评分者风格适配」，两项共用同一份 YASA 输出。两项的规则都已在读任何 DOD 校准分数之前锁定。请严格照做：不调参，不改 D 的脚本；遇到文末列的情况就停下报告。所有命令只用 git、gh、python，Windows 和 Linux 都能用。长任务请放在后台终端（tmux 或单独窗口）里跑，并把输出存成日志。

======================================================================
第 0 步：取代码，读规则
======================================================================

1. 仓库 Zptt124/EEG-EOG-sleep-staging，检出 D 的分支（不要在 main 上改）：

   git fetch origin
   git checkout -b d-scorer-style-run origin/feat/d-scorer-style-20261208

   这个分支包含两个目录：
   - experiment4/week4/yasa_hardnight_D_20261208/external/：DOD 锁定确认（run_external.py、yasa_ext_common.py、prelock_external_dod.md、prelock_audit_fix.md、prelock_audit_fix2.md）
   - experiment4/week4/scorer_style_D_20261208/：评分者风格适配（05_dod_yasa_proba.py、06_adapt_k.py、yasa_ext_common.py、prelock_scorer_style.md、README.md、README_for_C.md，以及本指令 instruction_for_C_CC.md）

2. 开跑前请完整读完以下文件（规则以文件为准）：
   - external/prelock_external_dod.md，包括“修订”“修订二”两节。主确认项以“修订二”为准。
   - external/prelock_audit_fix2.md（说明 C1 双下界、C6 ALT4、C7、C8 的由来）
   - scorer_style_D_20261208/prelock_scorer_style.md，包括“补充：DOD-B”一节。
   - scorer_style_D_20261208/README.md（D 在 ISRUC 上的结果，用作对照）

3. 用下面的命令核对 sha256，任何一个不一致都要停下报告：

   python -c "import hashlib,sys;[print(hashlib.sha256(open(f,'rb').read()).hexdigest(),f) for f in sys.argv[1:]]" experiment4/week4/yasa_hardnight_D_20261208/external/run_external.py experiment4/week4/yasa_hardnight_D_20261208/external/yasa_ext_common.py experiment4/week4/scorer_style_D_20261208/05_dod_yasa_proba.py experiment4/week4/scorer_style_D_20261208/06_adapt_k.py experiment4/week4/scorer_style_D_20261208/yasa_ext_common.py

   应得到：
   - run_external.py      1a44024fe2772b5d8b880824a2f86f427c0e8d4951f1f492f401601662c5ba0d
   - yasa_ext_common.py   bca8571d53db023f2b68b9a10d5f8377d9ea4797ace613b5d8c4448ea1c761f5（两个目录各一份，必须相同）
   - 05_dod_yasa_proba.py 1e1a9f74b51b95f2a89e4bad30139c40ad27bab2cbf5098e8c2419d8f84a7cb1
   - 06_adapt_k.py        151733f05e637ad3e3fed43a76756487b9ae6837cc93b57573a5aa17ada63397

======================================================================
第 1 步：准备输入（都放在仓库外的工作目录 <work>，不进 git）
======================================================================

1. DOD 80 晚 h5：直接用你本地 dod_external_C_20261203 的 local_h5/ 文件夹。文件名是 dodo_<id>.h5（55 个）和 dodh_<id>.h5（25 个），不含无共识文件 5d8e93a5-d26a-436d-bc2c-e9527dc92cbf。下文记作 <local_h5>。

2. 五位专家标注（公开，MIT）：

   cd <work>
   git clone https://github.com/Dreem-Organization/dreem-learning-evaluation
   git -C dreem-learning-evaluation rev-parse HEAD

   HEAD 必须是 1e4c142d84634b60898845243b01b81d7eb4acec。下文记作 <scorers> = <work>/dreem-learning-evaluation/scorers。

3. Sleep-EDF 回放概率（D 的 Release）：

   gh release download d-yasa-hardnight-v01-20261208 --repo Zptt124/EEG-EOG-sleep-staging -p yasa_sleepedf_replay_proba_v02.zip -D <work>
   python -m zipfile -e <work>/yasa_sleepedf_replay_proba_v02.zip <work>/replay_v02

   zip 的 sha256 必须是 01e8443ea733561760f144e32d6456ee18a1847b65117b874dfb989eb3c8c0a6。解压后 <work>/replay_v02/sleepedf/ 下应有 33 个 .npz 和 1 个 receipt_v02.json。下文记作 <replay> = <work>/replay_v02/sleepedf。

4. 回放索引（B 的 Release）：

   gh release download b-anchor-calib-v02-20261201 --repo Zptt124/EEG-EOG-sleep-staging -p replay_index.csv.gz -D <work>

   sha256 必须是 1932233dd16fcf3068f88885587c3f911d240828410f9eab539f9fa9d1e081ba。下文记作 <rindex> = <work>/replay_index.csv.gz。

   第 3、4 项的 sha256 用第 0 步那条 python 命令换成对应文件名来算。

5. 环境：
   - 第 2 步：yasa 0.8.1 + lightgbm + mne + h5py，与你 seqsleepnet_yasa_20261204 用的 YASA 环境相同。缺 h5py 就 pip install h5py，其他包不要改版本。
   - 第 3、4 步：带 CUDA 的 PyTorch 环境（numpy、pandas、torch）。跑之前用 nvidia-smi 确认 GPU 没被别的程序占用。

======================================================================
第 2 步：YASA 概率 + 五位专家标签（约 10–20 分钟）
======================================================================

在 experiment4/week4/scorer_style_D_20261208/ 目录下，用 YASA 环境：

先小试 2 晚，只看能否跑通，不看结果：
   python -u 05_dod_yasa_proba.py --h5-dir <local_h5> --scorers <scorers> --out <work>/dod_yasa --records 2

再跑全部 80 晚（已完成的晚会跳过）：
   python -u 05_dod_yasa_proba.py --h5-dir <local_h5> --scorers <scorers> --out <work>/dod_yasa

- 门槛（脚本自动检查，不过就报错退出）：
  - proba 的 argmax 与 YASA predict() 逐段一致；
  - 专家标签能对齐到 h5：按官方规则（每晚去掉最不一致的一位专家，4 人多数票）重建共识，在专家标注窗口内找到与 h5 共识一致的偏移；每晚最佳一致率 ≥ 0.99，且比次佳高 ≥ 0.02；
  - 全部晚合计的一致率 ≥ 99%。日志最后一行会打印这个比例，每晚一行会打印偏移、一致率和被去掉的专家编号，请记下。
- 输出：
  - <work>/dod_yasa/<cohort>_<id>.npz（80 个），含 proba、pred、valid、y（= h5 共识）、Y（5 位专家）；
  - <work>/dod_subgroups.csv。
- YASA 的输入处理逐行照搬你的 external.py::dod_signal / yasa_predict（DOD-H 用 F4_M1；DOD-O 用 F4_O2 + O2_M1；EOG = EOG1 − EOG2；250 Hz；µV 转 V；无效段置 0）。如果你发现和你的实现有任何不同，停下报告。

======================================================================
第 3 步：DOD 锁定确认（必须先于第 4 步完成）
======================================================================

在 experiment4/week4/yasa_hardnight_D_20261208/external/ 目录下，用 PyTorch 环境。

小试：只看门槛和耗时，**不要打开或阅读任何分数**。<两晚> 填 <work>/dod_yasa 里任意两个文件名，不含 .npz，用逗号分隔。
   python -u run_external.py --cohort-dir <work>/dod_yasa --replay-dir <replay> --replay-index <rindex> --out <work>/dod_confirm_smoke --subgroups <work>/dod_subgroups.csv --expect-zero 71.4274226154342 --lstar L_SRC --records <两晚> --rosters 1

正式运行（几分钟到半小时）：
   python -u run_external.py --cohort-dir <work>/dod_yasa --replay-dir <replay> --replay-index <rindex> --out <work>/dod_confirm --subgroups <work>/dod_subgroups.csv --expect-zero 71.4274226154342 --lstar L_SRC

- 复现门槛：YASA 零样本在 80 晚上的逐人 Macro-F1 均值必须是 71.4274226154342（±0.02），也就是你 dod_calibration.json 里 groups/all/zero_full/YASA 的值。脚本会自动检查。**不通过就停止**：不要读任何校准分数，只报告实际得到的值。
- 读结果：<work>/dod_confirm/summary.json → audit_v3
  - 主确认项 C1 = audit_v3.C1_v3：在 Hnt（困难夜晚）上，Ylin_SR − L_SRC 和 Ylin_SR − Y0 的 95% CI 下限都 ≥ +1，才算 confirmed。
  - 主确认项 C2 = audit_v3.C2_v3：在 Hnt 上，整晚 AC_SR_lin − Def_U 的下限 ≥ +1。
  - 次要项：audit_v3 里的 C6_alt4、C7_v3、C8_interaction；summary.json 原有的 C3、C4、C5；以及 DOD-H、DOD-O 分组结果。
- 论文表述约定（已锁定）：C1、C2 都 confirmed，才写“外部数据确认”；只过一个，就如实写过了哪个；都没过，就写“开发集结果未能外推”。

======================================================================
第 4 步：评分者风格适配（第 3 步正式运行完成后才能开始）
======================================================================

在 experiment4/week4/scorer_style_D_20261208/ 目录下，用 PyTorch 环境（yasa_ext_common.py 已在同一目录）。依次跑三次，每次约 5–10 分钟：

   python -u 06_adapt_k.py --proba-dir <work>/dod_yasa --pattern "*.npz" --expect-nights 80 --replay-dir <replay> --replay-index <rindex> --out <work>/dod_adapt_all
   python -u 06_adapt_k.py --proba-dir <work>/dod_yasa --pattern "dodh_*.npz" --expect-nights 25 --replay-dir <replay> --replay-index <rindex> --out <work>/dod_adapt_dodh
   python -u 06_adapt_k.py --proba-dir <work>/dod_yasa --pattern "dodo_*.npz" --expect-nights 55 --replay-dir <replay> --replay-index <rindex> --out <work>/dod_adapt_dodo

- 主判读：<work>/dod_adapt_all/adapt_summary.json 里的 verdict_B2，脚本最后一行也会打印。
  - B2 = Lin_s − Lin_o（Macro-F1）：以专家 s 为标准答案时，用 s 本人的 60 段校准，比用其他专家的 60 段校准高多少。
  - 规则：均值 ≥ 1 且 95% CI 下限 > 0 → promising；下限 > 0 → weak；其他 → not_supported。
  - DOD-H、DOD-O 两次只作报告，不参与判读。
- 另外请报告：levels（各组 Macro-F1、κ、N1 F1）；B1（Lin_s − Y0）；B3（Lin_s − Human，Human = 其余 4 位专家与 s 的平均一致度）；每位专家（target1–target5）的 B2。

======================================================================
第 5 步：交付
======================================================================

1. 新开你自己的分支（例如 exp/c-dod-confirm-scorer-style-20261209），建自己的目录（例如 experiment4/week4/c_dod_confirm_scorer_style_20261209/），放入：
   - dod_confirm/summary.json，以及 dod_confirm 下其他汇总文件（逐晚表不要放）；
   - dod_adapt_all、dod_adapt_dodh、dod_adapt_dodo 三个 adapt_summary.json；
   - dod_subgroups.csv；
   - 第 2–4 步的全部日志（去掉本地用户名和路径）；
   - 一份中文 README，写清楚：日期、各脚本 sha256、门槛结果（零样本值、重建共识一致率）、每步耗时，以及下面第 3 条的结论。
2. 不进 git：<work>/dod_yasa/、各 scores.npz、逐晚 CSV、h5、dreem-learning-evaluation 克隆、Release 下载的文件。
3. 结论用大白话写，每个数字都注明集合（DOD 全部 80 晚 / DOD-H 25 晚 / DOD-O 55 晚）并带 95% CI：
   - C1、C2 是否 confirmed（两个下限分别多少）；
   - C6、C7、C8 的判读；
   - B2 的判读和数值；B1、B3 的数值；5 位专家各自的 B2。
4. D 目录下只允许在两个文件末尾追加执行记录，其他文件一律不改：
   - yasa_hardnight_D_20261208/external/prelock_external_dod.md 的“执行记录（C 填写）”；
   - scorer_style_D_20261208/prelock_scorer_style.md 的“执行记录”。
   内容写日期、sha256、门槛结果，以及任何与本指令不同的地方。
5. 推送你自己的分支后，把分支名和结论发到群里。不要合并到 main。

======================================================================
遇到以下情况请停下报告，不要自己修改
======================================================================

- 任何 sha256 不一致（脚本、zip、回放索引、专家标注仓库的 commit）；
- 晚数不是 80（DOD-O 55 + DOD-H 25）；
- 第 2 步的任何门槛报错（argmax 不一致、偏移无法确定、无法居中对齐、合计一致率 < 99%）；
- 第 3 步的零样本门槛不通过；
- 任何脚本报错或明显异常（比如 GPU 被占用、速度慢几十倍）。

报告时贴出完整错误信息和对应日志的最后 30 行。
