# Sleep-EDF 单人预算试跑

Windows PowerShell 入口为 `run.ps1`。默认工作区为 `D:\Develop\SK EEG-EOG`，使用 WSL 的 `/opt/eegdm/venv` 和 CUDA。输入来自本机已经归档的条件 A 候选表、起点表、冻结特征、物理邻段缓存和 Round 2 混淆计数。

```powershell
# 预检，不拟合模型
.\run.ps1 -Preflight

# 运行必做实验，达到门槛时扩到 26 份名单，结束后推送 GitHub
.\run.ps1 -ExpandIfPasses -Publish

# 同时运行可选的 36 个梯度拟合
.\run.ps1 -Gradient -ExpandIfPasses -Publish
```

如果 Windows PowerShell 5.1 报“在此系统上禁止运行脚本”，可在同一窗口直接启动 WSL。下面的命令启用达标扩跑和完成后推送 GitHub。

```powershell
$root = '/mnt/d/Develop/SK EEG-EOG'
$pilot = 'tmp/github-c-sleep-edf-budget-pilot-20261129/experiment4/week4/sleep_edf_budget_pilot_20261129'
$commit = git -C "D:/Develop/SK EEG-EOG/$pilot" log -1 --format=%H -- run.py inputs.py selection.py
if ($LASTEXITCODE -ne 0 -or -not $commit) { throw 'Could not resolve the runner commit.' }
wsl.exe --exec env OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 `
    /opt/eegdm/venv/bin/python -u "$root/$pilot/run.py" --root "$root" `
    --output "$root/output/sleep_edf_budget_pilot_20261129" --code-commit "$commit" --expand-if-passes --publish
```

用这个入口做预检时，将末尾两个开关替换为 `--preflight`，并将输出目录名称改为 `sleep_edf_budget_pilot_preflight_20261129`。可选的梯度消融使用 `--gradient`。


同一输出目录请保留首次开跑时的 `-Gradient` 设置。重跑同一命令可复用已经通过键、输入散列和计数验证的结果。默认输出到工作区下的 `output/sleep_edf_budget_pilot_20261129`，可用 `-Output` 另设绝对路径。运行日志逐行追加到 `run.jsonl`。预检使用单独的默认目录。

- `budget.csv` 记录 0、8、10 块的 Macro-F1、有效标注数、覆盖人数及五类 F1。
- `matched.csv` 在同一名单和重复上对齐 V、普通随机、人数匹配随机，并记录匹配失败和与 V 的块重合数。
- `units.csv`、`blocks.csv` 和 `counts.npz` 保留单元级指标、选块和逐评估者混淆计数。`config.json`、`*_selection_lock.json` 和 `replay.json` 记录输入、种子、运行版本和历史复跑。
- `summary.json` 给出配对差值、成功分母和扩跑判定。扩跑涵盖剩余 20 份名单的预算比较，2 块、5 块和独立验证留作后续实验。

`-Publish` 使用现有 Git 凭据，推送到 `Zptt124/EEG-EOG-sleep-staging` 的 `feat/c-sleep-edf-budget-pilot-20261129` 分支。归档包括开发选块及其汇总、逐评估者混淆计数和配置日志。模型、原始信号、特征缓存和逐段预测存放在本地历史归档或运行环境中。
