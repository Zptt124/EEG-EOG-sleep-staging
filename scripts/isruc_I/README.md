# ISRUC-Sleep 第 I 组预处理说明

交付包（99 个 NPZ 分 4 个 zip，加上元数据、QC、校验文件）见 GitHub Release [`b-isruc-I-prep-v01-20261129`](https://github.com/Zptt124/EEG-EOG-sleep-staging/releases/tag/b-isruc-I-prep-v01-20261129)。本目录只放脚本和这份说明。复跑方法：`download_isruc_I.py --listing <gdown --json 列表> --out data/raw/ISRUC-Sleep-I`，然后执行 `preprocess_isruc_I.py --raw data/raw/ISRUC-Sleep-I --out data/isruc_I --manifest`，最后执行 `verify_isruc_I.py --raw data/raw/ISRUC-Sleep-I --out data/isruc_I --n 6 --seed 2026 --always 5 11 18 29 40`。

2026-11-29，按《ISRUC 第 I 组下载与预处理任务书》执行。没有跑任何模型，也没有计算任何分期分数。

## 结果

- 100 个受试者文件夹，每个 5 个标准文件，共 500 个、15.0 GB，均已下载，`download_manifest.csv` 记录了每个文件的大小和 SHA-256。
- **纳入 99 晚，排除 1 晚**：8 号按事先规定排除（缺 F4 导联）。没有其他排除。
- 99 晚共 89,283 段，每晚 747–1,062 段。每晚的信号段数都与专家 1 的分期行数一致。
- 标签代码只出现 0/1/2/3/5，都在映射表内，没有不可评分段（详见 `label_code_counts.csv`）。
- 关灯段（从 0 开始）中位数 7，范围 0–136，与任务书的核实记录一致（从 1 开始计为中位数第 8 段，范围 1–137）。99 晚都有关灯和开灯标记，两位专家的关灯、开灯段号完全一致。95 晚的开灯标在最后一段。
- **关灯到开灯为 372.5–530 分钟（中位数 441），99 晚都不到 9 小时。** 制定外部验证协议时需要规定这种情况怎么处理。
- 两位专家逐段一致率中位数 0.825，范围 0.619–0.977。
- 没有整段平坦的 EEG 或 EOG（判定标准：段内标准差 < 0.01 µV）。

## 需要组里决定的问题

**1. 17 晚的幅度比其余低约 10 倍（未做缩放）。** 1–7、9、10、12、15、16、18、22、24、26、40 号的 EDF 头声明单位为 µV、物理量程为 ±25。按头信息换算后，F4-A1 每段标准差的中位数约 1.5 µV，EOG 约 2.1 µV；其余 82 晚的量程为 ±2490 µV，对应数值约 17 µV 和 23 µV，与 Sleep-EDF 相近。量程小的这组里，16/17 晚的 EEG、17/17 晚的 EOG 有段碰到量程上限（共 219 段 EEG、498 段 EOG，标准是一段中 ≥1% 的样本贴边）。按任务书第 7 节，这里只做记录，信号数值仍按原头信息换算。用冻结模型提特征之前，需要决定是否对这 17 晚做统一缩放，或者单独分层分析。`isruc_I_qc_extra.csv` 的 `small_header_range` 列标出了这 17 晚。

**2. 导联命名有三种写法。** 任务书写的是 F4-A1、LOC-A2、ROC-A1，实际文件里有三种：

| 写法 | 晚数 | 处理 |
|---|---:|---|
| F4-A1、LOC-A2、ROC-A1 | 16 | 直接使用 |
| F4-M1、E1-M2、E2-M1（AASM 命名） | 82 | M1/M2 就是乳突，与 A1/A2 是同一位置，视为相同导联 |
| 单电极 F4、A1、LOC、A2、ROC（只有 40 号） | 1 | 由单电极相减得到 F4−A1 与 (LOC−A2)−(ROC−A1) |

元数据表的 `eeg_channel`、`eog_channels` 两列写的是实际使用的通道名。40 号是相减得到的导联，组里如果认为应按“缺所需通道”排除，删掉这一晚即可，其他文件不受影响。

## 遇到的问题与处理

- **关灯/开灯标记的位置**：46 晚的标记不在 Events 列，而是接在 HR 列的数值后面，例如 “151 L Out”、“76 L On”。脚本先查 Events 列，没找到再查全部列，并在 QC 表 `xlsx_notes` 中注明。每份 xlsx 恰好有一个 L Out 和一个 L On。
- **无表头 xlsx**：52 份专家 1 表格没有表头行。脚本的判断规则是第一行第一格不是数字就当作表头。29 号专家 1 表格的表头首格损坏，写成了 “hich”。最初脚本按 “Epoch” 精确匹配，会让这一晚的关灯、开灯段号都错一位；改为现在的规则后，两位专家的段号一致，抽查也通过。
- **18 号专家 2 多 7 行**：专家 2 的分期有 1,006 行，信号和专家 1 都是 999 段，专家 2 截到 999 段（专家 2 只作备用，不进主分析）。
- **原始文件未改动**：读取时通过临时的 `.edf` 软链接指向 `.rec`。
- **下载**：从官网给出的 Google Drive 备用目录下载。gdown 下到约 40 个文件时被拦，之后改为 curl 断点续传，没有文件缺失。65 号和 95 号文件夹里另有含受试者姓名的附加文件（原始记录副本、PDF 报告），不在任务范围内，没有下载。

## 校验

`verify_isruc_I.py` 用另一套代码重新读取原始文件：EDF 用纯 NumPy 解析、不经过 MNE，xlsx 用 openpyxl 读取。它与 NPZ 逐段比对信号、标签和关灯/开灯段号，并核对元数据表中的 NPZ 散列。抽查了 11 晚：随机 6 晚（seed 2026），外加特意指定的 5、11、18、29、40 号。全部通过，信号最大差值 < 2e-6 µV（`spotcheck.json`）。

## 文件

| 文件 | 内容 |
|---|---|
| `npz/ISRUC_I_NNN.npz` | 99 晚，键名为 signal (n,2,3000) float32 µV、labels、labels_scorer2 (int8)、epoch_index (int32)、lights_off_epoch、lights_on_epoch (int32 标量) |
| `isruc_I_metadata.csv` | 任务书 6.2 规定的 17 列，每个受试者一行（含排除的 8 号） |
| `isruc_I_qc_extra.csv` | 额外 QC：导联写法、头信息量程、饱和段数、xlsx 表头与标记位置、专家 2 开灯段号等 |
| `label_code_counts.csv` | 全部标签代码统计 |
| `download_manifest.csv` | 500 个原始文件的大小和 SHA-256 |
| `spotcheck.json` / `spotcheck.log` | 独立抽查结果 |
| `preprocess.log` / `run_stdout.log` | 运行日志 |
| `scripts/` | `download_isruc_I.py`、`preprocess_isruc_I.py`、`verify_isruc_I.py` |
| `SHA256SUMS.txt` | 以上所有文件的 SHA-256 |

软件版本：Python 3.14.6，MNE 1.13.2，SciPy 1.18.1，NumPy 2.5.5，pandas 3.1.1，openpyxl 3.1.5。降采样使用 `scipy.signal.resample_poly(x, up=1, down=2)`，除此之外没有做任何滤波。
