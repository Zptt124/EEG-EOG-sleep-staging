# C 单人实验：全标签起点下的夜内三块校准

在 HMC-50 开发集上，用八套固定旧名单、五个全标签 K1 模型种子比较覆盖、K-means 和分时段随机选块。正式输入是 D 在 `557275882fc127ef03c969ab9ab43cac63a86577` 归档的三臂选块表。C 的模型和历史复现参照来自 `edc69b592127953f9730288652a766df44b5b85d`。

## 复跑

使用具有 CUDA 的 Python 环境。设置 `EEG_PROJECT` 为含有本地输入的项目根目录，`EEG_RUN` 为 `output/c_full_source_20261202` 的绝对路径。有关源特征、检查点和校准引擎的准备，参见同级 `full_source_C_20261202`。Git 本地对象库须包含 D 的锁定提交。在 WSL 中使用 Windows 创建的工作树时，将 `GIT_DIR` 指向共享的 Git 目录。依次运行：

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
python -u inputs.py
python -u replay.py --pilot
python -u replay.py
python -u summarize.py
```

逐人逐种子的差值及各配对实例的混淆矩阵保存在项目根目录下的 `output/c_strong_kmeans_20261202`。汇总目录提供配对、敏感性、逐类结果及共同掩码混淆矩阵。矩阵先等权平均随机样本，再累加被试，最后等权平均种子和固定名单。
