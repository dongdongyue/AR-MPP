# AR-MPP 运行指南

在项目根目录使用 Python 3.11–3.13。以下命令适用于 Windows PowerShell，无需激活虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe examples/demo.py
.\.venv\Scripts\python.exe -m unittest discover -s tests
.\.venv\Scripts\python.exe figures.py
```

示例使用合成数据。旅客搜索 B，随后在 C 停留，离开 C 之后第 12 分钟查去 B 的路线。默认示例的第一张表对应视频里的 09:40，比较 Routine-MTPP、仅使用搜索的 AR-MPP 和使用两次动作的 AR-MPP。第二张表按离开 C 后经过的分钟数展示预测。每行输出回答“假设下一次停留在这一刻开始，地点会在哪里”。第 12 分钟这一行还没有使用同时发生的查路线动作。

## 复现论文主结果

```powershell
.\.venv\Scripts\python.exe reproduce.py prepare
.\.venv\Scripts\python.exe evaluate.py
```

首次准备数据时，若本地没有 CSV，程序会从 LBS-IntentBench 官方仓库下载约 37 MB 的 Task 3 数据（CC BY-NC 4.0）。程序校验 SHA-256 后恢复用户划分，合并停留、提取动作并在内存中构建预测区间。再次运行会离线校验原文件。若校验失败，请先移走旧文件再重试。无法联网时，可按[数据说明](data.md#benchmark)手动放置同一版本的 CSV。

预处理应得到 781 名用户、24,268 个区间（23,489 次观测停留、779 个右删失区间）和 43,569 个动作贡献项。包含用户标识的划分清单仅保存在本地。

第二条命令按论文选定的各折超参数重新训练两个模型，结果保存至 `outputs/refit.json`。如需先做单折检查，可在两条命令之间运行 `.\.venv\Scripts\python.exe reproduce.py smoke`。重新选择超参数及扩展实验见[实验说明](experiments.md)。

`python figures.py` 直接读取汇总结果生成图表。第三幅图采用修正后的缺失字段实验，具体数值与正式发表的图 7(a)略有不同。对外分享时请使用干净的发布包，避免将运行后产生的用户记录和缓存一同打包。

## 缺失字段评估

RQ3 每次遮蔽一个字段（动作类型或目标类别），保留目标地点和时间戳。模型根据每种可能取值的概率，对同一条动作的贡献加权。

| 遮蔽字段 | 论文图 7(a) | 修正后存档 |
|---|---:|---:|
| 动作类型 | 0.123 | 0.1204 |
| 目标类别 | 0.031 | 0.0422 |

表中为全部动作均缺少该字段时，选最可能取值的联合 NLL 减去按概率加权的联合 NLL。正值表示加权更好。修正涉及多位数字的地点别名遮蔽和内层训练折的 TF-IDF 词表拟合。两组数值分别来自论文与[存档](../reference/missing.json)，不能据此断定每个差异的成因。

在仓库根目录按顺序运行。已完成同一次实验的步骤可以跳过。仅运行 `evaluate.py` 不会生成 RQ3 所需的五折权重。

```powershell
.\.venv\Scripts\python.exe reproduce.py prepare
.\.venv\Scripts\python.exe reproduce.py train
.\.venv\Scripts\python.exe reproduce.py diagnostics
.\.venv\Scripts\python.exe reproduce.py missing
```

`missing` 支持 CPU，输出四种非语言模型估计的字段概率。要得到完整的图 7 对比，还需支持 CUDA 和 bfloat16 的 GPU。按[英文指南](experiments.md#missing-fields)安装扩展依赖并下载固定版本的 Qwen3-Embedding-0.6B。Jina v3 和 Qwen3-Embedding-4B 可在运行时下载。请先检查模型许可和 Jina 提供的 Python 代码。确认接受执行该代码后运行：

```powershell
.\.venv\Scripts\python.exe reproduce.py embeddings --allow-jina-code
```

结果位于 `outputs/missing_fields/results.json`。确认 `status` 为 `complete`，再对 `hard_vs_marginal` 下各字段的 `marginal_minus_argmax.mean_difference` 取负值，与上表比较。图 7(b–c) 使用完整字段作为参照，不能直接与上表比较。

**验证范围**　主模型五折重训已经通过。此前扩展实验完成了非语言模型估计和 Jina 分类，Qwen3-4B 加载权重时异常退出。当前版本尚未完成整套 GPU 验证。建议避免与其他 GPU 任务并行，并预留数小时。只看结果可直接阅读[详细对照](results.md#missing-fields)。

## 代码结构

核心代码放在 `ar_mpp/`，实验参数放在 `configs/`，扩展实验放在 `experiments/`。论文参考值保存在 `reference/`，本地结果写入 `outputs/`。如需从其他目录导入模型，在仓库根目录运行 `python -m pip install -e .`。

准备好数据后，运行 `python train.py --config configs/ar_mpp.json` 可重新选择超参数。只想复现主结果时运行 `python evaluate.py` 即可。


想看论文式（3），从 [ar_mpp.py](../ar_mpp/models/ar_mpp.py) 的 `ARMPP.interval_nll` 开始。想看一次预测如何生成，从 [demo.py](../examples/demo.py) 进入 [prediction.py](../ar_mpp/evaluation/prediction.py) 的 `scores`。旧脚本里的 `LamppModel` 与 `ARMPP` 指向同一个类。

| 模块 | 文件 | 主要内容 |
|---|---|---|
| 数据与训练 | [sequences.py](../ar_mpp/data/sequences.py)、[trainer.py](../ar_mpp/training/trainer.py)、[cross_validation.py](../ar_mpp/training/cross_validation.py) | 构建候选地点和预测区间，内层选参，外层训练与评估 |
| 模型与损失 | [ar_mpp.py](../ar_mpp/models/ar_mpp.py) | 规律强度、动作贡献、等待时间积分与右删失 |
| 主结果 | [evaluate.py](../evaluate.py) | 使用已选超参数重新训练两个主模型 |
| 对比模型 | [feature_mtpp.py](../ar_mpp/models/feature_mtpp.py)、[transformer_mtpp.py](../ar_mpp/models/transformer_mtpp.py) | 动作特征汇总、自注意力编码 |
| 缺失字段 | [imputation.py](../ar_mpp/missing_fields/imputation.py)、[marginalization.py](../ar_mpp/missing_fields/marginalization.py) | 估计缺失字段各取值的概率，再对同一条动作的可能贡献加权 |
| 实验入口 | [reproduce.py](../reproduce.py) | 数据准备、嵌套交叉验证、对照实验、诊断和 RQ3 评估 |
