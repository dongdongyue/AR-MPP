# AR-MPP 运行指南

在项目根目录使用 Python 3.11–3.13。以下命令适用于 Windows PowerShell，无需激活虚拟环境。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe demo.py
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

`python figures.py` 直接读取汇总结果生成图表。第三幅图采用修正后的缺失字段实验，具体数值与早期论文图略有不同。对外分享时请使用干净的发布包，避免将运行后产生的用户记录和缓存一同打包。
