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

要复算论文结果，请按[数据说明](data.md)准备原始 CSV，然后运行 `python evaluate.py`。该命令使用保存的各折超参数重新训练，结果位于 `outputs/refit.json`。若需重新选择超参数，请按[实验说明](experiments.md)依次运行。

`python figures.py` 直接读取汇总结果生成图表。第三幅图采用修正后的缺失字段实验，具体数值与早期论文图略有不同。对外分享时请使用干净的发布包，避免将运行后产生的用户记录和缓存一同打包。
