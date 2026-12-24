<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dark.png">
  <img src="assets/light.png" alt="AR-MPP — Action-Realization Mobility Point Process" width="363">
</picture>
</p>

<p align="center">Action-Realization Mobility Point Process<br><strong>从数字动作到出行预测</strong></p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/institutions-dark.png">
  <img src="assets/institutions-light.png" alt="东南大学" width="344">
</picture>
</p>

<p align="center">
  Dongyue&nbsp;Cun&nbsp;·&nbsp;Yu&nbsp;Yan · Ziyuan&nbsp;Gu<sup>*</sup>&nbsp;·&nbsp;Zhiyuan&nbsp;Liu<br>
  <sub>* 通讯作者</sub>
</p>

<p align="center">
  <a href="#引用论文"><img src="assets/badge-paper.png" alt="Travel Behaviour and Society 2027" height="18"></a>
  <a href="https://doi.org/10.1016/j.tbs.2026.101461"><img src="assets/badge-doi.png" alt="论文全文" height="18"></a>
  <a href="#快速开始"><img src="assets/badge-python.png" alt="Python 3.11–3.13" height="18"></a>
  <a href="LICENSE"><img src="assets/badge-license.png" alt="代码采用 MIT 许可" height="18"></a>
  <a href="docs/data.md"><img src="assets/badge-data.png" alt="LBS-IntentBench 数据说明" height="18"></a>
  <a href="https://github.com/dongdongyue/AR-MPP/actions/workflows/check.yml"><img src="https://github.com/dongdongyue/AR-MPP/actions/workflows/check.yml/badge.svg?branch=main" alt="CPU checks" height="18"></a>
</p>

<p align="center">
  <a href="README.md">English</a> · <strong>简体中文</strong><br>
  <a href="#快速开始">快速开始</a> · <a href="#方法原理">方法原理</a> · <a href="#项目结构">项目结构</a> · <a href="#实验结果">实验结果</a> · <a href="#复现论文主结果">实验复现</a> · <a href="#引用论文">引用论文</a>
</p>

**AR-MPP** 是一种带标记时间点过程模型，结合历史停留和数字动作，联合预测下一次停留的开始时间和目的地。

一位出行者搜索了商场 B，却先去了咖啡店 C。离开 C 后，他又查了去 B 的路线。**这次查询会改变下一站的预测吗？** 每个动作都为特定地点提供一条线索，线索的强弱随时间变化。

[![模拟出行过程。查询去商场的路线后，模型预测的首选地点从家 A 变为商场 B。](assets/demo.gif)](assets/city/journey.mp4)

*模拟出行案例：一次路线查询如何改变下一站预测。* [完整演示（36 秒）](assets/city/journey.mp4)

## 快速开始

使用 Python 3.11–3.13。示例使用 36 条合成出行历史，安装依赖后即可在 CPU 上离线运行。已有本地仓库时，直接在仓库根目录运行最后两行。

```bash
git clone https://github.com/dongdongyue/AR-MPP.git
cd AR-MPP
python -m pip install -r requirements.txt
python examples/demo.py
```

[中文运行指南](docs/quickstart-zh.md) · [环境配置与示例输入](docs/data.md)

**09:40 的示例输出**　假设下一次停留此时开始，家 A 和商场 B 哪个更有可能？

| 模型与输入 | A (%) | B (%) |
|---|---:|---:|
| Routine-MTPP | **51.6** | 23.6 |
| AR-MPP · 仅搜索 | **60.4** | 20.4 |
| AR-MPP · 搜索与路线查询 | 20.7 | **72.8** |

Routine-MTPP 仅依据历史停留进行预测。只加入搜索记录时，AR-MPP 仍将家 A 排在首位。加入路线查询后，商场 B 的预测概率从 **20.4% 升至 72.8%**，超过了家 A。

*表中只列出 A 和 B，其余概率分配给其他候选地点。*

### 复现论文主结果

```bash
python reproduce.py prepare
python evaluate.py
```

第一条命令在本地缺少数据时，从 [LBS-IntentBench](https://github.com/lbs-researcher/LBS-IntentBench) 下载论文所用版本的 Task 3 数据（约 37 MB，[CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)），校验 SHA-256，恢复用户划分并构建预测区间。已有文件会重新校验，不会覆盖。第二条命令按论文选定的超参数重新拟合 Routine-MTPP 和 AR-MPP，结果保存至 `outputs/refit.json`。

[中文复现说明](docs/quickstart-zh.md) · [完整实验流程](docs/experiments.md)

## 方法原理

规律项从离开上一站开始计时。每个动作则从发生时单独计时。到 09:40，出行者离开咖啡店已有 40 分钟，距搜索商场已有 90 分钟，距查询路线只有 28 分钟。

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/method-zh-dark.png">
  <img src="assets/method-zh-light.png" alt="三条曲线在 09:40 的贡献相加，得到商场 B 的总强度。" width="100%">
</picture>

*原理示意。底部堆叠条表示三项强度贡献之和，各段长度表示贡献大小，不代表目的地概率。*

对于候选地点 $j$，模型将历史停留给出的规律项与所有仍在起作用、且指向该地点的动作贡献相加。

$$
\lambda_j(t)=\lambda_j^R(t)+\sum_{i\in\mathcal A_t:q_i=j}g_i(t-u_i)
$$

将各候选地点的强度相加，得到下一次停留开始的总强度。**给定停留开始时刻**，每个地点的强度占总强度的比例就是该地点的条件概率。

在其他项目中复用模型时，先在仓库根目录运行 `python -m pip install -e .`。

```python
from ar_mpp.models import ARMPP
from ar_mpp.data import build_sequences
from ar_mpp.training import fit_for_epochs
```

[论文框架图与模型细节](docs/method.md)

## 项目结构

```text
AR-MPP/
├── ar_mpp/             # 核心代码包
│   ├── data/           # 序列构建
│   ├── models/         # 主模型与基线
│   ├── training/       # 参数学习
│   ├── evaluation/     # 预测与评估
│   └── missing_fields/ # 缺失字段处理
├── configs/            # 实验配置
├── examples/           # 模拟出行示例
├── experiments/        # 论文实验
├── reference/          # 参考结果
├── tests/              # 自动化测试
├── docs/               # 复现文档
├── train.py            # 训练模型
├── evaluate.py         # 评估模型
├── reproduce.py        # 复现实验
└── figures.py          # 绘制结果图
```

| 核心代码 | 实现内容 |
| --- | --- |
| [`ar_mpp.py`](ar_mpp/models/ar_mpp.py) | 将出行规律项与动作项相加，计算训练损失。 |
| [`trainer.py`](ar_mpp/training/trainer.py) | 利用多位出行者的记录学习共享参数。 |
| [`prediction.py`](ar_mpp/evaluation/prediction.py) | 给定下一次停留的开始时间，计算各目的地的概率。 |
| [`marginalization.py`](ar_mpp/missing_fields/marginalization.py) | 按缺失字段各可能取值的概率加权计算动作贡献。 |

## 实验结果

我们使用 LBS-IntentBench 中 781 名用户的数据，按用户进行五折交叉验证，在实际观测到的停留开始时刻对候选地点排序。与 Routine-MTPP 相比，**AR-MPP 的目的地 Top-1 准确率提高了 9.11 个百分点**。

| 模型 | 联合 NLL ↓ | Top-1 (%) ↑ |
|---|---:|---:|
| Routine-MTPP | 4.304 | 36.02 |
| Feature-MTPP | 3.950 | 42.52 |
| Action-Transformer-MTPP | 3.981 | 41.64 |
| **AR-MPP** | **3.794** | **45.13** |

**联合负对数似然**（NLL）同时评价停留开始时间与目的地的预测。**Brier 分数**衡量模型预测的概率与实际结果之间的均方误差，这里的结果是给定时距内是否开始了下一次停留。两项指标均越低越好。

- **哪些地点受益最大？** 当动作指向一个在历史停留中从未出现过的地点时，联合 NLL 降幅最大。若既无到访记录，也没有动作指向该地点，则归入 NEW。
- **预测多远时更有帮助？** 对未来 6 小时内是否开始下一次停留，AR-MPP 给出的概率更准确。24 小时的差异区间跨过零，尚难判断优劣。预测未来 3 天和 7 天时，Routine-MTPP 表现更好。

**缺失字段（RQ3）**　完整评估需使用 CUDA。论文值与修正后的存档值见[中文说明](docs/quickstart-zh.md#缺失字段评估)。

[复现实验](docs/experiments.md) · [数据与划分](docs/data.md) · [中文实验图表](docs/results.md#中文实验图表)

## 引用论文

[Do digital actions improve next-stay prediction beyond mobility routines? An action-realization mobility point process](https://doi.org/10.1016/j.tbs.2026.101461)

*Travel Behaviour and Society*, 47 (2027), 101461.

<details>
<summary>展开 BibTeX</summary>

```bibtex
@article{cun2027digital,
  author = {Cun, Dongyue and Yan, Yu and Gu, Ziyuan and Liu, Zhiyuan},
  title = {Do digital actions improve next-stay prediction beyond mobility routines?
           An action-realization mobility point process},
  journal = {Travel Behaviour and Society},
  volume = {47},
  pages = {101461},
  year = {2027},
  doi = {10.1016/j.tbs.2026.101461}
}
```

</details>

## 开源许可

原创代码采用 [MIT 许可证](LICENSE)。[LBS-IntentBench 数据集](https://github.com/lbs-researcher/LBS-IntentBench) 单独采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 许可。署名与适用范围见[许可声明](NOTICE.md)。
