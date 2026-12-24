<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/dark.png">
  <img src="assets/light.png" alt="AR-MPP — Action-Realization Mobility Point Process" width="363">
</picture>
</p>

<p align="center">Action-Realization Mobility Point Process<br><strong>From Digital Actions to Mobility Predictions</strong></p>

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/institutions-dark.png">
  <img src="assets/institutions-light.png" alt="Southeast University" width="344">
</picture>
</p>

<p align="center">
  Dongyue&nbsp;Cun&nbsp;·&nbsp;Yu&nbsp;Yan · Ziyuan&nbsp;Gu<sup>*</sup>&nbsp;·&nbsp;Zhiyuan&nbsp;Liu<br>
  <sub>* Corresponding author</sub>
</p>

<p align="center">
  <a href="#citation"><img src="assets/badge-paper.png" alt="Travel Behaviour and Society 2027" height="18"></a>
  <a href="https://doi.org/10.1016/j.tbs.2026.101461"><img src="assets/badge-doi.png" alt="Paper on ScienceDirect" height="18"></a>
  <a href="#quick-start"><img src="assets/badge-python.png" alt="Python 3.11–3.13" height="18"></a>
  <a href="LICENSE"><img src="assets/badge-license.png" alt="MIT license for code" height="18"></a>
  <a href="docs/data.md"><img src="assets/badge-data.png" alt="LBS-IntentBench data guide" height="18"></a>
  <a href="https://github.com/dongdongyue/AR-MPP/actions/workflows/check.yml"><img src="https://github.com/dongdongyue/AR-MPP/actions/workflows/check.yml/badge.svg?branch=main" alt="CPU checks" height="18"></a>
</p>

<p align="center">
  <strong>English</strong> · <a href="README_CN.md">简体中文</a><br>
  <a href="#quick-start">Quick Start</a> · <a href="#method">Method</a> · <a href="#results">Results</a> · <a href="#project-structure">Project Structure</a> · <a href="#reproduction">Reproduction</a> · <a href="#citation">Citation</a>
</p>

**AR-MPP** is a marked temporal point process that predicts when and where a traveler will stop next using past stays and digital actions.

A traveler searches for a mall (B) but stops at a café (C) first. After leaving C, the traveler checks the route to B. **Does that query change the next-stop forecast?** Each action provides evidence for a specific destination, and its contribution changes over time.

[![A synthetic trip from home A to café C. A route check changes the predicted next stop from home A to mall B.](assets/demo.gif)](assets/city/journey.mp4)

*A simulated trip shows how a route check changes the next-stay forecast.* [Full video (36 s)](assets/city/journey.mp4)

On LBS-IntentBench, AR-MPP improved destination Top-1 accuracy by **9.11 percentage points** over Routine-MTPP when ranking destinations at the observed stay start time.

## Quick start

Use Python 3.11–3.13. The demo fits 36 synthetic histories on CPU and runs offline after installation. If you already cloned the repository, run the last two commands from its root.

```bash
git clone https://github.com/dongdongyue/AR-MPP.git
cd AR-MPP
python -m pip install -r requirements.txt
python examples/demo.py
```

[中文运行指南](docs/quickstart-zh.md) · [Setup and sample input](docs/data.md)

**Demo output at 09:40** · If the next stay begins now, which is more likely, home (A) or the mall (B)?

| Model and inputs | A (%) | B (%) |
|---|---:|---:|
| Routine-MTPP | **51.6** | 23.6 |
| AR-MPP · Search only | **60.4** | 20.4 |
| AR-MPP · Search + route | 20.7 | **72.8** |

Routine-MTPP uses past stays alone. With only the search for B, AR-MPP still ranks home (A) first. Adding the route check raises the probability of the mall (B) from **20.4% to 72.8%**, making it the most likely next stop.

*Only A and B are shown. Other destinations account for the remaining probability.*

**Try a later route check.** Save [example.json](examples/example.json) as `trip.json` in the repository root. Change `route_minute` from 12 to 25 minutes after leaving C. Run `python examples/demo.py trip.json` and compare B’s probability at 40 minutes with **72.8%** above.

## Method

The routine clock starts when the traveler leaves C. The earlier search keeps its own clock, and the route check starts a new one.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/method-dark.png">
  <img src="assets/method-light.png" alt="At 09:40 the stacked bar combines the baseline 40 minutes after departure with a 90-minute-old search and a 28-minute-old route check." width="100%">
</picture>

*Schematic. The bar adds the three contributions at 09:40 to give B’s intensity. Its segments show contributions, not probabilities.*

For any destination $j$, AR-MPP adds the contributions of actions targeting $j$ to its routine intensity.

$$
\lambda_j(t)=\lambda_j^R(t)+\sum_{i\in\mathcal A_t:q_i=j}g_i(t-u_i)
$$

Summing across destinations gives the rate at which a stay begins. Each destination’s share of that rate gives its probability **given the start time**.

[Full framework and model details](docs/method.md)

## Results

We split 781 LBS-IntentBench users into five folds. Top-1 measures how often the correct destination ranked first at the observed start time.

| Model | Joint NLL ↓ | Top-1 (%) ↑ |
|---|---:|---:|
| Routine-MTPP | 4.304 | 36.02 |
| Feature-MTPP | 3.950 | 42.52 |
| Action-Transformer-MTPP | 3.981 | 41.64 |
| **AR-MPP** | **3.794** | **45.13** |

Joint negative log-likelihood (NLL) evaluates time and destination together. Lower is better.

- **Which destinations benefit most?** Joint NLL fell most when an action named a place absent from the traveler’s recorded stays. NEW means neither a prior stay nor an action identified the place.
- **How far ahead?** AR-MPP predicted whether a stay would begin within 6 hours more accurately. The 24-hour difference was inconclusive. Routine-MTPP performed better at 3 and 7 days. We used the Brier score, the mean squared error of these probability forecasts.
- **What if a field is missing?** Weighting possible action types improved joint NLL over choosing only the most likely type. [Published and corrected RQ3 results](docs/results.md#missing-fields)

[Detailed results and plots](docs/results.md)

## Project Structure

The `ar_mpp/models/` package includes AR-MPP and its baselines. The [experiments](docs/experiments.md#extended-experiments) cover controls, forecast horizons and missing fields.

```text
AR-MPP/
├── ar_mpp/
│   ├── data/
│   ├── models/
│   ├── training/
│   ├── evaluation/
│   └── missing_fields/
├── configs/
├── examples/
├── experiments/
├── reference/
├── tests/
├── docs/
├── train.py
├── evaluate.py
├── reproduce.py
└── figures.py
```

| Module | Input | Output |
|---|---|---|
| [Data](ar_mpp/data/sequences.py "sequences.py") | Stays and actions | At-risk intervals |
| [Model](ar_mpp/models/ar_mpp.py "ar_mpp.py") | Stays and actions | Intensity by place |
| [Training](ar_mpp/training/trainer.py "trainer.py") | Training batches | Shared weights |
| [Prediction](ar_mpp/evaluation/prediction.py "prediction.py") | Rates at time *t* | P(place given *t*) |
| [Missing fields](ar_mpp/missing_fields/marginalization.py "marginalization.py") | Field values and weights | Weighted action term |

<details>
<summary>Use AR-MPP in another project</summary>

Run `python -m pip install -e .` from this checkout.

```python
from ar_mpp.models import ARMPP
from ar_mpp.data import build_sequences
from ar_mpp.training import fit_for_epochs
```

</details>

## Reproduction

| Run | What it checks | Device |
|---|---|---|
| [Demo](#quick-start) | One trip | CPU |
| [Main results](#reproduce-the-main-results) | Five-fold refit | CPU |
| [Extra tests](docs/experiments.md#extended-experiments) | Baselines and controls | CPU |
| [RQ3](docs/experiments.md#missing-fields) | Field recovery | CPU |
| [Full RQ3](docs/experiments.md#missing-fields) | Encoder models | GPU |

The CPU refit has been verified. The full RQ3 comparison requires a CUDA GPU and has not yet been verified end to end.

### Reproduce the main results

```bash
python reproduce.py prepare
python evaluate.py
```

The first command downloads the pinned [LBS-IntentBench](https://github.com/lbs-researcher/LBS-IntentBench) Task 3 CSV if missing (37 MB, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)), verifies SHA-256, restores the user splits and builds prediction intervals. Existing files are checked and never overwritten. The second command refits Routine-MTPP and AR-MPP with the paper’s selected hyperparameters and writes `outputs/refit.json`.

[Data and offline setup](docs/data.md#benchmark) · [Full reproduction guide](docs/experiments.md)

## Citation

[Do digital actions improve next-stay prediction beyond mobility routines? An action-realization mobility point process](https://doi.org/10.1016/j.tbs.2026.101461)

*Travel Behaviour and Society*, 47 (2027), 101461.

<details>
<summary>Show BibTeX</summary>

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

## License

Original code is available under the [MIT License](LICENSE). [LBS-IntentBench](https://github.com/lbs-researcher/LBS-IntentBench) is licensed separately under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). See [NOTICE](NOTICE.md) for attribution and scope.
