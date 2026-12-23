# Reproduction guide

| Goal | Command | Inputs |
|---|---|---|
| Check the likelihood and action timing | `python -m unittest discover -s tests` | Synthetic |
| Regenerate the overview as PDF and PNG | `python figures.py` | Bundled aggregates |
| Fetch, verify and preprocess Task 3 | `python reproduce.py prepare` | [Automatic download or local CSV](data.md#benchmark) |
| Run a shortened outer fold | `python reproduce.py smoke` | Task 3 CSV |
| Refit both primary models on all five folds | `python evaluate.py` | CSV and frozen tuning choices |
| Repeat nested model selection | `python reproduce.py train` | Task 3 CSV |

Run from the repository root with the environment in [README](../README.md). Run `python reproduce.py prepare` first. Only this stage fetches the pinned benchmark when missing. A verified local CSV lets you run the primary checks offline. See [data setup](data.md#benchmark) for the checksum and manual fallback. Do not use Python's optimization flag because the research scripts include executable assertions.

## Primary check

After preparation, expect 781 users, 24,268 intervals (23,489 observed and 779 right-censored) and 43,569 action components. The smoke run is optional.

```bash
python reproduce.py prepare
python reproduce.py smoke
python evaluate.py
```

The smoke run fits one outer fold with fewer epochs and writes to `outputs/smoke`. The evaluator separately refits Routine-MTPP and AR-MPP on CPU using the selected L2 and epochs from [primary.json](../reference/primary.json). It writes `outputs/refit.json`, checking the paired NLL gain and both Top-1 scores to within 0.001. Each eligible user has equal weight. Top-1 uses observed events only. Right-censored waiting time still enters NLL.

An earlier CPU check on Python 3.13.5, PyTorch 2.12.0.dev20260408, NumPy 2.4.2, SciPy 1.15.3 and scikit-learn 1.6.1 gave 4.303676 vs 3.793830 NLL and 0.360202 vs 0.451318 Top-1. A clean-package CPU refit using the frozen tuning decisions reproduced these values to six decimals. The data preparation and one-fold smoke checks also passed. Full model selection and the extended experiments below have not been rerun end to end for this distribution.

## Extended experiments

```bash
python reproduce.py train
python reproduce.py baselines
python reproduce.py controls
python reproduce.py diagnostics
python reproduce.py missing
```

| Stage | Purpose | Output under outputs/ |
|---|---|---|
| train | Five user folds with four inner folds and paired bootstrap | cross_validation/nested_results.json |
| baselines | Feature-MTPP with the saved per-fold window widths, then Action-Transformer-MTPP | feature_mtpp/ and transformer_mtpp/ |
| controls | Diagnostics, fixed decay, placebo shuffles and type-only controls | likelihood/, fixed_decay/, placebo/ and type_only/ |
| diagnostics | Event and interval scores, horizon curves, support subgroups, ranking and fold weights | diagnostics/source_data/, behavior/ and ranking/ |
| missing | Recover field probabilities from non-LLM predictors | field_recovery/ |
| embeddings | Optional CUDA stage for RQ3 after diagnostics and missing | missing_fields/results.json |

The primary configuration is [frozen here](../configs/ar_mpp.json). Some original scripts retain the historical name LAMPP. Use the root commands for this distribution. The public workflow excludes internal action-origin audits, adapter training and supplementary kernel sweeps. For an independent rerun use a fresh checkout to avoid mixing cached folds.

For training alone after preparation, run `python train.py --config configs/ar_mpp.json`. This repeats nested selection. The faster `python evaluate.py` uses the published choices. Run commands from the checkout so the configs and references are available.

## Model map

```text
ar_mpp/
  data/             download, validation, sequences and features
  models/           AR-MPP and two baselines
  training/         fitting and nested cross-validation
  evaluation/       destination probabilities, metrics and diagnostics
  missing_fields/   masking, embeddings, imputation and marginalization
configs/            study parameters
experiments/        controls, ranking, behavior and field recovery
examples/           synthetic trip and demo
reference/          published aggregates and split labels
outputs/            local results, excluded from Git
```

To reuse the model in another project, run `python -m pip install -e .` from this checkout.

```python
from ar_mpp.models import ARMPP
from ar_mpp.data import build_sequences
from ar_mpp.training import fit_for_epochs
```


Start with [ar_mpp.py](../ar_mpp/models/ar_mpp.py). The paper’s AR-MPP uses the learned kernel. Routine-MTPP disables the action term. Earlier experiments import the same class as `cross_validation.LamppModel`. Use the commands above for the paper experiments.

| Task | Source | What to look for |
|---|---|---|
| Build examples | [prepare.py](../ar_mpp/data/prepare.py), [sequences.py](../ar_mpp/data/sequences.py) | `prepare` verifies the input. `build_sequences` constructs risk intervals, active actions and candidates. |
| Compute the likelihood | [ar_mpp.py](../ar_mpp/models/ar_mpp.py) | `ARMPP.action_parameters` gives the magnitude and timing of each action. `interval_nll` combines the two intensities in Eq. (3) and handles censoring. |
| Fit and evaluate | [trainer.py](../ar_mpp/training/trainer.py), [cross_validation.py](../ar_mpp/training/cross_validation.py), [evaluate.py](../evaluate.py) | `select_l2` tunes on inner folds. `fit_for_epochs` refits the model. The evaluator uses saved tuning choices. |
| Predict a destination | [prediction.py](../ar_mpp/evaluation/prediction.py), [demo.py](../examples/demo.py) | `scores` normalizes destination rates conditional on a stay starting at the given time. |
| Compare baselines | [feature_mtpp.py](../ar_mpp/models/feature_mtpp.py), [transformer_mtpp.py](../ar_mpp/models/transformer_mtpp.py) | Pooled action features and attention over actions. |
| Handle missing fields | [imputation.py](../ar_mpp/missing_fields/imputation.py), [marginalization.py](../ar_mpp/missing_fields/marginalization.py), [missing_fields.py](../experiments/missing_fields.py) | Estimate field probabilities, average contributions for one incomplete action, then evaluate RQ3. |

## Missing fields

RQ3 asks whether averaging over possible values of one missing field improves next-stay prediction. Each experiment hides **either action type or target category**. The target POI and timestamp remain known.

**Read the results without a GPU.** [The comparison table](results.md#missing-fields) separates published Fig. 7(a) from [the corrected archive](../reference/missing.json). The archived reduction in joint NLL is **0.1204** for action type and **0.0422** for target category, compared with **0.123** and **0.031** in the paper. The corrected pipeline masks multi-digit POI aliases and fits TF-IDF vocabularies inside inner training folds. These changes do not establish the cause of every numerical difference.

**Run the analysis.** From a clean checkout with the base dependencies installed, run the following stages in order. Skip completed stages from the same run. `evaluate.py` alone does not generate the weights used by RQ3.

```bash
python reproduce.py prepare
python reproduce.py train
python reproduce.py diagnostics
python reproduce.py missing
```

1. Nested selection writes `outputs/cross_validation/nested_results.json`.
2. Diagnostics create `outputs/diagnostics/source_data/interval_diagnostics.csv` and five `outputs/ranking/fold_*_learned.pt` files.
3. The CPU-compatible `missing` stage estimates field probabilities using four non-LLM methods. It writes `outputs/field_recovery/recovery_probabilities_non_llm.npz` and a companion JSON report. This step alone does not produce Fig. 7.

**Optional GPU stage.** Use CUDA-enabled PyTorch and a GPU that supports bfloat16. Check `python -c "import torch; print(torch.cuda.is_available(), torch.cuda.is_bf16_supported())"` before starting. The encoders run sequentially. Avoid other GPU jobs during loading, especially for Qwen3-4B. Allow several hours and space for model weights and intermediate files. No minimum VRAM has been validated.

```bash
python -m pip install transformers sentence-transformers peft accelerate
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-0.6B', revision='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3')"
```

The [0.6B encoder](../configs/embedding.json) loads only from the local Hugging Face cache. [Jina v3 and Qwen3-Embedding-4B](../ar_mpp/missing_fields/embeddings.py) can download their pinned weights. Review the upstream licenses and [Jina model code](https://huggingface.co/jinaai/jina-embeddings-v3/tree/ab036b023d30b4d1138c4c3bfa9f0c445ab455d6) before opting in. The following command permits execution of model-supplied Python.

```bash
python reproduce.py embeddings --allow-jina-code
```

The command encodes masked texts, trains field classifiers and scores the same held-out users under different missing rates. For failures, inspect `outputs/embedding_*.stderr.log`, `outputs/embedding_heads/` and `outputs/missing_fields/run.stderr.log`. Keep user-level files local.

**Check the result.** Open `outputs/missing_fields/results.json` and confirm `status` is `complete`. For Fig. 7(a), negate `hard_vs_marginal.<field>.marginal_minus_argmax.mean_difference` for `action_type` and `target_category`. This compares hard assignment with probability weighting at 100% masking using Qwen3-Embedding-0.6B. Positive reductions favor weighting. The sensitivity curves compare against complete fields instead.

**Verification status.** The core CPU refit was verified. An earlier extended run completed the non-LLM estimates and Jina classification, but Qwen3-4B exited during weight loading. The full CUDA pipeline has not been verified end to end on this release. CI checks interfaces and prerequisites without downloading benchmark data or encoder weights.

## Figures

`python figures.py` redraws the overview from [reference](../reference) without training. The model panel reads models.json. The horizon panel plots routine Brier minus AR-MPP Brier with interval bounds. The last panel reverses the sign of marginal minus argmax NLL and its interval bounds so positive values indicate improvements. The remaining CSVs provide aggregate destination support, likelihood decomposition, learned delay and subsequent visit profiles.
