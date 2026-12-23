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

## Full study

```bash
python reproduce.py train
python reproduce.py baselines
python reproduce.py controls
python reproduce.py diagnostics
python reproduce.py missing
```

| Stage | Purpose | Output under study/ |
|---|---|---|
| train | Five user folds with four inner folds and paired bootstrap | experiments/results/lampp_v1_nested_converged/nested_results.json |
| baselines | Feature-MTPP with the saved per-fold window widths, then Action-Transformer-MTPP | experiments/results/ |
| controls | Diagnostics, fixed decay, placebo shuffles and type-only controls | experiments/results/ |
| diagnostics | Event and interval scores, horizon curves, support subgroups, ranking and fold weights | experiments/results/ar_mpp_exploratory_figures_20260802/source_data/ and revision/experiments/results/ |
| missing | Recover field probabilities from non-LLM predictors | revision/experiments/results/recovery_fixed/ |

The primary configuration is [frozen here](../study/experiments/configs/lampp_v1_primary_frozen.json). Some original scripts retain the historical name LAMPP. Use the root commands for this distribution. Internal scripts also contain earlier research paths that expect additional artifacts. For an independent rerun use a fresh checkout to avoid mixing cached folds.

## Model map

- [build_sequences](../study/analysis/nested_cv.py) builds histories, exposure windows and the union of previously visited places, named targets and NEW.
- Equation (3) in the paper is implemented by LamppModel.interval_nll in the same file. The routine hazard uses time since departure. Action kernels use calendar time since each action. Only the targeted destination receives the additive term. A target visit resolves its prior actions.
- [scores](../ar_mpp.py) normalizes the rates at an event time. The routine hazard plus all action contributions determines the total rate. An observed event contributes the log rate at its destination. Every observed waiting interval contributes the negative integrated total rate.
- [fit_for_epochs and select_l2](../study/analysis/nested_cv.py) fit shared parameters and handle regularization selection.
- [Missing-field evaluation](../study/revision/experiments/reevaluate_missing_fields.py) integrates over possible values of one incomplete record. Two observed actions instead contribute separately.

## Missing fields

The optional final stage requires the diagnostics and missing stages, CUDA, and additional model packages. Review the upstream model licenses and pinned Jina code before opting in. The Jina loader executes model-supplied Python. The generic encoder reads a local Hugging Face cache. The other two encoders can download weights. No API key is required by the core model.

```bash
python -m pip install transformers sentence-transformers peft accelerate
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-Embedding-0.6B', revision='97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3')"
python reproduce.py embeddings --allow-jina-code
```

The [model specs](../study/analysis/embedding_models.py) pin Qwen3-Embedding-4B and jina-embeddings-v3. The commands re-encode masked texts, fit field classifiers, then evaluate weighted updates using the saved fold weights. Logs and results are in `study/revision/experiments/results/`. The non-LLM provenance hashes refer to this distribution's experiment and data notes.

[missing.json](../reference/missing.json) comes from the corrected revision analysis. The mean NLL reductions for marginalization over hard assignment are **0.1204** for action type and **0.0422** for target category. The earlier Figure 7 reported approximately 0.123 and 0.031. Do not mix those versions. The full-field comparison is a separate contrast in the missing-rate curves.

## Figures

`python figures.py` redraws the overview from [reference](../reference) without training. The model panel reads models.json. The horizon panel plots routine Brier minus AR-MPP Brier with interval bounds. The last panel reverses the sign of marginal minus argmax NLL and its interval bounds so positive values indicate improvements. The remaining CSVs provide aggregate destination support, likelihood decomposition, learned delay and subsequent visit profiles.
