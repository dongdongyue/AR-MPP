# Experimental results

| Model | Joint NLL ↓ | Destination Top-1 ↑ |
|---|---:|---:|
| Routine-MTPP | 4.304 | 36.02% |
| Feature-MTPP | 3.950 | 42.52% |
| Action-Transformer-MTPP | 3.981 | 41.64% |
| **AR-MPP** | **3.794** | **45.13%** |

Across five user folds (781 users), AR-MPP improved destination Top-1 by **9.11 percentage points** over Routine-MTPP at the observed stay time. Mean joint NLL fell by **0.510** (95% bootstrap interval 0.461–0.562).

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="../assets/gains-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="../assets/gains-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/gains-dark.png">
  <img src="../assets/gains-light.png" alt="The largest joint NLL reduction is for action-only destinations. Brier scores favor AR-MPP at 6 hours and Routine-MTPP at 3 and 7 days." width="100%">
</picture>

*Both panels show Routine-MTPP minus AR-MPP with 95% intervals. Positive values favor AR-MPP.*

[中文实验图表](#中文实验图表) · [Additional comparison with missing fields](../assets/results.png)

## Destination history

The largest gains occur when an action names a destination that has never appeared in the observed stays. This group differs from NEW, which has neither a prior visit nor an action naming the place.

| Destination support | Events | Mean joint NLL gain |
|---|---:|---:|
| Prior stay only | 12,818 | −0.006 |
| Prior stay and action | 1,326 | 1.142 |
| Action only | 2,051 | 2.809 |
| NEW | 7,294 | 0.028 |

The groups describe observed events. A positive gain favors AR-MPP. [Group estimates and intervals](../reference/destination_support.csv)

## Forecast horizon

Brier gain is the routine score minus the AR-MPP score. Time runs forward from the forecast, independently of how long ago a search occurred.

| Horizon | Brier gain | 95% interval |
|---|---:|---:|
| 6 hours | +0.00926 | +0.00684 to +0.01161 |
| 24 hours | −0.00102 | −0.00263 to +0.00052 |
| 3 days | −0.00494 | −0.00598 to −0.00394 |
| 7 days | −0.00321 | −0.00392 to −0.00255 |

The 24-hour interval includes zero. Longer horizons favor routine forecasts. [Hourly estimates](../reference/hourly_brier_gain.csv)

## Missing fields

### Published results and repository rerun

[Section 5.5 and Fig. 7(a), p. 9](https://doi.org/10.1016/j.tbs.2026.101461) report the same rounded reductions as the submitted revision. The public code uses the corrected evaluation. Both analyses favor weighting possible values by their probabilities over choosing the most likely value (hard imputation).

Each field is masked separately for all actions. The table reports mean joint NLL for hard imputation minus mean joint NLL for probability weighting with Qwen3-Embedding-0.6B. Larger positive values favor weighting.

| Missing field | Published Fig. 7(a) | Repository rerun |
|---|---:|---:|
| Target category | 0.031 | 0.0422 |
| Action type | 0.123 | 0.1204 |

The rerun values come from `hard_vs_marginal` in [the archived aggregates](../reference/missing.json). The JSON stores the reverse difference, so negate `marginal_minus_argmax.mean_difference` to obtain the reductions above.

The original text mask missed some target categories with multi-digit POI aliases. The repository rerun also moved TF-IDF vocabulary fitting inside each inner training fold. Estimators were refitted. The action-type input texts were unchanged. The two implementation changes alone do not establish the cause of the small action-type difference.

### Other reference points

Fig. 7(b–c) measures excess NLL relative to complete fields. The comparison with leaving the field unestimated answers a different question. Under that comparison, weighting reduced NLL by only 0.0016 for target category and 0.1187 for action type in the corrected evaluation. Complete-field predictions were unaffected.

[Corrected aggregates](../reference/missing.json) · [Reproduction instructions](experiments.md#missing-fields) · [Home](../README.md)


## 中文实验图表

<picture>
  <source media="(max-width: 680px) and (prefers-color-scheme: dark)" srcset="../assets/gains-zh-mobile-dark.png">
  <source media="(max-width: 680px)" srcset="../assets/gains-zh-mobile-light.png">
  <source media="(prefers-color-scheme: dark)" srcset="../assets/gains-zh-dark.png">
  <img src="../assets/gains-zh-light.png" alt="仅有动作指向的地点改善最大。6 小时时 AR-MPP 更准，3 天和 7 天时规律模型更准。" width="100%">
</picture>

*两图均用 Routine-MTPP 的指标值减去 AR-MPP 的指标值。正值表示 AR-MPP 表现更好，误差线为 95% 置信区间。*

- **目的地类型**　历史停留中未出现、但有数字动作指向的地点，联合负对数似然（NLL）降幅最大。两者均无的地点归入 NEW。
- **预测时距**　Brier 分数衡量模型预测给定时间内是否开始下一次停留的概率误差。6 小时时 AR-MPP 更准，24 小时的差异区间跨过零，3 天和 7 天时 Routine-MTPP 更准。

[返回中文首页](../README_CN.md)
