#!/usr/bin/env python
"""Generate prespecified exploratory AR-MPP diagnostics and figures.

The script never parses confirmatory payloads. It refits only the already
selected frozen outer-fold models, verifies reproduction, exports source data,
and renders all figures with matplotlib.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"

import numpy as np
import pandas as pd
import torch
from scipy.stats import norm
from sklearn.model_selection import GroupKFold


HERE = Path(__file__).resolve().parent
STUDY = PROJECT = Path(__file__).resolve().parents[2]

import ar_mpp.data.preprocessing as source
import ar_mpp.evaluation.likelihood as diagnostics
import ar_mpp.evaluation.forecasting as secondary
import ar_mpp.training.cross_validation as lampp


COLORS = {
    "routine": "#777777",
    "ar": "#0F6FAE",
    "action": "#E69F00",
    "positive": "#2E8B57",
    "negative": "#C65D35",
    "pink": "#CC79A7",
    "teal": "#2A9D8F",
    "violet": "#7A6FB0",
    "light_blue": "#DCECF5",
    "light_orange": "#F8E7BF",
    "light_grey": "#E7E7E7",
    "dark": "#263238",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT
        / "LBS-IntentBench"
        / "data"
        / "task3_gmt"
        / "next_step_mobility_prediction.csv",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=STUDY / "outputs" / "splits" / "user_split_manifest.csv",
    )
    parser.add_argument(
        "--primary-config",
        type=Path,
        default=STUDY / "configs" / "ar_mpp.json",
    )
    parser.add_argument(
        "--analysis-config",
        type=Path,
        default=STUDY / "configs" / "diagnostics.json",
    )
    parser.add_argument(
        "--primary-results",
        type=Path,
        default=STUDY / "outputs" / "cross_validation" / "nested_results.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=STUDY / "outputs" / "diagnostics",
    )
    parser.add_argument("--compute-only", action="store_true")
    parser.add_argument("--plot-only", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def apply_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 7.5,
            "axes.labelsize": 8,
            "axes.titlesize": 9,
            "axes.titleweight": "bold",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
        }
    )


def save_figure(fig: plt.Figure, base: Path, dpi: int = 300) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def cumulative_hazard_array(
    value: np.ndarray | float, mu: float, sigma: float
) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    safe = np.maximum(values, 1e-12)
    result = -norm.logsf((np.log(safe) - mu) / sigma)
    return np.where(values <= 0.0, 0.0, result)


def lognormal_pdf_array(
    value: np.ndarray | float, mu: np.ndarray | float, sigma: float
) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    mus = np.asarray(mu, dtype=np.float64)
    safe = np.maximum(values, 1e-12)
    z = (np.log(safe) - mus) / sigma
    result = np.exp(-0.5 * z * z) / (safe * sigma * math.sqrt(2.0 * math.pi))
    return np.where(values <= 0.0, 0.0, result)


def lognormal_cdf_array(
    value: np.ndarray | float, mu: np.ndarray | float, sigma: float
) -> np.ndarray:
    values = np.asarray(value, dtype=np.float64)
    mus = np.asarray(mu, dtype=np.float64)
    safe = np.maximum(values, 1e-12)
    result = norm.cdf((np.log(safe) - mus) / sigma)
    return np.where(values <= 0.0, 0.0, result)


def routine_hazard(duration: float, mu: float, sigma: float) -> float:
    z = (math.log(max(duration, 1e-12)) - mu) / sigma
    log_hazard = (
        -math.log(max(duration, 1e-12))
        - math.log(sigma)
        - 0.5 * math.log(2.0 * math.pi)
        - 0.5 * z * z
        - norm.logsf(z)
    )
    return float(math.exp(min(700.0, max(-700.0, log_hazard))))


def softmax(scores: np.ndarray) -> np.ndarray:
    shifted = scores - float(np.max(scores))
    values = np.exp(shifted)
    return values / float(np.sum(values))


def component_field(component: lampp.ActionComponent, prefix: str) -> str:
    wanted = f"{prefix}="
    for key in component.features:
        if key.startswith(wanted):
            return key.split("=", 1)[1]
    return "missing"


def component_distance(component: lampp.ActionComponent) -> float:
    if component.features.get("distance_missing", 0.0) >= 0.5:
        return math.nan
    return float(component.features.get("log_distance", math.nan))


def bootstrap_mean(
    values: Sequence[float], replicates: int, seed: int
) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    array = array[np.isfinite(array)]
    if not len(array):
        return {"mean": math.nan, "ci_lower": math.nan, "ci_upper": math.nan}
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(replicates, len(array)))
    draws = array[indices].mean(axis=1)
    return {
        "mean": float(array.mean()),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
    }


def user_summary(
    frame: pd.DataFrame,
    value: str,
    replicates: int,
    seed: int,
) -> dict[str, float]:
    users = frame.groupby("user_id", sort=True)[value].mean()
    result = bootstrap_mean(users.to_numpy(), replicates, seed)
    result.update(
        {
            "users": int(users.size),
            "positive_fraction": float((users > 0.0).mean()),
        }
    )
    return result


def candidate_support_group(
    interval: lampp.RiskInterval,
    components: Sequence[lampp.ActionComponent],
) -> str:
    observed = next(
        candidate for candidate in interval.candidates if candidate.observed
    )
    matching = any(
        components[action_id].target == interval.outcome_poi
        for action_id in interval.active_action_ids
    )
    if observed.kind == "visited":
        return "history + action" if matching else "history only"
    if observed.kind == "unvisited_exact":
        return "action only"
    return "NEW"


def evaluate_fold(
    fold: int,
    selected_intervals: Sequence[lampp.RiskInterval],
    components: Sequence[lampp.ActionComponent],
    batch: lampp.Batch,
    routine_model: lampp.LamppModel,
    learned_model: lampp.LamppModel,
    hourly_horizons: np.ndarray,
    calibration_horizons: set[int],
    action_types: Sequence[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, float]]:
    routine_parameters = diagnostics.parameter_arrays(routine_model, batch)
    learned_parameters = diagnostics.parameter_arrays(learned_model, batch)
    with torch.no_grad():
        routine_nll_tensor, _ = routine_model.interval_nll(batch)
        learned_nll_tensor, learned_attribution_tensor = learned_model.interval_nll(
            batch
        )
    routine_nll = routine_nll_tensor.detach().cpu().numpy().astype(np.float64)
    learned_nll = learned_nll_tensor.detach().cpu().numpy().astype(np.float64)
    attribution = learned_attribution_tensor.detach().cpu().numpy().astype(np.float64)

    event_rows: list[dict[str, Any]] = []
    interval_rows: list[dict[str, Any]] = []
    calibration_rows: list[dict[str, Any]] = []
    brier_sums: dict[str, dict[str, np.ndarray]] = {
        mode: defaultdict(lambda: np.zeros(len(hourly_horizons), dtype=np.float64))
        for mode in ("routine", "ar_mpp")
    }
    brier_counts: defaultdict[str, np.ndarray] = defaultdict(
        lambda: np.zeros(len(hourly_horizons), dtype=np.int64)
    )
    candidate_cursor = 0
    max_decomposition_error = 0.0
    max_model_error = 0.0

    for interval_index, interval in enumerate(selected_intervals):
        duration = float(interval.duration_hours)
        event = interval.has_event
        action_ids = np.asarray(interval.active_action_ids, dtype=np.int64)
        lower = np.asarray(interval.action_lower_hours, dtype=np.float64)
        upper = np.asarray(interval.action_upper_hours, dtype=np.float64)

        mu_routine = float(routine_parameters["routine_mu"][interval_index])
        sigma_routine = float(routine_parameters["routine_sigma"])
        mu_learned = float(learned_parameters["routine_mu"][interval_index])
        sigma_learned = float(learned_parameters["routine_sigma"])
        routine_exposure = float(
            cumulative_hazard_array(duration, mu_routine, sigma_routine)
        )
        learned_exposure = float(
            cumulative_hazard_array(duration, mu_learned, sigma_learned)
        )

        action_integral = np.zeros(len(action_ids), dtype=np.float64)
        event_action_density = np.zeros(len(action_ids), dtype=np.float64)
        if len(action_ids):
            alpha = learned_parameters["action_alpha"][action_ids]
            action_mu = learned_parameters["action_mu"][action_ids]
            action_sigma = float(learned_parameters["action_sigma"])
            action_integral = alpha * np.maximum(
                0.0,
                lognormal_cdf_array(upper, action_mu, action_sigma)
                - lognormal_cdf_array(lower, action_mu, action_sigma),
            )
            if event:
                event_action_density = alpha * lognormal_pdf_array(
                    upper, action_mu, action_sigma
                )
        total_integral = float(action_integral.sum())

        routine_time = routine_exposure
        learned_time = learned_exposure + total_integral
        routine_place = 0.0
        learned_place = 0.0
        routine_marked = math.nan
        learned_marked = math.nan
        matching_density = 0.0
        all_density = float(event_action_density.sum()) if event else 0.0
        group = "censored"
        routine_probs = np.empty(0)
        learned_probs = np.empty(0)
        observed_index = -1
        conflict = math.nan
        entropy = math.nan
        normalized_entropy = math.nan
        routine_correct = math.nan
        learned_correct = math.nan
        routine_top1 = math.nan
        learned_top1 = math.nan
        matching_positions: list[int] = []

        if event:
            candidate_count = len(interval.candidates)
            candidate_rows = (
                batch.candidate_features[
                    candidate_cursor : candidate_cursor + candidate_count
                ]
                .detach()
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            candidate_cursor += candidate_count
            observed_index = next(
                index
                for index, candidate in enumerate(interval.candidates)
                if candidate.observed
            )
            routine_marks = softmax(candidate_rows @ routine_parameters["mark_weights"])
            learned_marks = softmax(candidate_rows @ learned_parameters["mark_weights"])
            h_routine = routine_hazard(duration, mu_routine, sigma_routine)
            h_learned = routine_hazard(duration, mu_learned, sigma_learned)
            routine_intensity = h_routine * routine_marks
            learned_intensity = h_learned * learned_marks
            candidate_index = {
                candidate.poi: index
                for index, candidate in enumerate(interval.candidates)
            }
            for position, (action_id, density) in enumerate(
                zip(action_ids.tolist(), event_action_density.tolist(), strict=True)
            ):
                target_index = candidate_index[components[action_id].target]
                learned_intensity[target_index] += density
                if components[action_id].target == interval.outcome_poi:
                    matching_positions.append(position)
            routine_probs = routine_intensity / float(routine_intensity.sum())
            learned_probs = learned_intensity / float(learned_intensity.sum())
            routine_marked = float(routine_intensity[observed_index])
            learned_marked = float(learned_intensity[observed_index])
            matching_density = float(
                event_action_density[matching_positions].sum()
                if matching_positions
                else 0.0
            )
            routine_time -= math.log(max(h_routine, 1e-300))
            learned_time -= math.log(max(h_learned + all_density, 1e-300))
            routine_place = -math.log(max(float(routine_probs[observed_index]), 1e-300))
            learned_place = -math.log(max(float(learned_probs[observed_index]), 1e-300))
            conflict = 0.5 * float(np.abs(learned_probs - routine_probs).sum())
            entropy = -float(
                np.sum(routine_probs * np.log(np.clip(routine_probs, 1e-300, 1.0)))
            )
            normalized_entropy = (
                entropy / math.log(candidate_count) if candidate_count > 1 else 0.0
            )
            routine_correct = float(routine_probs[observed_index])
            learned_correct = float(learned_probs[observed_index])
            routine_top1 = float(observed_index == int(np.argmax(routine_probs)))
            learned_top1 = float(observed_index == int(np.argmax(learned_probs)))
            group = candidate_support_group(interval, components)

        routine_decomposed = routine_time + routine_place
        learned_decomposed = learned_time + learned_place
        max_decomposition_error = max(
            max_decomposition_error,
            abs((routine_time + routine_place) - routine_decomposed),
            abs((learned_time + learned_place) - learned_decomposed),
        )
        max_model_error = max(
            max_model_error,
            abs(routine_decomposed - float(routine_nll[interval_index])),
            abs(learned_decomposed - float(learned_nll[interval_index])),
        )

        type_integrals: dict[str, float] = {name: 0.0 for name in action_types}
        type_matching: dict[str, float] = {name: 0.0 for name in action_types}
        active_types: list[str] = []
        for position, action_id in enumerate(action_ids.tolist()):
            name = secondary.action_type(components[action_id])
            active_types.append(name)
            if name in type_integrals:
                type_integrals[name] += float(action_integral[position])
                if position in matching_positions:
                    type_matching[name] += float(event_action_density[position])

        row: dict[str, Any] = {
            "user_id": interval.user_id,
            "fold": fold,
            "interval_end": interval.end.isoformat(),
            "has_event": int(event),
            "duration_hours": duration,
            "routine_nll": float(routine_nll[interval_index]),
            "ar_mpp_nll": float(learned_nll[interval_index]),
            "joint_gain": float(
                routine_nll[interval_index] - learned_nll[interval_index]
            ),
            "routine_time_nll": routine_time,
            "ar_mpp_time_nll": learned_time,
            "time_gain": routine_time - learned_time,
            "routine_place_nll": routine_place,
            "ar_mpp_place_nll": learned_place,
            "place_gain": routine_place - learned_place,
            "action_attribution": float(attribution[interval_index]),
            "active_actions": int(len(action_ids)),
            "unique_active_targets": int(
                len({components[action_id].target for action_id in action_ids.tolist()})
            ),
            "active_types": "|".join(sorted(set(active_types))),
        }
        for name in action_types:
            removed_nll = learned_exposure + total_integral - type_integrals[name]
            if event:
                removed_marked = learned_marked - type_matching[name]
                removed_nll -= math.log(max(removed_marked, 1e-300))
            row[f"remove_{name}_nll"] = removed_nll
            row[f"remove_{name}_minus_full"] = removed_nll - float(
                learned_nll[interval_index]
            )
        interval_rows.append(row)

        if event:
            matching_ids = [action_ids[position] for position in matching_positions]
            matching_types = [
                secondary.action_type(components[action_id])
                for action_id in matching_ids
            ]
            latest_id: int | None = None
            if matching_ids:
                latest_id = max(
                    matching_ids, key=lambda action_id: components[action_id].time
                )
            event_rows.append(
                {
                    **row,
                    "support_group": group,
                    "candidate_count": len(interval.candidates),
                    "conflict_tv": conflict,
                    "routine_entropy": entropy,
                    "routine_entropy_normalized": normalized_entropy,
                    "routine_correct_probability": routine_correct,
                    "ar_mpp_correct_probability": learned_correct,
                    "routine_top1": routine_top1,
                    "ar_mpp_top1": learned_top1,
                    "top1_gain": learned_top1 - routine_top1,
                    "matching_actions": len(matching_ids),
                    "matching_types": "|".join(sorted(set(matching_types))),
                    "latest_matching_type": (
                        secondary.action_type(components[latest_id])
                        if latest_id is not None
                        else "none"
                    ),
                    "latest_matching_delay_hours": (
                        (interval.end - components[latest_id].time).total_seconds()
                        / 3600.0
                        if latest_id is not None
                        else math.nan
                    ),
                    "latest_target_category": (
                        component_field(components[latest_id], "target_category")
                        if latest_id is not None
                        else "none"
                    ),
                    "latest_log_distance": (
                        component_distance(components[latest_id])
                        if latest_id is not None
                        else math.nan
                    ),
                }
            )

        landmark_times = [interval.start]
        landmark_times.extend(
            sorted(
                {
                    components[action_id].time
                    for action_id in interval.active_action_ids
                    if interval.start < components[action_id].time < interval.end
                }
            )
        )
        for landmark in landmark_times:
            elapsed = (landmark - interval.start).total_seconds() / 3600.0
            remaining = (interval.end - landmark).total_seconds() / 3600.0
            if event:
                known_mask = np.ones(len(hourly_horizons), dtype=bool)
                outcome = (remaining <= hourly_horizons).astype(np.float64)
            else:
                known_mask = remaining >= hourly_horizons
                outcome = np.zeros(len(hourly_horizons), dtype=np.float64)
            if not np.any(known_mask):
                continue
            routine_increment = cumulative_hazard_array(
                elapsed + hourly_horizons, mu_routine, sigma_routine
            ) - cumulative_hazard_array(elapsed, mu_routine, sigma_routine)
            learned_increment = cumulative_hazard_array(
                elapsed + hourly_horizons, mu_learned, sigma_learned
            ) - cumulative_hazard_array(elapsed, mu_learned, sigma_learned)
            known_ids = [
                action_id
                for action_id in interval.active_action_ids
                if components[action_id].time <= landmark
            ]
            if known_ids:
                ids = np.asarray(known_ids, dtype=np.int64)
                delays = np.asarray(
                    [
                        (landmark - components[action_id].time).total_seconds() / 3600.0
                        for action_id in known_ids
                    ],
                    dtype=np.float64,
                )
                alpha = learned_parameters["action_alpha"][ids]
                mus = learned_parameters["action_mu"][ids]
                sigma = float(learned_parameters["action_sigma"])
                upper_cdf = lognormal_cdf_array(
                    delays[:, None] + hourly_horizons[None, :],
                    mus[:, None],
                    sigma,
                )
                lower_cdf = lognormal_cdf_array(delays[:, None], mus[:, None], sigma)
                learned_increment += np.sum(
                    alpha[:, None] * np.maximum(0.0, upper_cdf - lower_cdf),
                    axis=0,
                )
            probabilities = {
                "routine": 1.0 - np.exp(-routine_increment),
                "ar_mpp": 1.0 - np.exp(-learned_increment),
            }
            for mode, probability in probabilities.items():
                residual = (probability - outcome) ** 2
                brier_sums[mode][interval.user_id][known_mask] += residual[known_mask]
            brier_counts[interval.user_id][known_mask] += 1
            for horizon in calibration_horizons:
                index = horizon - int(hourly_horizons[0])
                if index < 0 or index >= len(hourly_horizons) or not known_mask[index]:
                    continue
                calibration_rows.append(
                    {
                        "user_id": interval.user_id,
                        "fold": fold,
                        "horizon_hours": horizon,
                        "routine_probability": float(probabilities["routine"][index]),
                        "ar_mpp_probability": float(probabilities["ar_mpp"][index]),
                        "outcome": float(outcome[index]),
                    }
                )

    if candidate_cursor != len(batch.candidate_features):
        raise AssertionError("Candidate rows were not consumed exactly once")
    brier_rows: list[dict[str, Any]] = []
    for user_id in sorted(brier_counts):
        count = brier_counts[user_id]
        for index, horizon in enumerate(hourly_horizons.astype(int).tolist()):
            if count[index] <= 0:
                continue
            brier_rows.append(
                {
                    "user_id": user_id,
                    "fold": fold,
                    "horizon_hours": horizon,
                    "landmarks": int(count[index]),
                    "routine_brier": float(
                        brier_sums["routine"][user_id][index] / count[index]
                    ),
                    "ar_mpp_brier": float(
                        brier_sums["ar_mpp"][user_id][index] / count[index]
                    ),
                }
            )
    checks = {
        "max_decomposition_error": max_decomposition_error,
        "max_model_nll_reconstruction_error": max_model_error,
    }
    return (
        pd.DataFrame(event_rows),
        pd.DataFrame(interval_rows),
        pd.DataFrame(brier_rows),
        pd.DataFrame(calibration_rows),
        checks,
    )


def summarise_group(
    frame: pd.DataFrame,
    group_column: str,
    group_value: Any,
    value_columns: Sequence[str],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    subset = frame.loc[frame[group_column] == group_value].copy()
    result: dict[str, Any] = {
        "group": group_value,
        "events": int(len(subset)),
        "users": int(subset["user_id"].nunique()),
    }
    for offset, value in enumerate(value_columns):
        summary = user_summary(subset, value, replicates, seed + offset)
        for key, number in summary.items():
            result[f"{value}_{key}"] = number
    return result


def binned_summary(
    frame: pd.DataFrame,
    x_column: str,
    value_columns: Sequence[str],
    bins: int,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    subset = frame.loc[np.isfinite(frame[x_column])].copy()
    subset["bin"] = pd.qcut(subset[x_column], q=bins, duplicates="drop", labels=False)
    rows: list[dict[str, Any]] = []
    for bin_id, group in subset.groupby("bin", observed=True, sort=True):
        row: dict[str, Any] = {
            "bin": int(bin_id),
            "x_mean": float(group[x_column].mean()),
            "x_min": float(group[x_column].min()),
            "x_max": float(group[x_column].max()),
            "events": int(len(group)),
            "users": int(group["user_id"].nunique()),
        }
        for offset, value in enumerate(value_columns):
            summary = user_summary(
                group, value, replicates, seed + int(bin_id) * 17 + offset
            )
            for key, number in summary.items():
                row[f"{value}_{key}"] = number
        rows.append(row)
    return pd.DataFrame(rows)


def action_realisation_records(
    timelines: Sequence[source.UserTimeline],
    intervals: Sequence[lampp.RiskInterval],
    components: Sequence[lampp.ActionComponent],
) -> pd.DataFrame:
    realised_at: dict[int, Any] = {}
    for interval in intervals:
        if not interval.has_event:
            continue
        for action_id in interval.active_action_ids:
            if components[action_id].target == interval.outcome_poi:
                realised_at.setdefault(action_id, interval.end)
    current_time = {timeline.user_id: timeline.current_time for timeline in timelines}
    rows: list[dict[str, Any]] = []
    for action_id, component in enumerate(components):
        end = realised_at.get(action_id, current_time[component.user_id])
        duration = max(0.0, (end - component.time).total_seconds() / 3600.0)
        rows.append(
            {
                "action_id": action_id,
                "user_id": component.user_id,
                "action_type": secondary.action_type(component),
                "target_category": component_field(component, "target_category"),
                "log_distance": component_distance(component),
                "duration_hours": duration,
                "realised": int(action_id in realised_at),
            }
        )
    return pd.DataFrame(rows)


def weighted_km_at_grid(
    durations: np.ndarray,
    events: np.ndarray,
    record_users: np.ndarray,
    user_weights: np.ndarray,
    grid: np.ndarray,
) -> np.ndarray:
    order = np.argsort(durations, kind="mergesort")
    times = durations[order]
    event_values = events[order]
    weights = user_weights[record_users[order]]
    if not float(weights.sum()):
        return np.full(len(grid), np.nan)
    starts = np.r_[0, np.flatnonzero(np.diff(times)) + 1]
    unique_times = times[starts]
    risk = np.cumsum(weights[::-1])[::-1][starts]
    event_weight = np.add.reduceat(weights * event_values, starts)
    valid = (event_weight > 0.0) & (risk > 0.0)
    increments = np.zeros(len(unique_times), dtype=np.float64)
    increments[valid] = np.log1p(
        -np.minimum(event_weight[valid] / risk[valid], 1.0 - 1e-12)
    )
    log_survival = np.cumsum(increments)
    positions = np.searchsorted(unique_times, grid, side="right") - 1
    survival = np.ones(len(grid), dtype=np.float64)
    mask = positions >= 0
    survival[mask] = np.exp(log_survival[positions[mask]])
    return 1.0 - survival


def realisation_curves(
    records: pd.DataFrame,
    grid: np.ndarray,
    action_types: Sequence[str],
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    all_users = sorted(records["user_id"].unique().tolist())
    user_index = {user: index for index, user in enumerate(all_users)}
    groups = ["all", *action_types]
    rng = np.random.default_rng(seed)
    bootstrap_weights = rng.multinomial(
        len(all_users), np.full(len(all_users), 1.0 / len(all_users)), size=replicates
    )
    rows: list[dict[str, Any]] = []
    for group_index, group in enumerate(groups):
        subset = (
            records if group == "all" else records.loc[records["action_type"] == group]
        )
        durations = subset["duration_hours"].to_numpy(dtype=np.float64)
        events = subset["realised"].to_numpy(dtype=np.float64)
        record_users = np.asarray(
            [user_index[user] for user in subset["user_id"]], dtype=np.int64
        )
        point = weighted_km_at_grid(
            durations,
            events,
            record_users,
            np.ones(len(all_users), dtype=np.float64),
            grid,
        )
        draws = np.empty((replicates, len(grid)), dtype=np.float64)
        for replicate in range(replicates):
            draws[replicate] = weighted_km_at_grid(
                durations,
                events,
                record_users,
                bootstrap_weights[replicate].astype(np.float64),
                grid,
            )
        for index, hour in enumerate(grid):
            rows.append(
                {
                    "action_type": group,
                    "hours": float(hour),
                    "cumulative_realisation": float(point[index]),
                    "ci_lower": float(np.nanquantile(draws[:, index], 0.025)),
                    "ci_upper": float(np.nanquantile(draws[:, index], 0.975)),
                    "actions": int(len(subset)),
                    "users": int(subset["user_id"].nunique()),
                    "realised_actions": int(subset["realised"].sum()),
                }
            )
    return pd.DataFrame(rows)


def create_source_tables(
    output_dir: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    events = pd.concat(
        [pd.read_csv(path) for path in sorted(output_dir.glob("fold_*_events.csv"))],
        ignore_index=True,
    )
    intervals = pd.concat(
        [pd.read_csv(path) for path in sorted(output_dir.glob("fold_*_intervals.csv"))],
        ignore_index=True,
    )
    brier_users = pd.concat(
        [pd.read_csv(path) for path in sorted(output_dir.glob("fold_*_brier.csv"))],
        ignore_index=True,
    )
    calibration = pd.concat(
        [
            pd.read_csv(path)
            for path in sorted(output_dir.glob("fold_*_calibration.csv"))
        ],
        ignore_index=True,
    )
    source_dir = output_dir / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    events.to_csv(source_dir / "event_diagnostics.csv", index=False)
    intervals.to_csv(source_dir / "interval_diagnostics.csv", index=False)
    brier_users.to_csv(source_dir / "hourly_brier_per_user.csv", index=False)

    replicates = int(config["bootstrap_replicates"])
    seed = int(config["seed"])
    user_gain = (
        intervals.groupby("user_id", sort=True)
        .agg(
            joint_gain=("joint_gain", "mean"),
            time_gain=("time_gain", "mean"),
            place_gain=("place_gain", "mean"),
            intervals=("joint_gain", "size"),
        )
        .reset_index()
    )
    user_gain.to_csv(source_dir / "user_gain.csv", index=False)

    decomposition_rows: list[dict[str, Any]] = []
    for offset, value in enumerate(("joint_gain", "time_gain", "place_gain")):
        result = bootstrap_mean(user_gain[value].to_numpy(), replicates, seed + offset)
        decomposition_rows.append(
            {"component": value, **result, "users": len(user_gain)}
        )
    decomposition = pd.DataFrame(decomposition_rows)
    decomposition.to_csv(source_dir / "nll_decomposition.csv", index=False)

    support_order = ["history only", "history + action", "action only", "NEW"]
    support = pd.DataFrame(
        [
            summarise_group(
                events,
                "support_group",
                group,
                ("joint_gain", "top1_gain"),
                replicates,
                seed + 200 + index * 10,
            )
            for index, group in enumerate(support_order)
        ]
    )
    support.to_csv(source_dir / "destination_support.csv", index=False)

    entropy = binned_summary(
        events,
        "routine_entropy_normalized",
        ("joint_gain", "top1_gain"),
        int(config["relation_bins"]),
        replicates,
        seed + 300,
    )
    entropy.to_csv(source_dir / "routine_entropy_gain.csv", index=False)
    routine_probability = binned_summary(
        events,
        "routine_correct_probability",
        ("joint_gain", "top1_gain"),
        int(config["relation_bins"]),
        replicates,
        seed + 400,
    )
    routine_probability.to_csv(
        source_dir / "routine_correct_probability_gain.csv", index=False
    )

    events["matching_action_group"] = pd.cut(
        events["matching_actions"],
        bins=[-0.5, 0.5, 1.5, 2.5, np.inf],
        labels=["0", "1", "2", "3+"],
    ).astype(str)
    events["competing_target_group"] = pd.cut(
        events["unique_active_targets"],
        bins=[-0.5, 0.5, 1.5, 2.5, 4.5, np.inf],
        labels=["0", "1", "2", "3-4", "5+"],
    ).astype(str)
    repeated_rows: list[dict[str, Any]] = []
    for index, group in enumerate(("0", "1", "2", "3+")):
        repeated_rows.append(
            summarise_group(
                events,
                "matching_action_group",
                group,
                ("joint_gain", "top1_gain"),
                replicates,
                seed + 500 + index * 10,
            )
        )
    repeated = pd.DataFrame(repeated_rows)
    repeated.to_csv(source_dir / "repeated_actions.csv", index=False)
    competing_rows: list[dict[str, Any]] = []
    for index, group in enumerate(("0", "1", "2", "3-4", "5+")):
        competing_rows.append(
            summarise_group(
                events,
                "competing_target_group",
                group,
                ("joint_gain", "top1_gain"),
                replicates,
                seed + 600 + index * 10,
            )
        )
    competing = pd.DataFrame(competing_rows)
    competing.to_csv(source_dir / "competing_targets.csv", index=False)

    type_rows: list[dict[str, Any]] = []
    for index, action_type in enumerate(config["action_types"]):
        value = f"remove_{action_type}_minus_full"
        result = user_summary(intervals, value, replicates, seed + 700 + index)
        # Numerical reconstruction differs from the model tensor by up to
        # about 3e-6, so 1e-5 separates a real component removal from that
        # harmless floating-point floor.
        exposed = intervals.loc[np.abs(intervals[value]) > 1e-5]
        exposed_result = user_summary(exposed, value, replicates, seed + 720 + index)
        type_rows.append(
            {
                "action_type": action_type,
                **result,
                "affected_intervals": int(len(exposed)),
                "affected_users": int(exposed["user_id"].nunique()),
                "affected_mean": exposed_result["mean"],
                "affected_ci_lower": exposed_result["ci_lower"],
                "affected_ci_upper": exposed_result["ci_upper"],
            }
        )
    type_removal = pd.DataFrame(type_rows)
    type_removal.to_csv(source_dir / "postfit_action_type_removal.csv", index=False)

    hourly_rows: list[dict[str, Any]] = []
    for horizon, group in brier_users.groupby("horizon_hours", sort=True):
        values = group["routine_brier"] - group["ar_mpp_brier"]
        result = bootstrap_mean(
            values.to_numpy(), replicates, seed + 800 + int(horizon)
        )
        hourly_rows.append(
            {
                "horizon_hours": int(horizon),
                "users": int(group["user_id"].nunique()),
                "landmarks": int(group["landmarks"].sum()),
                "routine_mean_user_brier": float(group["routine_brier"].mean()),
                "ar_mpp_mean_user_brier": float(group["ar_mpp_brier"].mean()),
                "improvement": result["mean"],
                "ci_lower": result["ci_lower"],
                "ci_upper": result["ci_upper"],
            }
        )
    hourly = pd.DataFrame(hourly_rows)
    hourly.to_csv(source_dir / "hourly_brier_gain.csv", index=False)

    calibration_rows: list[dict[str, Any]] = []
    bin_edges = np.linspace(0.0, 1.0, int(config["calibration_bins"]) + 1)
    for horizon, horizon_frame in calibration.groupby("horizon_hours", sort=True):
        for model, column in (
            ("Routine", "routine_probability"),
            ("AR-MPP", "ar_mpp_probability"),
        ):
            bin_id = np.clip(
                np.digitize(horizon_frame[column], bin_edges, right=True) - 1,
                0,
                len(bin_edges) - 2,
            )
            temporary = horizon_frame.assign(bin=bin_id)
            for current_bin, group in temporary.groupby("bin", sort=True):
                calibration_rows.append(
                    {
                        "horizon_hours": int(horizon),
                        "model": model,
                        "bin": int(current_bin),
                        "predicted_probability": float(group[column].mean()),
                        "observed_fraction": float(group["outcome"].mean()),
                        "landmarks": int(len(group)),
                        "users": int(group["user_id"].nunique()),
                    }
                )
    calibration_bins = pd.DataFrame(calibration_rows)
    calibration_bins.to_csv(source_dir / "calibration_bins.csv", index=False)

    coverage_rows: list[dict[str, Any]] = []
    ordered = events.sort_values("conflict_tv", ascending=False).reset_index(drop=True)
    for index, coverage in enumerate(np.arange(0.1, 1.01, 0.1)):
        retained = ordered.iloc[: max(1, int(math.ceil(coverage * len(ordered))))]
        joint = user_summary(retained, "joint_gain", replicates, seed + 900 + index)
        top1 = user_summary(retained, "top1_gain", replicates, seed + 930 + index)
        coverage_rows.append(
            {
                "event_coverage": coverage,
                "events": int(len(retained)),
                "users": int(retained["user_id"].nunique()),
                "minimum_conflict": float(retained["conflict_tv"].min()),
                "joint_gain": joint["mean"],
                "joint_ci_lower": joint["ci_lower"],
                "joint_ci_upper": joint["ci_upper"],
                "top1_gain": top1["mean"],
                "top1_ci_lower": top1["ci_lower"],
                "top1_ci_upper": top1["ci_upper"],
            }
        )
    coverage_table = pd.DataFrame(coverage_rows)
    coverage_table.to_csv(source_dir / "conflict_coverage_gain.csv", index=False)

    minimum_events = int(config["minimum_group_events"])
    minimum_users = int(config["minimum_group_users"])
    matching = events.loc[events["matching_actions"] > 0].copy()
    screen_tables: list[pd.DataFrame] = []
    for column, label in (
        ("latest_matching_type", "action_type"),
        ("latest_target_category", "target_category"),
    ):
        rows: list[dict[str, Any]] = []
        for index, (group_name, group) in enumerate(
            matching.groupby(column, sort=False)
        ):
            if (
                len(group) < minimum_events
                or group["user_id"].nunique() < minimum_users
            ):
                continue
            result = user_summary(group, "joint_gain", replicates, seed + 1000 + index)
            rows.append(
                {
                    "screen": label,
                    "group": group_name,
                    "events": int(len(group)),
                    "users": int(group["user_id"].nunique()),
                    "joint_gain": result["mean"],
                    "ci_lower": result["ci_lower"],
                    "ci_upper": result["ci_upper"],
                }
            )
        screen_tables.append(pd.DataFrame(rows))
    distance = matching.loc[np.isfinite(matching["latest_log_distance"])].copy()
    if len(distance):
        distance["distance_bin"] = pd.qcut(
            distance["latest_log_distance"], q=4, duplicates="drop", labels=False
        )
        rows = []
        for index, (bin_id, group) in enumerate(
            distance.groupby("distance_bin", observed=True, sort=True)
        ):
            if (
                len(group) < minimum_events
                or group["user_id"].nunique() < minimum_users
            ):
                continue
            result = user_summary(group, "joint_gain", replicates, seed + 1100 + index)
            rows.append(
                {
                    "screen": "log_distance_quartile",
                    "group": f"Q{int(bin_id) + 1}",
                    "x_mean": float(group["latest_log_distance"].mean()),
                    "events": int(len(group)),
                    "users": int(group["user_id"].nunique()),
                    "joint_gain": result["mean"],
                    "ci_lower": result["ci_lower"],
                    "ci_upper": result["ci_upper"],
                }
            )
        screen_tables.append(pd.DataFrame(rows))
    populated_screens = [table for table in screen_tables if len(table)]
    screen = (
        pd.concat(populated_screens, ignore_index=True)
        if populated_screens
        else pd.DataFrame(
            columns=(
                "screen",
                "group",
                "events",
                "users",
                "joint_gain",
                "ci_lower",
                "ci_upper",
            )
        )
    )
    screen.to_csv(source_dir / "action_context_screen.csv", index=False)

    summary = {
        "users": int(intervals["user_id"].nunique()),
        "intervals": int(len(intervals)),
        "events": int(len(events)),
        "mean_joint_gain": float(user_gain["joint_gain"].mean()),
        "mean_time_gain": float(user_gain["time_gain"].mean()),
        "mean_place_gain": float(user_gain["place_gain"].mean()),
        "user_win_fraction": float((user_gain["joint_gain"] > 0.0).mean()),
        "hourly_positive_ci_hours": hourly.loc[
            hourly["ci_lower"] > 0.0, "horizon_hours"
        ]
        .astype(int)
        .tolist(),
        "hourly_adverse_ci_hours": hourly.loc[hourly["ci_upper"] < 0.0, "horizon_hours"]
        .astype(int)
        .tolist(),
    }
    return summary


def export_frozen_sources(output_dir: Path) -> None:
    source_dir = output_dir / "source_data"
    secondary_result = json.loads(
        (STUDY / "outputs" / "forecasting" / "secondary_results.json").read_text(
            encoding="utf-8"
        )
    )
    fixed = json.loads(
        (STUDY / "outputs" / "fixed_decay" / "fixed_decay_results.json").read_text(
            encoding="utf-8"
        )
    )
    placebos = json.loads(
        (STUDY / "outputs" / "placebo" / "placebo_results.json").read_text(
            encoding="utf-8"
        )
    )
    type_only = json.loads(
        (STUDY / "outputs" / "type_only" / "type_only_results.json").read_text(
            encoding="utf-8"
        )
    )
    feature = json.loads(
        (STUDY / "outputs" / "feature_mtpp" / "formal_results.json").read_text(
            encoding="utf-8"
        )
    )

    hours = secondary_result["learned_delay_profiles"]["hours"]
    delay_rows: list[dict[str, Any]] = []
    for action_type, values in secondary_result["learned_delay_profiles"][
        "types"
    ].items():
        for index, hour in enumerate(hours):
            delay_rows.append(
                {
                    "action_type": action_type,
                    "hours": hour,
                    "median_cdf": values["cdf_median"][index],
                    "q25_cdf": values["cdf_q25"][index],
                    "q75_cdf": values["cdf_q75"][index],
                }
            )
    pd.DataFrame(delay_rows).to_csv(
        source_dir / "learned_delay_profiles.csv", index=False
    )

    integrity_rows: list[dict[str, Any]] = []
    window = secondary_result["fixed_window"]["window_minus_routine"]
    decay = fixed["fixed_minus_routine"]
    learned = json.loads(
        (STUDY / "outputs" / "cross_validation" / "nested_results.json").read_text(
            encoding="utf-8"
        )
    )["paired_user_bootstrap"]
    type_only_comparison = type_only["comparisons"]["type_only_minus_routine"]
    methods = [
        (
            "Action type only",
            -type_only_comparison["mean_difference"],
            type_only_comparison,
        ),
        ("Fixed decay", -decay["mean_difference"], decay),
        ("3-h window", -window["mean_difference"], window),
        (
            "Feature fusion",
            -feature["joint_nll"]["feature_augmented_minus_routine"]["mean_difference"],
            feature["joint_nll"]["feature_augmented_minus_routine"],
        ),
        ("AR-MPP", -learned["mean_difference"], learned),
    ]
    for label, gain, interval in methods:
        row = {"kind": "timing_or_model", "label": label, "gain": gain}
        if interval is not None:
            row["ci_lower"] = -float(interval["ci_upper"])
            row["ci_upper"] = -float(interval["ci_lower"])
        integrity_rows.append(row)
    for label, key in (
        ("Authentic linkage", "true"),
        ("Time permuted", "within_user_time"),
        ("Target permuted", "within_user_target"),
        ("Cross-user payload", "cross_user_payload"),
    ):
        item = placebos["conditions"][key]["advantage_bootstrap"]
        integrity_rows.append(
            {
                "kind": "linkage",
                "label": label,
                "gain": -float(item["mean"]),
                "ci_lower": -float(item["ci_upper"]),
                "ci_upper": -float(item["ci_lower"]),
            }
        )
    pd.DataFrame(integrity_rows).to_csv(
        source_dir / "frozen_integrity_controls.csv", index=False
    )

    missing_rows: list[dict[str, Any]] = []
    for field, field_result in secondary_result["missing_rate_sensitivity"].items():
        for rate in field_result["rates"]:
            for model, comparison in rate["comparisons_minus_full"].items():
                missing_rows.append(
                    {
                        "field": field,
                        "missing_rate": 100.0 * float(rate["missing_rate"]),
                        "model": model,
                        "nll_penalty": float(comparison["mean_difference"]),
                        "ci_lower": float(comparison["ci_lower"]),
                        "ci_upper": float(comparison["ci_upper"]),
                        "strongest_non_llm_source": field_result[
                            "strongest_non_llm_source"
                        ],
                    }
                )
    pd.DataFrame(missing_rows).to_csv(
        source_dir / "frozen_missing_rate.csv", index=False
    )


def plot_point_intervals(
    ax: plt.Axes,
    frame: pd.DataFrame,
    label_column: str,
    estimate: str,
    lower: str,
    upper: str,
    color: str = COLORS["ar"],
) -> None:
    y = np.arange(len(frame))[::-1]
    estimates = frame[estimate].to_numpy(float)
    lo = frame[lower].to_numpy(float)
    hi = frame[upper].to_numpy(float)
    ax.errorbar(
        estimates,
        y,
        xerr=np.vstack([estimates - lo, hi - estimates]),
        fmt="o",
        color=color,
        ecolor=color,
        capsize=2.5,
        lw=1.2,
        ms=4.5,
    )
    ax.axvline(0.0, color=COLORS["dark"], lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels(frame[label_column])


def plot_all(output_dir: Path, config: dict[str, Any]) -> None:
    apply_style()
    source_dir = output_dir / "source_data"
    figure_dir = output_dir / "figures"
    dpi = int(config["png_dpi"])

    decomposition = pd.read_csv(source_dir / "nll_decomposition.csv")
    labels = {
        "joint_gain": "Joint NLL",
        "time_gain": "Event time",
        "place_gain": "Place",
    }
    decomposition["label"] = decomposition["component"].map(labels)
    fig, ax = plt.subplots(figsize=(3.35, 2.3))
    plot_point_intervals(ax, decomposition, "label", "mean", "ci_lower", "ci_upper")
    ax.set_xlabel("Mean user NLL improvement (Routine − AR-MPP)")
    ax.set_title("Joint gain is decomposed into time and place")
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e01_nll_decomposition", dpi)

    user_gain = pd.read_csv(source_dir / "user_gain.csv")
    values = np.sort(user_gain["joint_gain"].to_numpy(float))
    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    ax.plot(
        values, np.arange(1, len(values) + 1) / len(values), color=COLORS["ar"], lw=1.8
    )
    ax.axvline(0.0, color=COLORS["dark"], lw=0.8)
    win = float((values > 0.0).mean())
    ax.text(
        0.03,
        0.92,
        f"{100 * win:.1f}% of users improve",
        transform=ax.transAxes,
        color=COLORS["ar"],
        fontweight="bold",
    )
    ax.set_xlabel("Mean interval NLL improvement per user")
    ax.set_ylabel("Cumulative fraction of users")
    ax.set_title("Predictive gains are broadly distributed")
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e02_user_gain_ecdf", dpi)

    support = pd.read_csv(source_dir / "destination_support.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))
    plot_point_intervals(
        axes[0],
        support,
        "group",
        "joint_gain_mean",
        "joint_gain_ci_lower",
        "joint_gain_ci_upper",
    )
    axes[0].set_xlabel("Mean user NLL improvement")
    axes[0].set_title("Joint likelihood")
    plot_point_intervals(
        axes[1],
        support,
        "group",
        "top1_gain_mean",
        "top1_gain_ci_lower",
        "top1_gain_ci_upper",
        COLORS["action"],
    )
    axes[1].set_xlabel("Mean user Top-1 improvement")
    axes[1].set_title("Exact-place accuracy")
    for ax in axes:
        ax.grid(axis="x", color="#EEEEEE", lw=0.7)
    fig.suptitle(
        "Destination support identifies where actions add value",
        y=1.02,
        fontsize=9,
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e03_destination_support", dpi)

    hourly = pd.read_csv(source_dir / "hourly_brier_gain.csv")
    fig, ax = plt.subplots(figsize=(7.0, 2.65))
    x = hourly["horizon_hours"].to_numpy(float)
    y = hourly["improvement"].to_numpy(float)
    ax.fill_between(
        x,
        hourly["ci_lower"],
        hourly["ci_upper"],
        color=COLORS["light_blue"],
        alpha=0.9,
        linewidth=0,
    )
    ax.plot(x, y, color=COLORS["ar"], lw=1.6)
    ax.axhline(0.0, color=COLORS["dark"], lw=0.8)
    for horizon in config["calibration_horizons_hours"]:
        row = hourly.loc[hourly["horizon_hours"] == horizon].iloc[0]
        ax.plot(horizon, row["improvement"], "o", color=COLORS["action"], ms=4)
        ax.text(horizon, row["improvement"], f" {horizon} h", va="bottom", fontsize=6.5)
    ax.set_xlabel("Forecast horizon (hours)")
    ax.set_ylabel("Brier improvement (Routine − AR-MPP)")
    ax.set_title("The probability advantage is concentrated at short horizons")
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e04_hourly_brier_gain", dpi)

    calibration = pd.read_csv(source_dir / "calibration_bins.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.0), sharex=True, sharey=True)
    for ax, horizon in zip(
        axes.ravel(), config["calibration_horizons_hours"], strict=True
    ):
        ax.plot([0, 1], [0, 1], ls="--", color="#BBBBBB", lw=0.8)
        subset = calibration.loc[calibration["horizon_hours"] == horizon]
        for model, color, marker in (
            ("Routine", COLORS["routine"], "o"),
            ("AR-MPP", COLORS["ar"], "s"),
        ):
            current = subset.loc[subset["model"] == model]
            ax.plot(
                current["predicted_probability"],
                current["observed_fraction"],
                marker=marker,
                ms=3.5,
                lw=1.1,
                color=color,
                label=model,
            )
        ax.set_title(f"{horizon} h")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axes[1, 0].set_xlabel("Predicted probability")
    axes[1, 1].set_xlabel("Predicted probability")
    axes[0, 0].set_ylabel("Observed fraction")
    axes[1, 0].set_ylabel("Observed fraction")
    axes[0, 0].legend(loc="lower right")
    fig.suptitle(
        "Reliability across prespecified forecast horizons",
        y=1.01,
        fontsize=9,
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e05_calibration", dpi)

    delays = pd.read_csv(source_dir / "learned_delay_profiles.csv")
    realisation = pd.read_csv(source_dir / "action_realisation_curves.csv")
    type_colors = {
        "route": COLORS["ar"],
        "poi_detail": COLORS["action"],
        "search": COLORS["teal"],
        "navi": COLORS["violet"],
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75))
    for action_type, color in type_colors.items():
        group = delays.loc[delays["action_type"] == action_type]
        axes[0].fill_between(
            group["hours"],
            group["q25_cdf"],
            group["q75_cdf"],
            color=color,
            alpha=0.12,
            linewidth=0,
        )
        axes[0].plot(
            group["hours"],
            group["median_cdf"],
            color=color,
            lw=1.4,
            label=action_type.replace("_", " "),
        )
        observed = realisation.loc[realisation["action_type"] == action_type]
        axes[1].fill_between(
            observed["hours"],
            observed["ci_lower"],
            observed["ci_upper"],
            color=color,
            alpha=0.10,
            linewidth=0,
        )
        axes[1].plot(
            observed["hours"],
            observed["cumulative_realisation"],
            color=color,
            marker="o",
            ms=2.8,
            lw=1.2,
            label=action_type.replace("_", " "),
        )
    axes[0].set_xscale("log")
    axes[1].set_xscale("log")
    axes[0].set_xlabel("Delay since action (hours)")
    axes[1].set_xlabel("Time since action (hours)")
    axes[0].set_ylabel("Model-implied kernel CDF")
    axes[1].set_ylabel("Observed target-visit incidence")
    axes[0].set_title("Learned timing update")
    axes[1].set_title("Descriptive realisation process")
    axes[0].legend(ncol=2, loc="lower right")
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e06_timing_and_realisation", dpi)

    type_removal = pd.read_csv(source_dir / "postfit_action_type_removal.csv")
    type_removal["label"] = type_removal["action_type"].str.replace(
        "_", " ", regex=False
    )
    fig, ax = plt.subplots(figsize=(3.35, 2.45))
    plot_point_intervals(
        ax, type_removal, "label", "mean", "ci_lower", "ci_upper", COLORS["action"]
    )
    ax.set_xlabel("NLL increase when fitted component is removed")
    ax.set_title("Held-out reliance on action-type components")
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e07_action_type_removal", dpi)

    repeated = pd.read_csv(source_dir / "repeated_actions.csv")
    competing = pd.read_csv(source_dir / "competing_targets.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))
    for ax, table, title, xlabel in (
        (
            axes[0],
            repeated,
            "Repeated actions naming the observed target",
            "Matching unresolved actions",
        ),
        (axes[1], competing, "Competing action targets", "Distinct active targets"),
    ):
        valid = table.loc[
            (table["events"] >= config["minimum_group_events"])
            & (table["users"] >= config["minimum_group_users"])
        ]
        x_positions = np.arange(len(valid))
        ax.errorbar(
            x_positions,
            valid["joint_gain_mean"],
            yerr=np.vstack(
                [
                    valid["joint_gain_mean"] - valid["joint_gain_ci_lower"],
                    valid["joint_gain_ci_upper"] - valid["joint_gain_mean"],
                ]
            ),
            fmt="o-",
            color=COLORS["ar"],
            capsize=2.5,
            lw=1.2,
        )
        ax.axhline(0.0, color=COLORS["dark"], lw=0.8)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(valid["group"])
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean user NLL improvement")
        ax.set_title(title)
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e08_action_structure", dpi)

    entropy = pd.read_csv(source_dir / "routine_entropy_gain.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))
    axes[0].fill_between(
        entropy["x_mean"],
        entropy["joint_gain_ci_lower"],
        entropy["joint_gain_ci_upper"],
        color=COLORS["light_blue"],
        alpha=0.9,
        linewidth=0,
    )
    axes[0].plot(
        entropy["x_mean"],
        entropy["joint_gain_mean"],
        color=COLORS["ar"],
        marker="o",
        ms=3,
        lw=1.3,
    )
    axes[0].axhline(0.0, color=COLORS["dark"], lw=0.8)
    axes[0].set_xlabel("Normalized routine entropy")
    axes[0].set_ylabel("Mean user NLL improvement")
    axes[0].set_title("Gain versus routine uncertainty")
    routine_probability = pd.read_csv(
        source_dir / "routine_correct_probability_gain.csv"
    )
    axes[1].fill_between(
        routine_probability["x_mean"],
        routine_probability["joint_gain_ci_lower"],
        routine_probability["joint_gain_ci_upper"],
        color=COLORS["light_orange"],
        alpha=0.9,
        linewidth=0,
    )
    axes[1].plot(
        routine_probability["x_mean"],
        routine_probability["joint_gain_mean"],
        color=COLORS["action"],
        marker="o",
        ms=3,
        lw=1.3,
    )
    axes[1].axhline(0.0, color=COLORS["dark"], lw=0.8)
    axes[1].set_xlabel("Routine probability of the observed place")
    axes[1].set_ylabel("Mean user NLL improvement")
    axes[1].set_title("Outcome-conditioned difficulty check")
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e09_routine_support", dpi)

    coverage = pd.read_csv(source_dir / "conflict_coverage_gain.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55))
    axes[0].fill_between(
        100 * coverage["event_coverage"],
        coverage["joint_ci_lower"],
        coverage["joint_ci_upper"],
        color=COLORS["light_blue"],
        alpha=0.9,
        linewidth=0,
    )
    axes[0].plot(
        100 * coverage["event_coverage"],
        coverage["joint_gain"],
        color=COLORS["ar"],
        marker="o",
        ms=3,
        lw=1.3,
    )
    axes[0].set_ylabel("Mean user NLL improvement")
    axes[1].fill_between(
        100 * coverage["event_coverage"],
        coverage["top1_ci_lower"],
        coverage["top1_ci_upper"],
        color=COLORS["light_orange"],
        alpha=0.9,
        linewidth=0,
    )
    axes[1].plot(
        100 * coverage["event_coverage"],
        coverage["top1_gain"],
        color=COLORS["action"],
        marker="o",
        ms=3,
        lw=1.3,
    )
    axes[1].set_ylabel("Mean user Top-1 improvement")
    for ax in axes:
        ax.set_xlabel("Highest-conflict events retained (%)")
        ax.axhline(0.0, color=COLORS["dark"], lw=0.8)
    axes[0].set_title("Joint likelihood")
    axes[1].set_title("Exact-place accuracy")
    fig.suptitle(
        "Routine–action conflict supports selective use",
        y=1.02,
        fontsize=9,
        fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e10_conflict_selectivity", dpi)

    integrity = pd.read_csv(source_dir / "frozen_integrity_controls.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    timing = integrity.loc[integrity["kind"] == "timing_or_model"].copy()
    timing = timing.loc[np.isfinite(timing["ci_lower"])]
    plot_point_intervals(axes[0], timing, "label", "gain", "ci_lower", "ci_upper")
    axes[0].set_xlabel("Joint-NLL improvement over routine")
    axes[0].set_title("Representation and timing")
    linkage = integrity.loc[integrity["kind"] == "linkage"].copy()
    plot_point_intervals(
        axes[1], linkage, "label", "gain", "ci_lower", "ci_upper", COLORS["action"]
    )
    axes[1].set_xlabel("Joint-NLL improvement over routine")
    axes[1].set_title("Authentic linkage")
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e11_integrity_controls", dpi)

    missing = pd.read_csv(source_dir / "frozen_missing_rate.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), sharex=True)
    for ax, field in zip(axes, ("target_category", "action_type"), strict=True):
        subset = missing.loc[missing["field"] == field]
        for model, color, label in (
            ("missing_field", COLORS["routine"], "Field omitted"),
            ("generic_qwen", COLORS["pink"], "Qwen posterior"),
            ("strongest_non_llm", COLORS["ar"], "Best non-LLM"),
        ):
            current = subset.loc[subset["model"] == model]
            ax.plot(
                current["missing_rate"],
                current["nll_penalty"],
                marker="o",
                ms=3,
                lw=1.2,
                color=color,
                label=label,
            )
        ax.axhline(0.0, color=COLORS["dark"], lw=0.8)
        ax.set_xlabel("Actions with field missing (%)")
        ax.set_title(field.replace("_", " ").title())
    axes[0].set_ylabel("NLL penalty versus complete fields")
    axes[0].legend()
    fig.suptitle(
        "Optional missing-field estimation", y=1.02, fontsize=9, fontweight="bold"
    )
    fig.tight_layout()
    save_figure(fig, figure_dir / "fig_e12_optional_missing_fields", dpi)

    screen = pd.read_csv(source_dir / "action_context_screen.csv")
    screens = [
        name
        for name in ("action_type", "target_category", "log_distance_quartile")
        if name in set(screen["screen"])
    ]
    if screens:
        category_labels = {
            "房产": "Real estate",
            "交通出行": "Transport",
            "酒店": "Hotel",
            "公司企业": "Business",
            "购物": "Shopping",
            "生活服务": "Local services",
            "教育培训": "Education",
            "医疗": "Healthcare",
            "美食": "Food",
            "休闲娱乐": "Leisure",
        }
        fig, axes = plt.subplots(
            1, len(screens), figsize=(3.35 * len(screens), 2.8), squeeze=False
        )
        for ax, name in zip(axes.ravel(), screens, strict=True):
            current = (
                screen.loc[screen["screen"] == name].sort_values("joint_gain").copy()
            )
            if name == "target_category":
                current["group"] = current["group"].replace(category_labels)
            plot_point_intervals(
                ax,
                current,
                "group",
                "joint_gain",
                "ci_lower",
                "ci_upper",
                COLORS["teal"],
            )
            ax.set_xlabel("Mean user NLL improvement")
            ax.set_title(name.replace("_", " ").title())
        fig.tight_layout()
        save_figure(fig, figure_dir / "fig_e13_action_context_screen", dpi)


def run_self_check() -> None:
    durations = np.asarray([1.0, 2.0, 3.0])
    events = np.asarray([1.0, 0.0, 1.0])
    users = np.asarray([0, 1, 0], dtype=np.int64)
    grid = np.asarray([0.5, 1.0, 2.0, 3.0])
    curve = weighted_km_at_grid(
        durations, events, users, np.ones(2, dtype=np.float64), grid
    )
    if not np.all(np.diff(curve) >= -1e-12):
        raise AssertionError("Realisation curve must be monotone")
    if abs(float(curve[1]) - 1.0 / 3.0) > 1e-12:
        raise AssertionError("KM event step is incorrect")
    gain = bootstrap_mean([1.0, 2.0, 3.0], 100, 7)
    if abs(gain["mean"] - 2.0) > 1e-12:
        raise AssertionError("Bootstrap mean is incorrect")
    print(json.dumps({"status": "passed", "km_curve": curve.tolist()}))


def compute(args: argparse.Namespace) -> dict[str, Any]:
    primary_config = json.loads(args.primary_config.read_text(encoding="utf-8"))
    analysis_config = json.loads(args.analysis_config.read_text(encoding="utf-8"))
    primary = json.loads(args.primary_results.read_text(encoding="utf-8"))
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = source.read_manifest(args.manifest)
    timelines = source.read_timelines(
        args.input,
        manifest,
        timedelta(minutes=int(primary_config["merge_same_poi_gap_minutes"])),
        include_confirmatory=False,
    )
    intervals, components, place_counts = lampp.build_sequences(
        timelines, int(primary_config["warmup_completed_stays"])
    )
    action_matrix = lampp.hashed_action_matrix(
        components, int(primary_config["action_hash_features"])
    )
    users = np.asarray(sorted({interval.user_id for interval in intervals}))
    splitter = GroupKFold(
        n_splits=int(primary_config["outer_cv_folds"]),
        shuffle=True,
        random_state=int(primary_config["seed"]),
    )
    outer_splits = list(splitter.split(np.zeros((len(users), 1)), groups=users))
    hourly_horizons = np.arange(
        int(analysis_config["hourly_horizons_start"]),
        int(analysis_config["hourly_horizons_end"]) + 1,
        dtype=np.float64,
    )
    calibration_horizons = set(
        int(value) for value in analysis_config["calibration_horizons_hours"]
    )
    fold_checks: list[dict[str, Any]] = []

    for fold, (train_index, test_index) in enumerate(outer_splits):
        event_path = output_dir / f"fold_{fold}_events.csv"
        interval_path = output_dir / f"fold_{fold}_intervals.csv"
        brier_path = output_dir / f"fold_{fold}_brier.csv"
        calibration_path = output_dir / f"fold_{fold}_calibration.csv"
        check_path = output_dir / f"fold_{fold}_checks.json"
        expected = (event_path, interval_path, brier_path, calibration_path, check_path)
        if not args.force and all(path.exists() for path in expected):
            fold_checks.append(json.loads(check_path.read_text(encoding="utf-8")))
            print(f"fold={fold} reused", flush=True)
            continue
        train_users = set(users[train_index].tolist())
        test_users = set(users[test_index].tolist())
        train_batch = lampp.build_batch(
            intervals,
            train_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            device,
        )
        test_batch = lampp.build_batch(
            intervals,
            test_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            device,
        )
        models: dict[str, lampp.LamppModel] = {}
        for mode in ("routine", "learned"):
            settings = primary["folds"][fold][mode]
            models[mode] = lampp.fit_for_epochs(
                train_batch,
                mode,
                float(settings["selected_l2"]),
                int(settings["selected_epochs"]),
                primary_config,
                int(primary_config["seed"]) + fold,
            )
        selected_intervals = [
            interval for interval in intervals if interval.user_id in test_users
        ]
        event_frame, interval_frame, brier_frame, calibration_frame, checks = (
            evaluate_fold(
                fold,
                selected_intervals,
                components,
                test_batch,
                models["routine"],
                models["learned"],
                hourly_horizons,
                calibration_horizons,
                analysis_config["action_types"],
            )
        )
        checks.update(
            {
                "fold": fold,
                "test_users": len(test_users),
                "events": len(event_frame),
                "intervals": len(interval_frame),
            }
        )
        if checks["max_model_nll_reconstruction_error"] > 1e-4:
            raise AssertionError(f"NLL decomposition failed in fold {fold}: {checks}")
        event_frame.to_csv(event_path, index=False)
        interval_frame.to_csv(interval_path, index=False)
        brier_frame.to_csv(brier_path, index=False)
        calibration_frame.to_csv(calibration_path, index=False)
        check_path.write_text(json.dumps(checks, indent=2), encoding="utf-8")
        fold_checks.append(checks)
        del models, train_batch, test_batch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"fold={fold} complete", flush=True)

    records = action_realisation_records(timelines, intervals, components)
    source_dir = output_dir / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    records.to_csv(source_dir / "action_realisation_records.csv", index=False)
    curves = realisation_curves(
        records,
        np.asarray(analysis_config["realisation_grid_hours"], dtype=np.float64),
        analysis_config["action_types"],
        int(analysis_config["bootstrap_replicates"]),
        int(analysis_config["seed"]) + 1200,
    )
    curves.to_csv(source_dir / "action_realisation_curves.csv", index=False)
    # The pre-revision field sweep is superseded by the corrected RQ3 run.
    summary = create_source_tables(output_dir, analysis_config)

    events = pd.read_csv(source_dir / "event_diagnostics.csv")
    intervals_frame = pd.read_csv(source_dir / "interval_diagnostics.csv")
    reproduced = {
        "routine_mean_user_nll": float(
            intervals_frame.groupby("user_id")["routine_nll"].mean().mean()
        ),
        "ar_mpp_mean_user_nll": float(
            intervals_frame.groupby("user_id")["ar_mpp_nll"].mean().mean()
        ),
        "ar_minus_routine": float(
            -intervals_frame.groupby("user_id")["joint_gain"].mean().mean()
        ),
        "routine_top1": float(events.groupby("user_id")["routine_top1"].mean().mean()),
        "ar_mpp_top1": float(events.groupby("user_id")["ar_mpp_top1"].mean().mean()),
    }
    stored = primary["paired_user_bootstrap"]["mean_difference"]
    reproduction_error = abs(reproduced["ar_minus_routine"] - float(stored))
    if reproduction_error > 5e-4:
        raise AssertionError(
            f"Frozen primary NLL was not reproduced: {reproduced}, stored={stored}"
        )
    run_summary = {
        "status": "complete",
        "protocol_version": analysis_config["protocol_version"],
        "exploratory": True,
        "confirmatory_payloads_parsed": 0,
        "device": str(device),
        "fold_checks": fold_checks,
        "reproduction": reproduced,
        "primary_nll_reproduction_abs_error": reproduction_error,
        "summary": summary,
    }
    (output_dir / "exploratory_results.json").write_text(
        json.dumps(run_summary, indent=2), encoding="utf-8"
    )
    return run_summary


def main() -> None:
    args = parse_args()
    if args.self_check:
        run_self_check()
        return
    if args.compute_only and args.plot_only:
        raise ValueError("Choose at most one of --compute-only and --plot-only")
    analysis_config = json.loads(args.analysis_config.read_text(encoding="utf-8"))
    if not args.plot_only:
        result = compute(args)
        print(json.dumps(result["reproduction"], indent=2), flush=True)
    if not args.compute_only:
        plot_all(args.output_dir, analysis_config)
        print(f"figures written to {args.output_dir / 'figures'}", flush=True)


if __name__ == "__main__":
    main()
