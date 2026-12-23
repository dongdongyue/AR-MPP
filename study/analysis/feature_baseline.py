"""Run the added feature-augmented MTPP and destination-support analyses.

The comparator receives the same structured Task 3 action fields as pooled,
time-varying covariates. It retains a valid marked point-process likelihood,
but has no action-level realisation kernel. Confirmatory payloads are never
parsed.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Any, Sequence

import numpy as np
import torch
from scipy.stats import norm
from sklearn.model_selection import GroupKFold
from torch import nn

import mobility_data as source
import likelihood_diagnostics as diagnostics
import nested_cv as lampp


DESTINATION_GROUPS = (
    "familiar_action_target",
    "action_introduced_target",
)
EXPECTED_ACTION_INTRODUCED_EVENTS = 2_051


@dataclass
class FeatureBatch:
    user_ids: np.ndarray
    event_mask: torch.Tensor
    time_features: torch.Tensor
    durations: torch.Tensor
    candidate_features: torch.Tensor
    candidate_interval: torch.Tensor
    observed_candidate_rows: torch.Tensor
    segment_interval: torch.Tensor
    segment_lower: torch.Tensor
    segment_upper: torch.Tensor
    segment_action_features: torch.Tensor
    event_action_features: torch.Tensor
    user_weights: torch.Tensor


def parse_args() -> argparse.Namespace:
    study = Path(__file__).resolve().parents[1]
    project = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project
        / "LBS-IntentBench"
        / "data"
        / "task3_gmt"
        / "next_step_mobility_prediction.csv",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "v4_p0"
        / "user_split_manifest.csv",
    )
    parser.add_argument(
        "--primary-config",
        type=Path,
        default=study
        / "experiments"
        / "configs"
        / "lampp_v1_primary_frozen.json",
    )
    parser.add_argument(
        "--analysis-config",
        type=Path,
        default=study
        / "experiments"
        / "configs"
        / "lampp_feature_augmented_v1.json",
    )
    parser.add_argument(
        "--primary-results",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_v1_nested_converged"
        / "nested_results.json",
    )
    parser.add_argument(
        "--secondary-results",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_tbs_secondary"
        / "secondary_results.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_feature_augmented_v1",
    )
    parser.add_argument("--smoke-fold", type=int, default=None)
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def pooled_action_vector(
    action_ids: Sequence[int],
    action_matrix: np.ndarray,
) -> np.ndarray:
    dimensions = int(action_matrix.shape[1])
    if not action_ids:
        return np.zeros(dimensions + 2, dtype=np.float32)
    indices = np.asarray(action_ids, dtype=np.int64)
    return np.concatenate(
        (
            np.asarray(
                [1.0, math.log1p(len(indices))],
                dtype=np.float32,
            ),
            np.mean(action_matrix[indices], axis=0, dtype=np.float64).astype(
                np.float32
            ),
        )
    )


def recent_action_ids(
    action_ids: Sequence[int],
    components: Sequence[lampp.ActionComponent],
    when: datetime,
    width_hours: float,
) -> list[int]:
    selected: list[int] = []
    for action_id in action_ids:
        age = (when - components[action_id].time).total_seconds() / 3600.0
        if -1e-10 <= age <= width_hours + 1e-10:
            selected.append(action_id)
    return selected


def segment_boundaries(
    interval: lampp.RiskInterval,
    components: Sequence[lampp.ActionComponent],
    width_hours: float,
) -> list[float]:
    boundaries = {0.0, float(interval.duration_hours)}
    for action_id in interval.active_action_ids:
        arrival = (
            components[action_id].time - interval.start
        ).total_seconds() / 3600.0
        expiry = arrival + width_hours
        if 0.0 < arrival < interval.duration_hours:
            boundaries.add(float(arrival))
        if 0.0 < expiry < interval.duration_hours:
            boundaries.add(float(expiry))
    return sorted(boundaries)


def build_feature_batch(
    intervals: Sequence[lampp.RiskInterval],
    selected_users: set[str],
    prior_training_users: set[str],
    place_counts: dict[str, Counter[str]],
    action_matrix: np.ndarray,
    components: Sequence[lampp.ActionComponent],
    width_hours: float,
    device: torch.device,
) -> tuple[FeatureBatch, list[lampp.RiskInterval]]:
    selected = [
        interval for interval in intervals if interval.user_id in selected_users
    ]
    base = lampp.prepare_batch(
        intervals,
        selected_users,
        prior_training_users,
        place_counts,
        action_matrix,
        device,
    )
    base_candidates = base.candidate_features.detach().cpu().numpy()
    candidate_rows: list[np.ndarray] = []
    candidate_cursor = 0
    segment_intervals: list[int] = []
    segment_lower: list[float] = []
    segment_upper: list[float] = []
    segment_features: list[np.ndarray] = []
    event_features: list[np.ndarray] = []

    for interval_index, interval in enumerate(selected):
        event_recent = recent_action_ids(
            interval.active_action_ids,
            components,
            interval.end,
            width_hours,
        )
        event_features.append(
            pooled_action_vector(event_recent, action_matrix)
        )
        if interval.has_event:
            for candidate in interval.candidates:
                matching = [
                    action_id
                    for action_id in event_recent
                    if components[action_id].target == candidate.poi
                ]
                candidate_rows.append(
                    np.concatenate(
                        (
                            base_candidates[candidate_cursor],
                            pooled_action_vector(matching, action_matrix),
                        )
                    ).astype(np.float32)
                )
                candidate_cursor += 1

        boundaries = segment_boundaries(interval, components, width_hours)
        covered = 0.0
        for lower, upper in zip(boundaries[:-1], boundaries[1:], strict=True):
            if upper <= lower:
                continue
            midpoint = interval.start + timedelta(
                hours=0.5 * (lower + upper)
            )
            recent = recent_action_ids(
                interval.active_action_ids,
                components,
                midpoint,
                width_hours,
            )
            segment_intervals.append(interval_index)
            segment_lower.append(lower)
            segment_upper.append(upper)
            segment_features.append(
                pooled_action_vector(recent, action_matrix)
            )
            covered += upper - lower
        if not math.isclose(
            covered,
            interval.duration_hours,
            rel_tol=1e-8,
            abs_tol=1e-8,
        ):
            raise AssertionError("Feature-MTPP segments do not cover exposure")

    if candidate_cursor != len(base_candidates):
        raise AssertionError("Candidate rows were not consumed exactly once")
    action_dimensions = int(action_matrix.shape[1]) + 2
    if not segment_features:
        raise AssertionError("Every positive risk interval needs a segment")
    if candidate_rows:
        candidate_array = np.asarray(candidate_rows, dtype=np.float32)
    else:
        candidate_array = np.empty(
            (0, int(base_candidates.shape[1]) + action_dimensions),
            dtype=np.float32,
        )
    batch = FeatureBatch(
        user_ids=base.user_ids,
        event_mask=base.event_mask,
        time_features=base.time_features,
        durations=base.durations,
        candidate_features=torch.as_tensor(
            candidate_array, dtype=torch.float32, device=device
        ),
        candidate_interval=base.candidate_interval,
        observed_candidate_rows=base.observed_candidate_rows,
        segment_interval=torch.as_tensor(
            segment_intervals, dtype=torch.long, device=device
        ),
        segment_lower=torch.as_tensor(
            segment_lower, dtype=torch.float32, device=device
        ),
        segment_upper=torch.as_tensor(
            segment_upper, dtype=torch.float32, device=device
        ),
        segment_action_features=torch.as_tensor(
            np.asarray(segment_features, dtype=np.float32),
            device=device,
        ),
        event_action_features=torch.as_tensor(
            np.asarray(event_features, dtype=np.float32),
            device=device,
        ),
        user_weights=base.user_weights,
    )
    return batch, selected


def inverse_softplus(value: float) -> float:
    return math.log(math.expm1(max(value, 1e-5)))


class FeatureAugmentedMTPP(nn.Module):
    """Linear pooled-action comparator with a valid dynamic survival term."""

    def __init__(
        self,
        time_dimensions: int,
        candidate_dimensions: int,
        action_dimensions: int,
        routine_median: float,
        routine_log_sd: float,
    ):
        super().__init__()
        self.routine_mu_bias = nn.Parameter(
            torch.tensor(math.log(max(routine_median, 0.1)))
        )
        self.routine_mu_weights = nn.Parameter(torch.zeros(time_dimensions))
        self.routine_sigma_raw = nn.Parameter(
            torch.tensor(inverse_softplus(max(routine_log_sd, 0.3)))
        )
        self.time_action_weights = nn.Parameter(torch.zeros(action_dimensions))
        self.mark_weights = nn.Parameter(torch.zeros(candidate_dimensions))
        with torch.no_grad():
            # The seventh routine candidate field is the training-place prior.
            self.mark_weights[6] = 1.0

    @staticmethod
    def lognormal_log_pdf(
        value: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        safe = torch.clamp(value, min=1e-6)
        log_value = torch.log(safe)
        return (
            -log_value
            - torch.log(sigma)
            - 0.5 * math.log(2.0 * math.pi)
            - 0.5 * ((log_value - mu) / sigma).square()
        )

    @staticmethod
    def cumulative_hazard(
        value: torch.Tensor,
        mu: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        safe = torch.clamp(value, min=1e-6)
        z = (torch.log(safe) - mu) / sigma
        result = -torch.special.log_ndtr(-z)
        return torch.where(value <= 0.0, torch.zeros_like(result), result)

    @staticmethod
    def bounded_score(value: torch.Tensor) -> torch.Tensor:
        # ponytail: linear pooled covariates intentionally cap the comparator's
        # capacity; a sequence encoder is the upgrade if model-capacity, rather
        # than action-realisation structure, becomes the research question.
        return torch.clamp(value, min=-12.0, max=12.0)

    def interval_nll(self, batch: FeatureBatch) -> torch.Tensor:
        sigma = torch.nn.functional.softplus(self.routine_sigma_raw) + 0.05
        mu = self.routine_mu_bias + (
            batch.time_features @ self.routine_mu_weights
        )
        segment_mu = mu[batch.segment_interval]
        upper_hazard = self.cumulative_hazard(
            batch.segment_upper, segment_mu, sigma
        )
        lower_hazard = self.cumulative_hazard(
            batch.segment_lower, segment_mu, sigma
        )
        segment_score = self.bounded_score(
            batch.segment_action_features @ self.time_action_weights
        )
        segment_integral = torch.exp(segment_score) * torch.clamp(
            upper_hazard - lower_hazard, min=0.0
        )
        nll = torch.zeros_like(batch.durations)
        nll.scatter_add_(
            0,
            batch.segment_interval,
            segment_integral,
        )

        event_intervals = torch.nonzero(
            batch.event_mask, as_tuple=False
        ).flatten()
        if not len(event_intervals):
            return nll

        candidate_scores = batch.candidate_features @ self.mark_weights
        maxima = torch.full(
            (len(batch.durations),),
            -torch.inf,
            device=batch.durations.device,
        )
        maxima.scatter_reduce_(
            0,
            batch.candidate_interval,
            candidate_scores,
            reduce="amax",
            include_self=True,
        )
        exp_scores = torch.exp(
            candidate_scores - maxima[batch.candidate_interval]
        )
        denominators = torch.zeros_like(maxima)
        denominators.scatter_add_(
            0, batch.candidate_interval, exp_scores
        )
        log_denominator = maxima + torch.log(
            torch.clamp(denominators, min=1e-30)
        )
        log_mark = (
            candidate_scores[batch.observed_candidate_rows]
            - log_denominator[event_intervals]
        )

        duration = batch.durations[event_intervals]
        event_mu = mu[event_intervals]
        z = (torch.log(duration) - event_mu) / sigma
        log_survival = torch.special.log_ndtr(-z)
        log_hazard = (
            self.lognormal_log_pdf(duration, event_mu, sigma)
            - log_survival
        )
        event_score = self.bounded_score(
            batch.event_action_features[event_intervals]
            @ self.time_action_weights
        )
        nll[event_intervals] = nll[event_intervals] - (
            log_hazard + event_score + log_mark
        )
        return nll


def model_factory(batch: FeatureBatch) -> FeatureAugmentedMTPP:
    durations = batch.durations.detach().cpu().numpy()
    return FeatureAugmentedMTPP(
        time_dimensions=int(batch.time_features.shape[1]),
        candidate_dimensions=int(batch.candidate_features.shape[1]),
        action_dimensions=int(batch.event_action_features.shape[1]),
        routine_median=float(np.median(durations)),
        routine_log_sd=float(np.std(np.log(durations))),
    ).to(batch.durations.device)


def regularization(model: FeatureAugmentedMTPP) -> torch.Tensor:
    return torch.stack(
        (
            model.routine_mu_weights.square().mean(),
            model.time_action_weights.square().mean(),
            model.mark_weights.square().mean(),
        )
    ).sum()


def user_mean_nll(
    model: FeatureAugmentedMTPP,
    batch: FeatureBatch,
) -> tuple[float, dict[str, float], np.ndarray]:
    model.eval()
    with torch.no_grad():
        values = model.interval_nll(batch).detach().cpu().numpy()
    users: dict[str, list[float]] = defaultdict(list)
    for user, value in zip(batch.user_ids.tolist(), values.tolist()):
        users[str(user)].append(float(value))
    per_user = {
        user: float(np.mean(user_values))
        for user, user_values in users.items()
    }
    return float(np.mean(list(per_user.values()))), per_user, values


def train_with_validation(
    train_batch: FeatureBatch,
    validation_batch: FeatureBatch,
    l2: float,
    config: dict[str, Any],
    seed: int,
    *,
    max_epochs: int | None = None,
) -> tuple[FeatureAugmentedMTPP, int, float]:
    torch.manual_seed(seed)
    model = model_factory(train_batch)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config["learning_rate"])
    )
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_validation = math.inf
    stale = 0
    epoch_limit = int(max_epochs or config["max_epochs"])
    for epoch in range(1, epoch_limit + 1):
        model.train()
        optimizer.zero_grad()
        interval_nll = model.interval_nll(train_batch)
        loss = (
            interval_nll * train_batch.user_weights
        ).sum() / train_batch.user_weights.sum()
        loss = loss + float(l2) * regularization(model)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Non-finite feature-augmented MTPP loss"
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip_norm"])
        )
        optimizer.step()
        validation, _, _ = user_mean_nll(model, validation_batch)
        if validation < best_validation - 1e-5:
            best_validation = validation
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= int(config["patience"]):
            break
    model.load_state_dict(best_state)
    return model, max(1, best_epoch), best_validation


def fit_for_epochs(
    batch: FeatureBatch,
    l2: float,
    epochs: int,
    config: dict[str, Any],
    seed: int,
) -> FeatureAugmentedMTPP:
    torch.manual_seed(seed)
    model = model_factory(batch)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config["learning_rate"])
    )
    for _ in range(max(1, epochs)):
        model.train()
        optimizer.zero_grad()
        interval_nll = model.interval_nll(batch)
        loss = (
            interval_nll * batch.user_weights
        ).sum() / batch.user_weights.sum()
        loss = loss + float(l2) * regularization(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip_norm"])
        )
        optimizer.step()
    return model


def select_l2(
    intervals: Sequence[lampp.RiskInterval],
    components: Sequence[lampp.ActionComponent],
    place_counts: dict[str, Counter[str]],
    action_matrix: np.ndarray,
    outer_training_users: np.ndarray,
    width_hours: float,
    config: dict[str, Any],
    device: torch.device,
    seed: int,
    *,
    smoke: bool,
) -> tuple[float, int, dict[str, Any]]:
    splitter = GroupKFold(
        n_splits=2 if smoke else int(config["inner_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    candidates = (
        [float(config["l2_grid"][1])]
        if smoke
        else [float(value) for value in config["l2_grid"]]
    )
    splits = list(
        splitter.split(
            np.zeros((len(outer_training_users), 1)),
            groups=outer_training_users,
        )
    )
    records: dict[str, Any] = {}
    best_l2 = candidates[0]
    best_score = math.inf
    best_epochs: list[int] = []
    for l2 in candidates:
        scores: list[float] = []
        epochs: list[int] = []
        for fold, (train_index, validation_index) in enumerate(splits):
            train_users = set(
                outer_training_users[train_index].tolist()
            )
            validation_users = set(
                outer_training_users[validation_index].tolist()
            )
            train_batch, _ = build_feature_batch(
                intervals,
                train_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                width_hours,
                device,
            )
            validation_batch, _ = build_feature_batch(
                intervals,
                validation_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                width_hours,
                device,
            )
            _, epoch, score = train_with_validation(
                train_batch,
                validation_batch,
                l2,
                config,
                seed + fold,
                max_epochs=40 if smoke else None,
            )
            scores.append(score)
            epochs.append(epoch)
        mean_score = float(np.mean(scores))
        records[str(l2)] = {
            "fold_scores": scores,
            "fold_epochs": epochs,
            "mean_score": mean_score,
        }
        if mean_score < best_score:
            best_score = mean_score
            best_l2 = l2
            best_epochs = epochs
    return best_l2, max(1, int(round(median(best_epochs)))), records


def bootstrap_user_difference(
    first: dict[str, float],
    second: dict[str, float],
    replicates: int,
    seed: int,
) -> dict[str, float]:
    users = sorted(set(first) & set(second))
    if not users:
        raise ValueError("No paired users are available")
    values = np.asarray(
        [first[user] - second[user] for user in users],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = rng.integers(0, len(values), len(values))
        draws[index] = float(np.mean(values[sample]))
    return {
        "users": len(users),
        "mean_difference": float(np.mean(values)),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
        "positive_fraction": float(np.mean(values > 0.0)),
    }


def user_means(values: dict[str, list[float]]) -> dict[str, float]:
    return {
        user: float(np.mean(items))
        for user, items in values.items()
        if items
    }


def rank_metrics(probability: np.ndarray, observed: int) -> dict[str, float]:
    correct = float(probability[observed])
    rank = 1 + int(np.sum(probability > correct))
    return {
        "top1": float(rank == 1),
        "mrr": 1.0 / rank,
        "correct_probability": correct,
    }


def lampp_mark_probability(
    interval_index: int,
    interval: lampp.RiskInterval,
    candidate_rows: np.ndarray,
    components: Sequence[lampp.ActionComponent],
    parameters: dict[str, Any],
    *,
    learned: bool,
) -> np.ndarray:
    scores = candidate_rows @ parameters["mark_weights"]
    scores -= np.max(scores)
    routine_marks = np.exp(scores)
    routine_marks /= np.sum(routine_marks)
    duration = interval.duration_hours
    mu = float(parameters["routine_mu"][interval_index])
    sigma = float(parameters["routine_sigma"])
    z = (math.log(duration) - mu) / sigma
    routine_hazard = math.exp(
        -math.log(duration)
        - math.log(sigma)
        - 0.5 * math.log(2.0 * math.pi)
        - 0.5 * z * z
        - norm.logsf(z)
    )
    intensities = routine_hazard * routine_marks
    if learned and interval.active_action_ids:
        action_ids = np.asarray(
            interval.active_action_ids, dtype=np.int64
        )
        delays = np.asarray(
            interval.action_upper_hours, dtype=np.float64
        )
        densities = parameters["action_alpha"][action_ids] * (
            diagnostics.lognormal_pdf(
                delays,
                parameters["action_mu"][action_ids],
                parameters["action_sigma"],
            )
        )
        candidate_index = {
            candidate.poi: index
            for index, candidate in enumerate(interval.candidates)
        }
        for action_id, density in zip(
            action_ids.tolist(), densities.tolist(), strict=True
        ):
            intensities[
                candidate_index[components[action_id].target]
            ] += density
    return intensities / np.sum(intensities)


def destination_group(
    interval: lampp.RiskInterval,
    components: Sequence[lampp.ActionComponent],
) -> str | None:
    observed = next(
        candidate
        for candidate in interval.candidates
        if candidate.observed
    )
    if observed.kind == "unvisited_exact":
        return "action_introduced_target"
    if observed.kind != "visited":
        return None
    if any(
        components[action_id].target == interval.outcome_poi
        for action_id in interval.active_action_ids
    ):
        return "familiar_action_target"
    return None


def accumulate_event_evidence(
    selected_intervals: Sequence[lampp.RiskInterval],
    components: Sequence[lampp.ActionComponent],
    routine_batch: lampp.Batch,
    flat_batch: FeatureBatch,
    routine_model: lampp.LamppModel,
    learned_model: lampp.LamppModel,
    flat_model: FeatureAugmentedMTPP,
    mark_values: dict[str, dict[str, dict[str, list[float]]]],
    group_values: dict[str, dict[str, dict[str, list[float]]]],
    group_counts: Counter[str],
    group_user_sets: dict[str, set[str]],
) -> None:
    routine_parameters = diagnostics.parameter_arrays(
        routine_model, routine_batch
    )
    learned_parameters = diagnostics.parameter_arrays(
        learned_model, routine_batch
    )
    flat_mark_weights = flat_model.mark_weights.detach().cpu().numpy()
    with torch.no_grad():
        routine_nll = (
            routine_model.interval_nll(routine_batch)[0].cpu().numpy()
        )
        learned_nll = (
            learned_model.interval_nll(routine_batch)[0].cpu().numpy()
        )
    routine_candidates = routine_batch.candidate_features.cpu().numpy()
    flat_candidates = flat_batch.candidate_features.cpu().numpy()
    routine_cursor = 0
    flat_cursor = 0
    for interval_index, interval in enumerate(selected_intervals):
        if not interval.has_event:
            continue
        count = len(interval.candidates)
        routine_rows = routine_candidates[
            routine_cursor : routine_cursor + count
        ]
        flat_rows = flat_candidates[flat_cursor : flat_cursor + count]
        routine_cursor += count
        flat_cursor += count
        observed = next(
            index
            for index, candidate in enumerate(interval.candidates)
            if candidate.observed
        )
        probabilities = {
            "routine": lampp_mark_probability(
                interval_index,
                interval,
                routine_rows,
                components,
                routine_parameters,
                learned=False,
            ),
            "learned": lampp_mark_probability(
                interval_index,
                interval,
                routine_rows,
                components,
                learned_parameters,
                learned=True,
            ),
        }
        flat_scores = flat_rows @ flat_mark_weights
        flat_scores -= np.max(flat_scores)
        flat_probability = np.exp(flat_scores)
        probabilities["feature_augmented"] = (
            flat_probability / np.sum(flat_probability)
        )
        metrics = {
            mode: rank_metrics(probability, observed)
            for mode, probability in probabilities.items()
        }
        for mode, mode_metrics in metrics.items():
            for metric, value in mode_metrics.items():
                mark_values[mode][metric][interval.user_id].append(value)

        group = destination_group(interval, components)
        if group is None:
            continue
        group_counts[group] += 1
        group_user_sets[group].add(interval.user_id)
        group_values[group]["routine_nll"][interval.user_id].append(
            float(routine_nll[interval_index])
        )
        group_values[group]["learned_nll"][interval.user_id].append(
            float(learned_nll[interval_index])
        )
        for mode in ("routine", "learned"):
            for metric in ("top1", "mrr"):
                group_values[group][f"{mode}_{metric}"][
                    interval.user_id
                ].append(metrics[mode][metric])
    if routine_cursor != len(routine_candidates):
        raise AssertionError("Routine candidate rows were not fully consumed")
    if flat_cursor != len(flat_candidates):
        raise AssertionError("Feature candidate rows were not fully consumed")


def feature_parameters(
    model: FeatureAugmentedMTPP,
    batch: FeatureBatch,
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        return {
            "routine_mu": (
                model.routine_mu_bias
                + batch.time_features @ model.routine_mu_weights
            )
            .cpu()
            .numpy(),
            "routine_sigma": float(
                (
                    torch.nn.functional.softplus(
                        model.routine_sigma_raw
                    )
                    + 0.05
                )
                .cpu()
                .item()
            ),
            "time_action_weights": (
                model.time_action_weights.detach().cpu().numpy()
            ),
        }


def feature_hazard_increment(
    interval: lampp.RiskInterval,
    known_ids: Sequence[int],
    components: Sequence[lampp.ActionComponent],
    action_matrix: np.ndarray,
    width_hours: float,
    lower: float,
    upper: float,
    mu: float,
    sigma: float,
    weights: np.ndarray,
) -> float:
    boundaries = {float(lower), float(upper)}
    for action_id in known_ids:
        expiry = (
            components[action_id].time - interval.start
        ).total_seconds() / 3600.0 + width_hours
        if lower < expiry < upper:
            boundaries.add(float(expiry))
    ordered = sorted(boundaries)
    total = 0.0
    for start, end in zip(ordered[:-1], ordered[1:], strict=True):
        midpoint = interval.start + timedelta(
            hours=0.5 * (start + end)
        )
        recent = recent_action_ids(
            known_ids, components, midpoint, width_hours
        )
        features = pooled_action_vector(recent, action_matrix)
        score = float(np.clip(features @ weights, -12.0, 12.0))
        baseline = diagnostics.cumulative_hazard(
            end, mu, sigma
        ) - diagnostics.cumulative_hazard(start, mu, sigma)
        total += math.exp(score) * baseline
    return total


def feature_brier_values(
    selected_intervals: Sequence[lampp.RiskInterval],
    components: Sequence[lampp.ActionComponent],
    action_matrix: np.ndarray,
    width_hours: float,
    batch: FeatureBatch,
    model: FeatureAugmentedMTPP,
    horizon_hours: float,
) -> dict[str, list[float]]:
    parameters = feature_parameters(model, batch)
    output: dict[str, list[float]] = defaultdict(list)
    for interval_index, interval in enumerate(selected_intervals):
        landmarks = [interval.start]
        landmarks.extend(
            sorted(
                {
                    components[action_id].time
                    for action_id in interval.active_action_ids
                    if interval.start
                    < components[action_id].time
                    < interval.end
                }
            )
        )
        for landmark in landmarks:
            elapsed = (
                landmark - interval.start
            ).total_seconds() / 3600.0
            remaining = (
                interval.end - landmark
            ).total_seconds() / 3600.0
            if interval.has_event:
                outcome = float(remaining <= horizon_hours)
                known = True
            else:
                outcome = 0.0
                known = remaining >= horizon_hours
            if not known:
                continue
            known_ids = [
                action_id
                for action_id in interval.active_action_ids
                if components[action_id].time <= landmark
            ]
            increment = feature_hazard_increment(
                interval,
                known_ids,
                components,
                action_matrix,
                width_hours,
                elapsed,
                elapsed + horizon_hours,
                float(parameters["routine_mu"][interval_index]),
                float(parameters["routine_sigma"]),
                parameters["time_action_weights"],
            )
            probability = 1.0 - math.exp(-increment)
            output[interval.user_id].append(
                (probability - outcome) ** 2
            )
    return output


def summarise_mark_metrics(
    values: dict[str, dict[str, dict[str, list[float]]]],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for metric in ("top1", "mrr", "correct_probability"):
        means = {
            mode: user_means(mode_values[metric])
            for mode, mode_values in values.items()
        }
        output[metric] = {
            "mean_user": {
                mode: float(np.mean(list(user_values.values())))
                for mode, user_values in means.items()
            },
            "feature_augmented_minus_routine": bootstrap_user_difference(
                means["feature_augmented"],
                means["routine"],
                replicates,
                seed + len(metric),
            ),
            "learned_minus_feature_augmented": bootstrap_user_difference(
                means["learned"],
                means["feature_augmented"],
                replicates,
                seed + 100 + len(metric),
            ),
        }
    return output


def summarise_groups(
    values: dict[str, dict[str, dict[str, list[float]]]],
    counts: Counter[str],
    user_sets: dict[str, set[str]],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for index, group in enumerate(DESTINATION_GROUPS):
        group_values = values[group]
        routine_nll = user_means(group_values["routine_nll"])
        learned_nll = user_means(group_values["learned_nll"])
        routine_top1 = user_means(group_values["routine_top1"])
        learned_top1 = user_means(group_values["learned_top1"])
        routine_mrr = user_means(group_values["routine_mrr"])
        learned_mrr = user_means(group_values["learned_mrr"])
        output[group] = {
            "events": int(counts[group]),
            "users": len(user_sets[group]),
            "mean_user": {
                "routine_nll": float(np.mean(list(routine_nll.values()))),
                "learned_nll": float(np.mean(list(learned_nll.values()))),
                "routine_top1": float(
                    np.mean(list(routine_top1.values()))
                ),
                "learned_top1": float(
                    np.mean(list(learned_top1.values()))
                ),
                "routine_mrr": float(np.mean(list(routine_mrr.values()))),
                "learned_mrr": float(np.mean(list(learned_mrr.values()))),
            },
            "routine_minus_learned_nll_gain": (
                bootstrap_user_difference(
                    routine_nll,
                    learned_nll,
                    replicates,
                    seed + 1000 + index,
                )
            ),
            "learned_minus_routine_top1_gain": (
                bootstrap_user_difference(
                    learned_top1,
                    routine_top1,
                    replicates,
                    seed + 2000 + index,
                )
            ),
            "learned_minus_routine_mrr_gain": (
                bootstrap_user_difference(
                    learned_mrr,
                    routine_mrr,
                    replicates,
                    seed + 3000 + index,
                )
            ),
        }
    return output


def self_check() -> None:
    matrix = np.asarray(
        [[1.0, 3.0], [3.0, 5.0]], dtype=np.float32
    )
    pooled = pooled_action_vector([0, 1], matrix)
    assert np.allclose(
        pooled,
        np.asarray(
            [1.0, math.log(3.0), 2.0, 4.0], dtype=np.float32
        ),
    )
    device = torch.device("cpu")
    batch = FeatureBatch(
        user_ids=np.asarray(["u", "u"], dtype=object),
        event_mask=torch.as_tensor([True, False]),
        time_features=torch.zeros((2, 2)),
        durations=torch.as_tensor([2.0, 3.0]),
        candidate_features=torch.as_tensor(
            [
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
                [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, -2.0],
            ]
        ),
        candidate_interval=torch.as_tensor([0, 0]),
        observed_candidate_rows=torch.as_tensor([0]),
        segment_interval=torch.as_tensor([0, 1]),
        segment_lower=torch.as_tensor([0.0, 0.0]),
        segment_upper=torch.as_tensor([2.0, 3.0]),
        segment_action_features=torch.zeros((2, 4)),
        event_action_features=torch.zeros((2, 4)),
        user_weights=torch.as_tensor([0.5, 0.5]),
    )
    model = FeatureAugmentedMTPP(
        2,
        7,
        4,
        routine_median=2.0,
        routine_log_sd=0.8,
    )
    nll = model.interval_nll(batch)
    assert nll.shape == (2,)
    assert torch.isfinite(nll).all()
    nll.sum().backward()
    assert model.mark_weights.grad is not None
    print(json.dumps({"status": "passed"}))


def run(args: argparse.Namespace) -> dict[str, Any]:
    primary_config = json.loads(
        args.primary_config.read_text(encoding="utf-8")
    )
    analysis_config = json.loads(
        args.analysis_config.read_text(encoding="utf-8")
    )
    primary = json.loads(args.primary_results.read_text(encoding="utf-8"))
    secondary = json.loads(
        args.secondary_results.read_text(encoding="utf-8")
    )
    if secondary.get("confirmatory_payloads_parsed") != 0:
        raise ValueError("Secondary artifact touched confirmatory payloads")
    if analysis_config["confirmatory_payloads_allowed"]:
        raise ValueError("Analysis protocol must forbid confirmatory payloads")
    seed = int(primary_config["seed"])
    analysis_seed = int(analysis_config["analysis_seed"])
    seed_offset = int(analysis_config["baseline_seed_offset"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = source.read_manifest(args.manifest)
    timelines = source.read_timelines(
        args.input,
        manifest,
        timedelta(
            minutes=int(primary_config["merge_same_poi_gap_minutes"])
        ),
        include_confirmatory=False,
    )
    intervals, components, place_counts = lampp.build_sequences(
        timelines, int(primary_config["warmup_completed_stays"])
    )
    action_matrix = lampp.hashed_action_matrix(
        components, int(primary_config["action_hash_features"])
    )
    users = np.asarray(sorted({item.user_id for item in intervals}))
    if (
        len(users) != 781
        or len(components) != 43_569
        or sum(item.has_event for item in intervals) != 23_489
    ):
        raise ValueError("Frozen open Task 3 support changed")

    splitter = GroupKFold(
        n_splits=int(primary_config["outer_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    splits = list(
        splitter.split(np.zeros((len(users), 1)), groups=users)
    )
    fold_ids = (
        [args.smoke_fold]
        if args.smoke_fold is not None
        else list(range(len(splits)))
    )
    if any(
        fold is None or fold < 0 or fold >= len(splits)
        for fold in fold_ids
    ):
        raise ValueError("--smoke-fold is out of range")

    predictions: dict[str, dict[str, float]] = {
        mode: {}
        for mode in ("routine", "feature_augmented", "learned")
    }
    mark_values = {
        mode: {
            metric: defaultdict(list)
            for metric in ("top1", "mrr", "correct_probability")
        }
        for mode in ("routine", "feature_augmented", "learned")
    }
    brier_values = {
        mode: defaultdict(list)
        for mode in ("routine", "feature_augmented", "learned")
    }
    group_values = {
        group: {
            metric: defaultdict(list)
            for metric in (
                "routine_nll",
                "learned_nll",
                "routine_top1",
                "learned_top1",
                "routine_mrr",
                "learned_mrr",
            )
        }
        for group in DESTINATION_GROUPS
    }
    group_counts: Counter[str] = Counter()
    group_user_sets = {
        group: set() for group in DESTINATION_GROUPS
    }
    fold_records: list[dict[str, Any]] = []
    reproduction_errors: list[float] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for fold in fold_ids:
        train_index, test_index = splits[int(fold)]
        train_users_array = users[train_index]
        train_users = set(train_users_array.tolist())
        test_users = set(users[test_index].tolist())
        window_record = secondary["folds"][int(fold)][
            "window_selection"
        ]
        width_hours = float(window_record["selected_width_hours"])
        baseline_l2, baseline_epochs, baseline_inner = select_l2(
            intervals,
            components,
            place_counts,
            action_matrix,
            train_users_array,
            width_hours,
            primary_config,
            device,
            seed + seed_offset + 1000 * int(fold),
            smoke=args.smoke_fold is not None,
        )
        flat_train, _ = build_feature_batch(
            intervals,
            train_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            width_hours,
            device,
        )
        flat_test, selected_intervals = build_feature_batch(
            intervals,
            test_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            width_hours,
            device,
        )
        flat_model = fit_for_epochs(
            flat_train,
            baseline_l2,
            baseline_epochs,
            primary_config,
            seed + seed_offset + int(fold),
        )
        flat_mean, flat_user, _ = user_mean_nll(flat_model, flat_test)
        predictions["feature_augmented"].update(flat_user)

        routine_train = lampp.build_batch(
            intervals,
            train_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            device,
        )
        routine_test = lampp.build_batch(
            intervals,
            test_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            device,
        )
        models: dict[str, lampp.LamppModel] = {}
        fold_record: dict[str, Any] = {
            "fold": int(fold),
            "train_users": len(train_users),
            "test_users": len(test_users),
            "window_hours": width_hours,
            "feature_augmented": {
                "selected_l2": baseline_l2,
                "selected_epochs": baseline_epochs,
                "inner": baseline_inner,
                "mean_user_interval_nll": flat_mean,
            },
        }
        for mode in ("routine", "learned"):
            settings = primary["folds"][int(fold)][mode]
            model = lampp.fit_for_epochs(
                routine_train,
                mode,
                float(settings["selected_l2"]),
                int(settings["selected_epochs"]),
                primary_config,
                seed + int(fold),
            )
            mean_nll, per_user, _ = lampp.user_mean_nll(
                model, routine_test
            )
            expected = float(settings["test_mean_user_interval_nll"])
            error = abs(mean_nll - expected)
            reproduction_errors.append(error)
            if error > 2e-5:
                raise ValueError(
                    f"Frozen {mode} fold {fold} failed reproduction: {error}"
                )
            predictions[mode].update(per_user)
            models[mode] = model
            fold_record[mode] = {
                "mean_user_interval_nll": mean_nll,
                "primary_reproduction_abs_error": error,
            }

        accumulate_event_evidence(
            selected_intervals,
            components,
            routine_test,
            flat_test,
            models["routine"],
            models["learned"],
            flat_model,
            mark_values,
            group_values,
            group_counts,
            group_user_sets,
        )
        lampp_diagnostic = diagnostics.fold_diagnostics(
            selected_intervals,
            components,
            routine_test,
            models["routine"],
            models["learned"],
            [6.0],
        )
        for mode in ("routine", "learned"):
            for user, values in lampp_diagnostic["brier_values"][
                mode
            ][6.0].items():
                brier_values[mode][user].extend(values)
        flat_brier = feature_brier_values(
            selected_intervals,
            components,
            action_matrix,
            width_hours,
            flat_test,
            flat_model,
            6.0,
        )
        for user, values in flat_brier.items():
            brier_values["feature_augmented"][user].extend(values)

        fold_records.append(fold_record)
        checkpoint = {
            "status": "running",
            "protocol_version": analysis_config["protocol_version"],
            "engineering_smoke": args.smoke_fold is not None,
            "confirmatory_payloads_parsed": 0,
            "folds": fold_records,
        }
        (args.output_dir / "checkpoint.json").write_text(
            json.dumps(checkpoint, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"fold={fold} feature_nll={flat_mean:.6f} "
            f"routine={fold_record['routine']['mean_user_interval_nll']:.6f} "
            f"learned={fold_record['learned']['mean_user_interval_nll']:.6f}",
            flush=True,
        )

    if args.smoke_fold is None:
        if (
            group_counts["action_introduced_target"]
            != EXPECTED_ACTION_INTRODUCED_EVENTS
        ):
            raise ValueError(
                "Action-introduced event support changed: "
                f"{group_counts['action_introduced_target']} != "
                f"{EXPECTED_ACTION_INTRODUCED_EVENTS}"
            )
        if group_counts["familiar_action_target"] <= 0:
            raise ValueError("No unresolved familiar-action events were found")

    replicates = int(analysis_config["bootstrap_replicates"])
    brier_user = {
        mode: user_means(values)
        for mode, values in brier_values.items()
    }
    output = {
        "status": "complete",
        "protocol_version": analysis_config["protocol_version"],
        "engineering_smoke": args.smoke_fold is not None,
        "confirmatory_payloads_parsed": 0,
        "device": str(device),
        "users": len(users),
        "intervals": len(intervals),
        "events": sum(item.has_event for item in intervals),
        "action_components": len(components),
        "comparator_definition": {
            "label": "Feature-augmented MTPP",
            "window_source": analysis_config["window_source"],
            "pooled_action_features": analysis_config[
                "pooled_action_features"
            ],
            "time_head": analysis_config["time_head"],
            "place_head": analysis_config["place_head"],
            "action_representation": analysis_config[
                "action_representation"
            ],
        },
        "folds": fold_records,
        "joint_nll": {
            "mean_user": {
                mode: float(np.mean(list(values.values())))
                for mode, values in predictions.items()
            },
            "feature_augmented_minus_routine": (
                bootstrap_user_difference(
                    predictions["feature_augmented"],
                    predictions["routine"],
                    replicates,
                    analysis_seed,
                )
            ),
            "learned_minus_feature_augmented": (
                bootstrap_user_difference(
                    predictions["learned"],
                    predictions["feature_augmented"],
                    replicates,
                    analysis_seed + 1,
                )
            ),
        },
        "mark_metrics": summarise_mark_metrics(
            mark_values, replicates, analysis_seed + 100
        ),
        "brier_6h": {
            "mean_user": {
                mode: float(np.mean(list(values.values())))
                for mode, values in brier_user.items()
            },
            "feature_augmented_minus_routine": (
                bootstrap_user_difference(
                    brier_user["feature_augmented"],
                    brier_user["routine"],
                    replicates,
                    analysis_seed + 200,
                )
            ),
            "learned_minus_feature_augmented": (
                bootstrap_user_difference(
                    brier_user["learned"],
                    brier_user["feature_augmented"],
                    replicates,
                    analysis_seed + 201,
                )
            ),
        },
        "destination_support_groups": summarise_groups(
            group_values,
            group_counts,
            group_user_sets,
            replicates,
            analysis_seed + 300,
        ),
        "primary_reproduction_max_abs_error": float(
            max(reproduction_errors)
        ),
        "input_sha256": source.sha256_path(args.input),
        "manifest_sha256": source.sha256_path(args.manifest),
        "primary_config_sha256": source.sha256_path(args.primary_config),
        "analysis_config_sha256": source.sha256_path(args.analysis_config),
        "primary_results_sha256": source.sha256_path(args.primary_results),
        "secondary_results_sha256": source.sha256_path(
            args.secondary_results
        ),
    }
    filename = (
        f"smoke_fold_{args.smoke_fold}.json"
        if args.smoke_fold is not None
        else "formal_results.json"
    )
    (args.output_dir / filename).write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    args = parse_args()
    if args.self_check:
        self_check()
        return
    output = run(args)
    print(
        json.dumps(
            {
                "joint_nll": output["joint_nll"],
                "destination_support_groups": output[
                    "destination_support_groups"
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
