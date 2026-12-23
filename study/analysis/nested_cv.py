"""Fit and evaluate the frozen user-level LAMPP V1 model.

This implementation uses one likelihood per user sequence, exact dynamic mark
partitions, analytically integrable lognormal action kernels, and right-censored
terminal exposure. It never parses confirmatory payloads.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from sklearn.feature_extraction import FeatureHasher
from sklearn.model_selection import GroupKFold
from torch import nn

import mobility_data as source


@dataclass(frozen=True)
class ActionComponent:
    user_id: str
    time: datetime
    target: str
    features: dict[str, float]
    semantic_text: str
    origin: str = ""


@dataclass(frozen=True)
class CandidateState:
    poi: str
    kind: str
    visit_count: int
    age_hours: float
    hour_affinity: float
    observed: bool


@dataclass(frozen=True)
class RiskInterval:
    user_id: str
    split: str
    start: datetime
    end: datetime
    duration_hours: float
    time_features: tuple[float, ...]
    candidates: tuple[CandidateState, ...]
    outcome_poi: str
    active_action_ids: tuple[int, ...]
    action_lower_hours: tuple[float, ...]
    action_upper_hours: tuple[float, ...]

    @property
    def has_event(self) -> bool:
        return bool(self.candidates)


@dataclass
class Batch:
    user_ids: np.ndarray
    event_mask: torch.Tensor
    time_features: torch.Tensor
    durations: torch.Tensor
    candidate_features: torch.Tensor
    candidate_interval: torch.Tensor
    observed_candidate_rows: torch.Tensor
    action_features: torch.Tensor
    integral_interval: torch.Tensor
    integral_action: torch.Tensor
    integral_lower: torch.Tensor
    integral_upper: torch.Tensor
    marked_interval: torch.Tensor
    marked_action: torch.Tensor
    marked_delay: torch.Tensor
    user_weights: torch.Tensor


def parse_args() -> argparse.Namespace:
    study_root = Path(__file__).resolve().parents[1]
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=project_root
        / "LBS-IntentBench"
        / "data"
        / "task3_gmt"
        / "next_step_mobility_prediction.csv",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=study_root
        / "experiments"
        / "results"
        / "v4_p0"
        / "user_split_manifest.csv",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=study_root / "experiments" / "configs" / "lampp_v1_primary_frozen.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study_root / "experiments" / "results" / "lampp_v1_nested_converged",
    )
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument(
        "--smoke-fold",
        type=int,
        default=None,
        help="Engineering-only outer fold with reduced epochs; not inferential.",
    )
    return parser.parse_args()


def normalize_poi(value: str) -> str:
    return source.normalize_name(value)


def action_target(action: source.ActionEvent) -> str:
    return normalize_poi(action.end_poi)


def cyclic_hour_affinity(times: Sequence[datetime], target: datetime) -> float:
    if not times:
        return 0.0
    angles = np.asarray(
        [2.0 * math.pi * value.hour / 24.0 for value in times],
        dtype=np.float64,
    )
    target_angle = 2.0 * math.pi * target.hour / 24.0
    return float(
        np.mean(np.cos(angles)) * math.cos(target_angle)
        + np.mean(np.sin(angles)) * math.sin(target_angle)
    )


def action_features(action: source.ActionEvent) -> dict[str, float]:
    def categorical(prefix: str, value: str) -> tuple[str, float]:
        normalized = source.normalize_name(value) or "missing"
        return f"{prefix}={normalized}", 1.0

    hour_angle = 2.0 * math.pi * action.time.hour / 24.0
    weekday_angle = 2.0 * math.pi * action.time.weekday() / 7.0
    features = dict(
        [
            categorical("action_type", action.action_type),
            categorical("start_category", action.start_category),
            categorical("target_category", action.end_category),
            categorical("travel_mode", action.travel_mode),
            categorical("location_type", action.location_type),
            categorical("weather", action.weather),
        ]
    )
    features.update(
        {
            "hour_sin": math.sin(hour_angle),
            "hour_cos": math.cos(hour_angle),
            "weekday_sin": math.sin(weekday_angle),
            "weekday_cos": math.cos(weekday_angle),
            "log_distance": math.log1p(max(0.0, action.distance or 0.0)),
            "log_duration": math.log1p(max(0.0, action.duration or 0.0)),
            "distance_missing": float(action.distance is None),
            "duration_missing": float(action.duration is None),
        }
    )
    return features


def semantic_action_text(
    actions: Sequence[source.ActionEvent],
    current_index: int,
    action_limit: int = 16,
) -> str:
    selected = actions[max(0, current_index - action_limit + 1) : current_index + 1]
    aliases: dict[str, str] = {}

    def alias(value: str) -> str:
        normalized = normalize_poi(value)
        if not normalized:
            return "P0"
        if normalized not in aliases:
            aliases[normalized] = f"P{len(aliases) + 1}"
        return aliases[normalized]

    parts: list[str] = []
    for offset, action in enumerate(selected):
        marker = "CURRENT" if offset == len(selected) - 1 else "PRIOR"
        parts.append(
            f"{marker};type={action.action_type or 'unknown'};"
            f"origin={alias(action.start_poi)}[{action.start_category or 'unknown'}];"
            f"target={alias(action.end_poi)}[{action.end_category or 'unknown'}];"
            f"mode={action.travel_mode or 'unknown'}"
        )
    return (
        "Represent the digital action sequence for joint prediction of the "
        "next physical stay time and place. Treat actions as predictive "
        "evidence, not guaranteed intent. Sequence: "
        + " | ".join(parts)
    )


def interval_time_features(
    start: datetime,
    previous_gaps: Sequence[float],
    history_length: int,
) -> tuple[float, ...]:
    last_gap = previous_gaps[-1] if previous_gaps else 0.0
    median_gap = median(previous_gaps) if previous_gaps else 0.0
    hour_angle = 2.0 * math.pi * start.hour / 24.0
    weekday_angle = 2.0 * math.pi * start.weekday() / 7.0
    return (
        math.log1p(max(0.0, last_gap)),
        math.log1p(max(0.0, median_gap)),
        math.sin(hour_angle),
        math.cos(hour_angle),
        math.sin(weekday_angle),
        math.cos(weekday_angle),
        math.log1p(history_length),
    )


def build_sequences(
    timelines: Sequence[source.UserTimeline],
    warmup: int,
) -> tuple[list[RiskInterval], list[ActionComponent], dict[str, Counter[str]]]:
    intervals: list[RiskInterval] = []
    components: list[ActionComponent] = []
    place_counts: dict[str, Counter[str]] = {}

    for timeline in timelines:
        if len(timeline.stays) < warmup:
            continue
        all_place_counts = Counter(normalize_poi(stay.poi) for stay in timeline.stays)
        place_counts[timeline.user_id] = all_place_counts
        warmup_start = timeline.stays[warmup - 1].start
        observed_actions = [
            action
            for action in timeline.actions
            if action.time >= warmup_start and action_target(action)
        ]
        action_cursor = 0
        active_ids: list[int] = []
        prior_named_targets: set[str] = set()
        visit_times: dict[str, list[datetime]] = defaultdict(list)
        for stay in timeline.stays[:warmup]:
            visit_times[normalize_poi(stay.poi)].append(stay.start)
        previous_gaps = [
            max(
                0.0,
                (
                    timeline.stays[index].start
                    - timeline.stays[index - 1].end
                ).total_seconds()
                / 3600.0,
            )
            for index in range(1, warmup)
        ]

        def introduce_actions(before: datetime) -> None:
            nonlocal action_cursor
            while (
                action_cursor < len(observed_actions)
                and observed_actions[action_cursor].time < before
            ):
                action = observed_actions[action_cursor]
                component_id = len(components)
                components.append(
                    ActionComponent(
                        user_id=timeline.user_id,
                        time=action.time,
                        target=action_target(action),
                        features=action_features(action),
                        semantic_text=semantic_action_text(
                            observed_actions, action_cursor
                        ),
                        origin=normalize_poi(action.start_poi),
                    )
                )
                active_ids.append(component_id)
                prior_named_targets.add(action_target(action))
                action_cursor += 1

        for stay_index in range(warmup, len(timeline.stays)):
            previous = timeline.stays[stay_index - 1]
            outcome = timeline.stays[stay_index]
            introduce_actions(outcome.start)
            duration = (outcome.start - previous.end).total_seconds() / 3600.0
            if duration <= 0.0:
                raise AssertionError("Positive post-stay risk duration is required")

            candidate_names = sorted(set(visit_times) | prior_named_targets)
            outcome_poi = normalize_poi(outcome.poi)
            candidates: list[CandidateState] = []
            for poi in candidate_names:
                prior_visits = visit_times.get(poi, [])
                candidates.append(
                    CandidateState(
                        poi=poi,
                        kind="visited" if prior_visits else "unvisited_exact",
                        visit_count=len(prior_visits),
                        age_hours=(
                            (outcome.start - prior_visits[-1]).total_seconds()
                            / 3600.0
                            if prior_visits
                            else 0.0
                        ),
                        hour_affinity=cyclic_hour_affinity(
                            prior_visits, outcome.start
                        ),
                        observed=poi == outcome_poi,
                    )
                )
            candidates.append(
                CandidateState(
                    poi="__NEW__",
                    kind="new",
                    visit_count=0,
                    age_hours=0.0,
                    hour_affinity=0.0,
                    observed=outcome_poi not in candidate_names,
                )
            )
            if sum(candidate.observed for candidate in candidates) != 1:
                raise AssertionError("Every event must have exactly one mark")

            lower = [
                max(0.0, (max(previous.end, components[i].time) - components[i].time).total_seconds() / 3600.0)
                for i in active_ids
            ]
            upper = [
                (outcome.start - components[i].time).total_seconds() / 3600.0
                for i in active_ids
            ]
            intervals.append(
                RiskInterval(
                    user_id=timeline.user_id,
                    split=timeline.split,
                    start=previous.end,
                    end=outcome.start,
                    duration_hours=duration,
                    time_features=interval_time_features(
                        previous.end, previous_gaps, stay_index
                    ),
                    candidates=tuple(candidates),
                    outcome_poi=outcome_poi,
                    active_action_ids=tuple(active_ids),
                    action_lower_hours=tuple(lower),
                    action_upper_hours=tuple(upper),
                )
            )
            active_ids = [
                component_id
                for component_id in active_ids
                if components[component_id].target != outcome_poi
            ]
            visit_times[outcome_poi].append(outcome.start)
            previous_gaps.append(duration)

        last_stay = timeline.stays[-1]
        introduce_actions(timeline.current_time)
        terminal_duration = (
            timeline.current_time - last_stay.end
        ).total_seconds() / 3600.0
        if terminal_duration > 0.0:
            lower = [
                max(
                    0.0,
                    (
                        max(last_stay.end, components[i].time)
                        - components[i].time
                    ).total_seconds()
                    / 3600.0,
                )
                for i in active_ids
            ]
            upper = [
                (
                    timeline.current_time - components[i].time
                ).total_seconds()
                / 3600.0
                for i in active_ids
            ]
            intervals.append(
                RiskInterval(
                    user_id=timeline.user_id,
                    split=timeline.split,
                    start=last_stay.end,
                    end=timeline.current_time,
                    duration_hours=terminal_duration,
                    time_features=interval_time_features(
                        last_stay.end, previous_gaps, len(timeline.stays)
                    ),
                    candidates=(),
                    outcome_poi="",
                    active_action_ids=tuple(active_ids),
                    action_lower_hours=tuple(lower),
                    action_upper_hours=tuple(upper),
                )
            )

    if not intervals:
        raise RuntimeError("No LAMPP risk intervals were constructed")
    event_keys = {
        (interval.user_id, interval.end, interval.outcome_poi)
        for interval in intervals
        if interval.has_event
    }
    event_count = sum(interval.has_event for interval in intervals)
    if len(event_keys) != event_count:
        raise AssertionError("An observed stay was duplicated in the sequence")
    return intervals, components, place_counts


def hashed_action_matrix(
    components: Sequence[ActionComponent], dimensions: int
) -> np.ndarray:
    hasher = FeatureHasher(
        n_features=dimensions,
        input_type="dict",
        alternate_sign=True,
    )
    if not components:
        return np.empty((0, dimensions), dtype=np.float32)
    return hasher.transform([component.features for component in components]).toarray().astype(
        np.float32
    )


def training_place_prior(
    user_ids: set[str],
    place_counts: dict[str, Counter[str]],
    smoothing: float = 0.5,
) -> tuple[dict[str, float], float]:
    counts: Counter[str] = Counter()
    for user_id in user_ids:
        counts.update(place_counts[user_id])
    total = sum(counts.values())
    denominator = total + smoothing * (len(counts) + 1)
    probabilities = {
        poi: (count + smoothing) / denominator for poi, count in counts.items()
    }
    return probabilities, smoothing / denominator


def prepare_batch(
    intervals: Sequence[RiskInterval],
    selected_users: set[str],
    prior_training_users: set[str],
    place_counts: dict[str, Counter[str]],
    action_matrix: np.ndarray,
    device: torch.device,
) -> Batch:
    selected = [
        interval for interval in intervals if interval.user_id in selected_users
    ]
    if not selected:
        raise ValueError("A batch cannot be empty")
    prior, unknown_prior = training_place_prior(
        prior_training_users, place_counts
    )
    candidate_features: list[list[float]] = []
    candidate_interval: list[int] = []
    observed_rows: list[int] = []
    event_mask: list[bool] = []
    integral_interval: list[int] = []
    integral_action: list[int] = []
    integral_lower: list[float] = []
    integral_upper: list[float] = []
    marked_interval: list[int] = []
    marked_action: list[int] = []
    marked_delay: list[float] = []

    for interval_index, interval in enumerate(selected):
        event_mask.append(interval.has_event)
        if interval.has_event:
            exact_mass = sum(
                prior.get(candidate.poi, unknown_prior)
                for candidate in interval.candidates
                if candidate.kind != "new"
            )
            residual_mass = max(unknown_prior, 1.0 - exact_mass)
            for candidate in interval.candidates:
                row_index = len(candidate_features)
                if candidate.observed:
                    observed_rows.append(row_index)
                if candidate.kind == "visited":
                    row = [
                        1.0,
                        0.0,
                        0.0,
                        math.log1p(candidate.visit_count),
                        -math.log1p(max(0.0, candidate.age_hours)),
                        candidate.hour_affinity,
                        0.0,
                    ]
                elif candidate.kind == "unvisited_exact":
                    row = [
                        0.0,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        0.0,
                        math.log(
                            max(
                                unknown_prior,
                                prior.get(candidate.poi, unknown_prior),
                            )
                        ),
                    ]
                else:
                    row = [
                        0.0,
                        0.0,
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                        math.log(residual_mass),
                    ]
                candidate_features.append(row)
                candidate_interval.append(interval_index)

        for component_id, lower, upper in zip(
            interval.active_action_ids,
            interval.action_lower_hours,
            interval.action_upper_hours,
        ):
            if upper <= lower:
                continue
            integral_interval.append(interval_index)
            integral_action.append(component_id)
            integral_lower.append(lower)
            integral_upper.append(upper)
    # Marked action pairs are attached separately because their target identity
    # lives in the global immutable component table.
    users = np.asarray([interval.user_id for interval in selected], dtype=object)
    per_user = Counter(users.tolist())
    weights = np.asarray([1.0 / per_user[user] for user in users], dtype=np.float32)

    return Batch(
        user_ids=users,
        event_mask=torch.as_tensor(event_mask, dtype=torch.bool, device=device),
        time_features=torch.as_tensor(
            np.asarray([i.time_features for i in selected], dtype=np.float32),
            device=device,
        ),
        durations=torch.as_tensor(
            np.asarray([i.duration_hours for i in selected], dtype=np.float32),
            device=device,
        ),
        candidate_features=torch.as_tensor(
            np.asarray(candidate_features, dtype=np.float32),
            device=device,
        ),
        candidate_interval=torch.as_tensor(
            candidate_interval, dtype=torch.long, device=device
        ),
        observed_candidate_rows=torch.as_tensor(
            observed_rows, dtype=torch.long, device=device
        ),
        action_features=torch.as_tensor(action_matrix, device=device),
        integral_interval=torch.as_tensor(
            integral_interval, dtype=torch.long, device=device
        ),
        integral_action=torch.as_tensor(
            integral_action, dtype=torch.long, device=device
        ),
        integral_lower=torch.as_tensor(
            integral_lower, dtype=torch.float32, device=device
        ),
        integral_upper=torch.as_tensor(
            integral_upper, dtype=torch.float32, device=device
        ),
        marked_interval=torch.as_tensor(
            marked_interval, dtype=torch.long, device=device
        ),
        marked_action=torch.as_tensor(
            marked_action, dtype=torch.long, device=device
        ),
        marked_delay=torch.as_tensor(
            marked_delay, dtype=torch.float32, device=device
        ),
        user_weights=torch.as_tensor(weights, device=device),
    )


def attach_marked_pairs(
    batch: Batch,
    intervals: Sequence[RiskInterval],
    selected_users: set[str],
    components: Sequence[ActionComponent],
    device: torch.device,
    *,
    exact_target_only: bool = True,
) -> None:
    selected = [
        interval for interval in intervals if interval.user_id in selected_users
    ]
    event_indices: list[int] = []
    action_indices: list[int] = []
    delays: list[float] = []
    for interval_index, interval in enumerate(selected):
        if not interval.has_event:
            continue
        for component_id, upper in zip(
            interval.active_action_ids, interval.action_upper_hours
        ):
            if (
                not exact_target_only
                or components[component_id].target == interval.outcome_poi
            ):
                event_indices.append(interval_index)
                action_indices.append(component_id)
                delays.append(upper)
    batch.marked_interval = torch.as_tensor(
        event_indices, dtype=torch.long, device=device
    )
    batch.marked_action = torch.as_tensor(
        action_indices, dtype=torch.long, device=device
    )
    batch.marked_delay = torch.as_tensor(
        delays, dtype=torch.float32, device=device
    )


def inverse_softplus(value: float) -> float:
    return math.log(math.expm1(max(value, 1e-5)))


class LamppModel(nn.Module):
    def __init__(
        self,
        time_dimensions: int,
        mark_dimensions: int,
        action_dimensions: int,
        routine_median: float,
        routine_log_sd: float,
        mode: str,
        fixed_half_life: float | None = None,
        fixed_window_hours: float | None = None,
    ):
        super().__init__()
        if mode not in {"routine", "learned", "fixed", "window", "type_only"}:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.fixed_half_life = fixed_half_life
        self.fixed_window_hours = fixed_window_hours
        self.routine_mu_bias = nn.Parameter(
            torch.tensor(math.log(max(routine_median, 0.1)))
        )
        self.routine_mu_weights = nn.Parameter(torch.zeros(time_dimensions))
        self.routine_sigma_raw = nn.Parameter(
            torch.tensor(inverse_softplus(max(routine_log_sd, 0.3)))
        )
        self.mark_weights = nn.Parameter(torch.zeros(mark_dimensions))
        with torch.no_grad():
            self.mark_weights[-1] = 1.0

        if mode != "routine":
            self.action_alpha_bias = nn.Parameter(torch.tensor(-2.0))
            self.action_alpha_weights = nn.Parameter(
                torch.zeros(action_dimensions)
            )
        if mode in {"learned", "type_only"}:
            self.action_mu_bias = nn.Parameter(torch.tensor(math.log(8.0)))
            self.action_mu_weights = nn.Parameter(torch.zeros(action_dimensions))
            self.action_sigma_raw = nn.Parameter(
                torch.tensor(inverse_softplus(0.8))
            )
        if mode == "fixed" and (
            fixed_half_life is None or fixed_half_life <= 0
        ):
            raise ValueError("A positive half-life is required for fixed mode")
        if mode == "window" and (
            fixed_window_hours is None or fixed_window_hours <= 0
        ):
            raise ValueError("A positive width is required for window mode")

    @staticmethod
    def lognormal_log_pdf(
        value: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor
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
    def lognormal_cdf(
        value: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        safe = torch.clamp(value, min=1e-6)
        result = torch.special.ndtr((torch.log(safe) - mu) / sigma)
        return torch.where(value <= 0.0, torch.zeros_like(result), result)

    def action_cdf(
        self, value: torch.Tensor, location: torch.Tensor, shape: torch.Tensor
    ) -> torch.Tensor:
        return self.lognormal_cdf(value, location, shape)

    def action_log_pdf(
        self, value: torch.Tensor, location: torch.Tensor, shape: torch.Tensor
    ) -> torch.Tensor:
        return self.lognormal_log_pdf(value, location, shape)

    def action_parameters(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        alpha = torch.nn.functional.softplus(
            self.action_alpha_bias + features @ self.action_alpha_weights
        ) + 1e-6
        if self.mode in {"learned", "type_only"}:
            mu = self.action_mu_bias + features @ self.action_mu_weights
            sigma = (
                torch.nn.functional.softplus(self.action_sigma_raw) + 0.05
            )
            return alpha, mu, sigma
        return alpha, None, None

    def interval_nll(
        self, batch: Batch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        sigma_r = (
            torch.nn.functional.softplus(self.routine_sigma_raw) + 0.05
        )
        mu_r = (
            self.routine_mu_bias
            + batch.time_features @ self.routine_mu_weights
        )
        z = (torch.log(batch.durations) - mu_r) / sigma_r
        log_survival = torch.special.log_ndtr(-z)
        log_pdf = self.lognormal_log_pdf(batch.durations, mu_r, sigma_r)
        log_routine_hazard = log_pdf - log_survival
        nll = -log_survival

        candidate_scores = (
            batch.candidate_features @ self.mark_weights
            if batch.candidate_features.numel()
            else torch.empty(0, device=batch.durations.device)
        )
        event_intervals = torch.nonzero(
            batch.event_mask, as_tuple=False
        ).flatten()
        if len(event_intervals):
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
            observed_scores = candidate_scores[
                batch.observed_candidate_rows
            ]
            log_mark = (
                observed_scores - log_denominator[event_intervals]
            )
            routine_marked = torch.exp(
                log_routine_hazard[event_intervals] + log_mark
            )
        else:
            routine_marked = torch.empty(
                0, device=batch.durations.device
            )

        action_marked = torch.zeros_like(batch.durations)
        action_integral = torch.zeros_like(batch.durations)
        if self.mode != "routine" and len(batch.action_features):
            alpha, action_mu, action_sigma = self.action_parameters(
                batch.action_features
            )
            if len(batch.integral_action):
                pair_alpha = alpha[batch.integral_action]
                if self.mode in {"learned", "type_only"}:
                    pair_mu = action_mu[batch.integral_action]
                    upper_cdf = self.action_cdf(
                        batch.integral_upper, pair_mu, action_sigma
                    )
                    lower_cdf = self.action_cdf(
                        batch.integral_lower, pair_mu, action_sigma
                    )
                    pair_integral = pair_alpha * torch.clamp(
                        upper_cdf - lower_cdf, min=0.0
                    )
                else:
                    if self.mode == "fixed":
                        rate = math.log(2.0) / float(self.fixed_half_life)
                        pair_integral = pair_alpha * (
                            torch.exp(-rate * batch.integral_lower)
                            - torch.exp(-rate * batch.integral_upper)
                        )
                    else:
                        width = float(self.fixed_window_hours)
                        overlap = torch.clamp(
                            torch.minimum(
                                batch.integral_upper,
                                torch.full_like(batch.integral_upper, width),
                            )
                            - batch.integral_lower,
                            min=0.0,
                        )
                        pair_integral = pair_alpha * overlap / width
                action_integral.scatter_add_(
                    0, batch.integral_interval, pair_integral
                )
            if len(batch.marked_action):
                marked_alpha = alpha[batch.marked_action]
                if self.mode in {"learned", "type_only"}:
                    marked_density = torch.exp(
                        self.action_log_pdf(
                            batch.marked_delay,
                            action_mu[batch.marked_action],
                            action_sigma,
                        )
                    )
                else:
                    if self.mode == "fixed":
                        rate = math.log(2.0) / float(self.fixed_half_life)
                        marked_density = rate * torch.exp(
                            -rate * batch.marked_delay
                        )
                    else:
                        width = float(self.fixed_window_hours)
                        marked_density = torch.where(
                            batch.marked_delay <= width,
                            torch.full_like(batch.marked_delay, 1.0 / width),
                            torch.zeros_like(batch.marked_delay),
                        )
                action_marked.scatter_add_(
                    0,
                    batch.marked_interval,
                    marked_alpha * marked_density,
                )

        nll = nll + action_integral
        if len(event_intervals):
            event_action_marked = action_marked[event_intervals]
            if self.mode == "type_only":
                # ponytail: this protocol ablation removes exact action-target
                # identity by assigning action timing mass through the routine
                # mark distribution; a richer free mark head would answer a
                # different question and duplicate the learned target model.
                event_action_marked = event_action_marked * torch.exp(log_mark)
            total_marked = routine_marked + event_action_marked
            nll[event_intervals] = nll[event_intervals] - torch.log(
                torch.clamp(total_marked, min=1e-30)
            )
        attribution = torch.zeros_like(batch.durations)
        if len(event_intervals):
            event_action_marked = action_marked[event_intervals]
            if self.mode == "type_only":
                event_action_marked = event_action_marked * torch.exp(log_mark)
            attribution[event_intervals] = event_action_marked / torch.clamp(
                routine_marked + event_action_marked, min=1e-30
            )
        return nll, attribution


def regularization(model: LamppModel) -> torch.Tensor:
    terms = [
        model.routine_mu_weights.square().mean(),
        model.mark_weights.square().mean(),
    ]
    if model.mode != "routine":
        terms.append(model.action_alpha_weights.square().mean())
    if model.mode == "learned":
        terms.append(model.action_mu_weights.square().mean())
    return torch.stack(terms).sum()


def user_mean_nll(
    model: LamppModel, batch: Batch
) -> tuple[float, dict[str, float], np.ndarray]:
    model.eval()
    with torch.no_grad():
        interval_nll, attribution = model.interval_nll(batch)
    values = interval_nll.detach().cpu().numpy()
    users: dict[str, list[float]] = defaultdict(list)
    for user_id, value in zip(batch.user_ids.tolist(), values.tolist()):
        users[str(user_id)].append(float(value))
    per_user = {
        user_id: float(np.mean(user_values))
        for user_id, user_values in users.items()
    }
    return (
        float(np.mean(list(per_user.values()))),
        per_user,
        attribution.detach().cpu().numpy(),
    )


def model_factory(
    batch: Batch,
    mode: str,
    fixed_half_life: float | None = None,
    fixed_window_hours: float | None = None,
) -> LamppModel:
    durations = batch.durations.detach().cpu().numpy()
    log_durations = np.log(durations)
    return LamppModel(
        time_dimensions=batch.time_features.shape[1],
        mark_dimensions=batch.candidate_features.shape[1],
        action_dimensions=batch.action_features.shape[1],
        routine_median=float(np.median(durations)),
        routine_log_sd=float(np.std(log_durations)),
        mode=mode,
        fixed_half_life=fixed_half_life,
        fixed_window_hours=fixed_window_hours,
    ).to(batch.durations.device)


def train_with_validation(
    train_batch: Batch,
    validation_batch: Batch,
    mode: str,
    l2: float,
    config: dict[str, Any],
    seed: int,
    *,
    fixed_half_life: float | None = None,
    fixed_window_hours: float | None = None,
    max_epochs: int | None = None,
) -> tuple[LamppModel, int, float]:
    torch.manual_seed(seed)
    model = model_factory(
        train_batch, mode, fixed_half_life, fixed_window_hours
    )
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
        interval_nll, _ = model.interval_nll(train_batch)
        weighted = (
            interval_nll * train_batch.user_weights
        ).sum() / train_batch.user_weights.sum()
        loss = weighted + float(l2) * regularization(model)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite LAMPP training loss")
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
    return model, best_epoch, best_validation


def fit_for_epochs(
    batch: Batch,
    mode: str,
    l2: float,
    epochs: int,
    config: dict[str, Any],
    seed: int,
    *,
    fixed_half_life: float | None = None,
    fixed_window_hours: float | None = None,
) -> LamppModel:
    torch.manual_seed(seed)
    model = model_factory(batch, mode, fixed_half_life, fixed_window_hours)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(config["learning_rate"])
    )
    for _ in range(max(1, epochs)):
        model.train()
        optimizer.zero_grad()
        interval_nll, _ = model.interval_nll(batch)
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


def build_batch(
    intervals: Sequence[RiskInterval],
    selected_users: set[str],
    prior_training_users: set[str],
    place_counts: dict[str, Counter[str]],
    action_matrix: np.ndarray,
    components: Sequence[ActionComponent],
    device: torch.device,
    *,
    exact_target_only: bool = True,
) -> Batch:
    batch = prepare_batch(
        intervals,
        selected_users,
        prior_training_users,
        place_counts,
        action_matrix,
        device,
    )
    attach_marked_pairs(
        batch,
        intervals,
        selected_users,
        components,
        device,
        exact_target_only=exact_target_only,
    )
    return batch


def select_l2(
    intervals: Sequence[RiskInterval],
    outer_training_users: np.ndarray,
    place_counts: dict[str, Counter[str]],
    action_matrix: np.ndarray,
    components: Sequence[ActionComponent],
    device: torch.device,
    config: dict[str, Any],
    mode: str,
    seed: int,
    *,
    smoke: bool,
) -> tuple[float, int, dict[str, Any]]:
    splitter = GroupKFold(
        n_splits=2 if smoke else int(config["inner_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    candidates = [float(config["l2_grid"][1])] if smoke else [
        float(value) for value in config["l2_grid"]
    ]
    records: dict[str, Any] = {}
    best_l2 = candidates[0]
    best_score = math.inf
    best_epochs: list[int] = []
    dummy_x = np.zeros((len(outer_training_users), 1))
    for l2 in candidates:
        scores: list[float] = []
        epochs: list[int] = []
        for inner_fold, (train_index, validation_index) in enumerate(
            splitter.split(
                dummy_x,
                groups=outer_training_users,
            )
        ):
            train_users = set(outer_training_users[train_index].tolist())
            validation_users = set(
                outer_training_users[validation_index].tolist()
            )
            train_batch = build_batch(
                intervals,
                train_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                device,
                exact_target_only=mode != "type_only",
            )
            validation_batch = build_batch(
                intervals,
                validation_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                device,
                exact_target_only=mode != "type_only",
            )
            _, epoch, score = train_with_validation(
                train_batch,
                validation_batch,
                mode,
                l2,
                config,
                seed + inner_fold,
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


def paired_bootstrap(
    routine: dict[str, float],
    learned: dict[str, float],
    replicates: int,
    seed: int,
) -> dict[str, float]:
    users = sorted(set(routine) & set(learned))
    differences = np.asarray(
        [learned[user] - routine[user] for user in users],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = rng.integers(0, len(differences), size=len(differences))
        draws[index] = float(np.mean(differences[sample]))
    return {
        "users": len(users),
        "mean_difference": float(np.mean(differences)),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
        "win_fraction": float(np.mean(differences < 0.0)),
    }


def run_self_check() -> None:
    device = torch.device("cpu")
    batch = Batch(
        user_ids=np.asarray(["u", "u"], dtype=object),
        event_mask=torch.as_tensor([True, False]),
        time_features=torch.zeros((2, 2)),
        durations=torch.as_tensor([2.0, 3.0]),
        candidate_features=torch.as_tensor(
            [[1.0, 0.0], [0.0, 1.0]]
        ),
        candidate_interval=torch.as_tensor([0, 0]),
        observed_candidate_rows=torch.as_tensor([0]),
        action_features=torch.as_tensor([[1.0, 0.0]]),
        integral_interval=torch.as_tensor([0, 1]),
        integral_action=torch.as_tensor([0, 0]),
        integral_lower=torch.as_tensor([0.0, 2.0]),
        integral_upper=torch.as_tensor([2.0, 5.0]),
        marked_interval=torch.as_tensor([0]),
        marked_action=torch.as_tensor([0]),
        marked_delay=torch.as_tensor([2.0]),
        user_weights=torch.as_tensor([0.5, 0.5]),
    )
    for mode in ("routine", "learned", "fixed", "window", "type_only"):
        model = LamppModel(
            2,
            2,
            2,
            routine_median=2.0,
            routine_log_sd=0.8,
            mode=mode,
            fixed_half_life=6.0 if mode == "fixed" else None,
            fixed_window_hours=6.0 if mode == "window" else None,
        ).to(device)
        nll, attribution = model.interval_nll(batch)
        assert nll.shape == (2,)
        assert torch.isfinite(nll).all()
        assert torch.all((attribution >= 0.0) & (attribution <= 1.0))
        nll.sum().backward()
    print("LAMPP V1 tensor likelihood self-check passed")


def main() -> None:
    args = parse_args()
    if args.self_check:
        run_self_check()
        return
    config = json.loads(args.config.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = source.read_manifest(args.manifest)
    timelines = source.read_timelines(
        args.input,
        manifest,
        timedelta(minutes=int(config["merge_same_poi_gap_minutes"])),
        include_confirmatory=False,
    )
    intervals, components, place_counts = build_sequences(
        timelines, int(config["warmup_completed_stays"])
    )
    action_matrix = hashed_action_matrix(
        components, int(config["action_hash_features"])
    )
    users = np.asarray(sorted({interval.user_id for interval in intervals}))
    outer_splitter = GroupKFold(
        n_splits=int(config["outer_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    dummy_x = np.zeros((len(users), 1))
    fold_results: list[dict[str, Any]] = []
    routine_predictions: dict[str, float] = {}
    learned_predictions: dict[str, float] = {}
    outer_splits = list(outer_splitter.split(dummy_x, groups=users))
    if args.smoke_fold is not None:
        if args.smoke_fold < 0 or args.smoke_fold >= len(outer_splits):
            raise ValueError("--smoke-fold is out of range")
        outer_splits = [outer_splits[args.smoke_fold]]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for result_index, (train_index, test_index) in enumerate(outer_splits):
        fold = args.smoke_fold if args.smoke_fold is not None else result_index
        train_users_array = users[train_index]
        test_users = set(users[test_index].tolist())
        train_users = set(train_users_array.tolist())
        fold_record: dict[str, Any] = {
            "fold": fold,
            "train_users": len(train_users),
            "test_users": len(test_users),
        }
        fitted: dict[str, tuple[LamppModel, Batch]] = {}
        for mode in ("routine", "learned"):
            l2, epochs, inner = select_l2(
                intervals,
                train_users_array,
                place_counts,
                action_matrix,
                components,
                device,
                config,
                mode,
                seed + 1000 * fold + (0 if mode == "routine" else 100),
                smoke=args.smoke_fold is not None,
            )
            train_batch = build_batch(
                intervals,
                train_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                device,
            )
            test_batch = build_batch(
                intervals,
                test_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                device,
            )
            model = fit_for_epochs(
                train_batch,
                mode,
                l2,
                epochs,
                config,
                seed + fold,
            )
            mean_nll, per_user, attribution = user_mean_nll(
                model, test_batch
            )
            if mode == "routine":
                routine_predictions.update(per_user)
            else:
                learned_predictions.update(per_user)
            fold_record[mode] = {
                "selected_l2": l2,
                "selected_epochs": epochs,
                "inner": inner,
                "test_mean_user_interval_nll": mean_nll,
                "mean_event_action_attribution": (
                    float(np.mean(attribution[test_batch.event_mask.cpu().numpy()]))
                    if mode == "learned"
                    else 0.0
                ),
            }
            fitted[mode] = (model, test_batch)
        fold_record["learned_minus_routine"] = (
            fold_record["learned"]["test_mean_user_interval_nll"]
            - fold_record["routine"]["test_mean_user_interval_nll"]
        )
        fold_results.append(fold_record)
        checkpoint = {
            "protocol_version": config["protocol_version"],
            "engineering_smoke": args.smoke_fold is not None,
            "device": str(device),
            "users": len(users),
            "intervals": len(intervals),
            "events": sum(interval.has_event for interval in intervals),
            "action_components": len(components),
            "folds": fold_results,
        }
        (args.output_dir / "checkpoint.json").write_text(
            json.dumps(checkpoint, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"fold={fold} routine={fold_record['routine']['test_mean_user_interval_nll']:.6f} "
            f"learned={fold_record['learned']['test_mean_user_interval_nll']:.6f} "
            f"diff={fold_record['learned_minus_routine']:.6f}",
            flush=True,
        )

    output = {
        "protocol_version": config["protocol_version"],
        "engineering_smoke": args.smoke_fold is not None,
        "device": str(device),
        "users": len(users),
        "intervals": len(intervals),
        "events": sum(interval.has_event for interval in intervals),
        "censored_intervals": sum(
            not interval.has_event for interval in intervals
        ),
        "action_components": len(components),
        "folds": fold_results,
        "paired_user_bootstrap": paired_bootstrap(
            routine_predictions,
            learned_predictions,
            int(config["bootstrap_replicates"]),
            seed,
        ),
        "input_sha256": source.sha256_path(args.input),
        "manifest_sha256": source.sha256_path(args.manifest),
        "config_sha256": source.sha256_path(args.config),
    }
    output["primary_gate_passed"] = (
        not output["engineering_smoke"]
        and output["paired_user_bootstrap"]["ci_upper"] < 0.0
    )
    filename = (
        f"smoke_fold_{args.smoke_fold}.json"
        if args.smoke_fold is not None
        else "nested_results.json"
    )
    (args.output_dir / filename).write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output["paired_user_bootstrap"], indent=2))


if __name__ == "__main__":
    main()
