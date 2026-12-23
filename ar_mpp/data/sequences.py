"""Build risk intervals and training batches."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from typing import Sequence
import numpy as np
import torch
import ar_mpp.data.preprocessing as source
from ar_mpp.models.ar_mpp import Batch
from ar_mpp.data.features import (
    cyclic_hour_affinity,
    action_features,
    semantic_action_text,
    interval_time_features,
)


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


def normalize_poi(value: str) -> str:
    return source.normalize_name(value)


def action_target(action: source.ActionEvent) -> str:
    return normalize_poi(action.end_poi)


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
                    timeline.stays[index].start - timeline.stays[index - 1].end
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
                            (outcome.start - prior_visits[-1]).total_seconds() / 3600.0
                            if prior_visits
                            else 0.0
                        ),
                        hour_affinity=cyclic_hour_affinity(prior_visits, outcome.start),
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
                max(
                    0.0,
                    (
                        max(previous.end, components[i].time) - components[i].time
                    ).total_seconds()
                    / 3600.0,
                )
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
                        max(last_stay.end, components[i].time) - components[i].time
                    ).total_seconds()
                    / 3600.0,
                )
                for i in active_ids
            ]
            upper = [
                (timeline.current_time - components[i].time).total_seconds() / 3600.0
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
    prior, unknown_prior = training_place_prior(prior_training_users, place_counts)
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
        marked_action=torch.as_tensor(marked_action, dtype=torch.long, device=device),
        marked_delay=torch.as_tensor(marked_delay, dtype=torch.float32, device=device),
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
    batch.marked_delay = torch.as_tensor(delays, dtype=torch.float32, device=device)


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
