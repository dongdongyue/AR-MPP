"""Time, destination and digital action features."""

from __future__ import annotations

import math
from datetime import datetime
from statistics import median
from typing import Sequence, TYPE_CHECKING

if TYPE_CHECKING:
    from .sequences import ActionComponent
import numpy as np
from sklearn.feature_extraction import FeatureHasher
import ar_mpp.data.preprocessing as source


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
        normalized = source.normalize_name(value)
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
        "evidence, not guaranteed intent. Sequence: " + " | ".join(parts)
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
    return (
        hasher.transform([component.features for component in components])
        .toarray()
        .astype(np.float32)
    )
