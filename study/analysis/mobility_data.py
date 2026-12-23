"""Run the action-origin feasibility audit and minimal predictive signal gate.

The study conditions on a digital action observed at time t and predicts the
first physical stay that starts after t. Development and validation users are
read from the frozen V4 manifest; confirmatory users are never parsed beyond
their split assignment.

Outputs contain aggregate or user-level metrics only. No row-level trajectory,
episode label, or action text is written.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import GroupKFold


TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
MISSING_SENTINELS = {"", "-", "null", "none", "nan"}
ALLOWED_SPLITS = {"development", "validation", "confirmatory"}


@dataclass(frozen=True)
class StayVisit:
    start: datetime
    end: datetime
    poi: str
    category: str


@dataclass(frozen=True)
class ActionEvent:
    time: datetime
    action_type: str
    start_poi: str
    start_category: str
    end_poi: str
    end_category: str
    travel_mode: str
    location_type: str
    weather: str
    distance: float | None
    duration: float | None


@dataclass(frozen=True)
class UserTimeline:
    user_id: str
    split: str
    current_time: datetime
    stays: tuple[StayVisit, ...]
    actions: tuple[ActionEvent, ...]


@dataclass(frozen=True)
class ActionOrigin:
    user_id: str
    split: str
    action: ActionEvent
    outcome: StayVisit
    outcome_index: int
    history_stays: tuple[StayVisit, ...]
    recent_actions: tuple[ActionEvent, ...]
    followup_hours: float
    exact_match_index: int | None
    exact_match_hours: float | None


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
        default=study_root
        / "experiments"
        / "configs"
        / "v4_p1_action_origin.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study_root
        / "experiments"
        / "results"
        / "v4_p1_action_mobility_gate",
    )
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def parse_time(value: Any) -> datetime:
    return datetime.strptime(str(value), TIME_FORMAT)


def missing_text(value: Any) -> bool:
    return str(value or "").strip().lower() in MISSING_SENTINELS


def normalize_name(value: Any) -> str:
    text = unicodedata.normalize("NFKC", str(value or "")).strip().casefold()
    return re.sub(r"\s+", "", text)


def primary_category(value: Any) -> str:
    text = str(value or "").strip()
    if missing_text(text):
        return ""
    return re.split(r"[;&|]", text, maxsplit=1)[0].strip()


def optional_float(value: Any) -> float | None:
    if missing_text(value):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    required = {
        "seed",
        "warmup_completed_stays",
        "merge_same_poi_gap_minutes",
        "report_horizons_hours",
        "rare_category_min_development_episodes",
        "cv_folds",
        "regularization_grid",
        "bootstrap_replicates",
    }
    missing = required - set(config)
    if missing:
        raise ValueError(f"Config is missing keys: {sorted(missing)}")
    horizons = [float(value) for value in config["report_horizons_hours"]]
    if not horizons or horizons != sorted(set(horizons)) or horizons[0] <= 0:
        raise ValueError("report_horizons_hours must be unique positive values")
    if int(config["warmup_completed_stays"]) < 1:
        raise ValueError("warmup_completed_stays must be positive")
    if int(config["merge_same_poi_gap_minutes"]) < 0:
        raise ValueError("merge_same_poi_gap_minutes must be non-negative")
    if int(config["rare_category_min_development_episodes"]) < 1:
        raise ValueError("rare-category threshold must be positive")
    if int(config["cv_folds"]) < 2:
        raise ValueError("cv_folds must be at least two")
    if not config["regularization_grid"]:
        raise ValueError("regularization_grid cannot be empty")
    if any(float(value) <= 0 for value in config["regularization_grid"]):
        raise ValueError("regularization values must be positive")
    if int(config["bootstrap_replicates"]) < 100:
        raise ValueError("bootstrap_replicates must be at least 100")
    return config


def read_manifest(path: Path) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen split manifest: {path}")
    output: dict[str, str] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            user_id = str(row.get("user_id") or "").strip()
            split = str(row.get("split") or "").strip()
            if not user_id or split not in ALLOWED_SPLITS or user_id in output:
                raise ValueError(f"Invalid manifest row for user {user_id!r}")
            output[user_id] = split
    return output


def normalize_completed_stays(
    history: Sequence[dict[str, Any]],
    current_time: datetime,
    merge_gap: timedelta,
) -> tuple[StayVisit, ...]:
    candidates: list[StayVisit] = []
    for event in history:
        if str(event.get("event_type") or "") != "stay":
            continue
        try:
            start = parse_time(event["event_time_start"])
            end = parse_time(event["event_time_end"])
        except (KeyError, TypeError, ValueError):
            continue
        poi = str(event.get("stay_poi_name") or "").strip()
        category = primary_category(event.get("stay_poi_tag"))
        if (
            end < start
            or end > current_time
            or missing_text(poi)
            or missing_text(category)
        ):
            continue
        candidates.append(StayVisit(start, end, poi, category))

    candidates.sort(key=lambda stay: (stay.start, stay.end, stay.poi))
    retained: list[StayVisit] = []
    for stay in candidates:
        if not retained:
            retained.append(stay)
            continue
        previous = retained[-1]
        if (
            stay.poi == previous.poi
            and stay.category == previous.category
            and stay.start <= previous.end + merge_gap
        ):
            retained[-1] = StayVisit(
                previous.start,
                max(previous.end, stay.end),
                previous.poi,
                previous.category,
            )
        elif stay.start >= previous.end:
            retained.append(stay)
    return tuple(retained)


def normalize_actions(
    history: Sequence[dict[str, Any]],
    current_time: datetime,
) -> tuple[ActionEvent, ...]:
    actions: list[ActionEvent] = []
    for event in history:
        if str(event.get("event_type") or "") != "action":
            continue
        try:
            event_time = parse_time(event["event_time_start"])
        except (KeyError, TypeError, ValueError):
            continue
        if event_time > current_time:
            continue
        actions.append(
            ActionEvent(
                time=event_time,
                action_type=str(event.get("action_type") or "").strip(),
                start_poi=str(event.get("start_poi_name") or "").strip(),
                start_category=primary_category(event.get("start_poi_tag")),
                end_poi=str(event.get("end_poi_name") or "").strip(),
                end_category=primary_category(event.get("end_poi_tag")),
                travel_mode=str(event.get("travel_mode") or "").strip(),
                location_type=str(event.get("location_type") or "").strip(),
                weather=str(event.get("weather") or "").strip(),
                distance=optional_float(event.get("distance")),
                duration=optional_float(event.get("duration")),
            )
        )
    return tuple(sorted(actions, key=lambda action: action.time))


def read_timelines(
    input_path: Path,
    manifest: dict[str, str],
    merge_gap: timedelta,
    *,
    include_confirmatory: bool = False,
) -> list[UserTimeline]:
    timelines: list[UserTimeline] = []
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"id", "history_trajectory", "current_time"}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"Input is missing columns: {sorted(missing)}")
        for row in reader:
            user_id = str(row["id"]).strip()
            if user_id not in manifest:
                raise ValueError(f"User {user_id!r} is absent from frozen manifest")
            split = manifest[user_id]
            if split == "confirmatory" and not include_confirmatory:
                # The raw payload is intentionally not parsed for lockbox users.
                continue
            history = json.loads(row["history_trajectory"])
            current_time = parse_time(row["current_time"])
            timelines.append(
                UserTimeline(
                    user_id=user_id,
                    split=split,
                    current_time=current_time,
                    stays=normalize_completed_stays(history, current_time, merge_gap),
                    actions=normalize_actions(history, current_time),
                )
            )
    return timelines


def build_action_origins(
    timelines: Iterable[UserTimeline],
    warmup: int,
) -> list[ActionOrigin]:
    origins: list[ActionOrigin] = []
    for timeline in timelines:
        stays = timeline.stays
        actions = timeline.actions
        for action_position, action in enumerate(actions):
            history_stays = tuple(stay for stay in stays if stay.end <= action.time)
            if len(history_stays) < warmup:
                continue
            future_pairs = [
                (index, stay)
                for index, stay in enumerate(stays)
                if stay.start > action.time
            ]
            if not future_pairs:
                continue
            outcome_index, outcome = future_pairs[0]
            last_completed_end = history_stays[-1].end
            recent_actions = tuple(
                prior
                for prior in actions[: action_position + 1]
                if prior.time > last_completed_end
            )
            target = normalize_name(action.end_poi)
            exact_match_index: int | None = None
            exact_match_hours: float | None = None
            if target:
                for future_rank, (_, stay) in enumerate(future_pairs, start=1):
                    if normalize_name(stay.poi) == target:
                        exact_match_index = future_rank
                        exact_match_hours = (
                            stay.start - action.time
                        ).total_seconds() / 3600.0
                        break
            origins.append(
                ActionOrigin(
                    user_id=timeline.user_id,
                    split=timeline.split,
                    action=action,
                    outcome=outcome,
                    outcome_index=outcome_index,
                    history_stays=history_stays,
                    recent_actions=recent_actions,
                    followup_hours=(
                        timeline.current_time - action.time
                    ).total_seconds()
                    / 3600.0,
                    exact_match_index=exact_match_index,
                    exact_match_hours=exact_match_hours,
                )
            )
    return origins


def safe_ratio(numerator: int | float, denominator: int | float) -> float | None:
    return None if denominator == 0 else float(numerator) / float(denominator)


def quantiles(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=float)
    return {
        "p10": float(np.quantile(array, 0.10)),
        "p25": float(np.quantile(array, 0.25)),
        "p50": float(np.quantile(array, 0.50)),
        "p75": float(np.quantile(array, 0.75)),
        "p90": float(np.quantile(array, 0.90)),
    }


def target_match_summary(
    origins: Sequence[ActionOrigin],
    horizons: Sequence[float],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    named = [origin for origin in origins if normalize_name(origin.action.end_poi)]

    def summarize(rows: Sequence[ActionOrigin]) -> dict[str, Any]:
        matched = [row for row in rows if row.exact_match_index is not None]
        output: dict[str, Any] = {
            "actions": len(rows),
            "next_stay_exact_matches": sum(
                row.exact_match_index == 1 for row in rows
            ),
            "next_three_stays_exact_matches": sum(
                row.exact_match_index is not None and row.exact_match_index <= 3
                for row in rows
            ),
            "any_future_exact_matches": len(matched),
            "never_exact_matched_in_observed_future": len(rows) - len(matched),
            "match_delay_hours_quantiles": quantiles(
                [
                    float(row.exact_match_hours)
                    for row in matched
                    if row.exact_match_hours is not None
                ]
            ),
            "match_stay_index_quantiles": quantiles(
                [float(row.exact_match_index) for row in matched]
            ),
        }
        for horizon in horizons:
            known = [
                row
                for row in rows
                if row.followup_hours >= horizon
                or (
                    row.exact_match_hours is not None
                    and row.exact_match_hours <= horizon
                )
            ]
            realized = sum(
                row.exact_match_hours is not None
                and row.exact_match_hours <= horizon
                for row in known
            )
            key = f"{horizon:g}h"
            output[f"known_status_{key}"] = len(known)
            output[f"right_censored_{key}"] = len(rows) - len(known)
            output[f"realized_{key}"] = realized
            output[f"realization_rate_{key}"] = safe_ratio(realized, len(known))
        return output

    aggregate = summarize(named)
    aggregate["all_action_origins"] = len(origins)
    aggregate["named_target_action_origins"] = len(named)
    aggregate["named_target_rate"] = safe_ratio(len(named), len(origins))
    by_action: list[dict[str, Any]] = []
    action_types = sorted({row.action.action_type for row in named})
    for action_type in action_types:
        row_summary = summarize(
            [row for row in named if row.action.action_type == action_type]
        )
        row_summary["action_type"] = action_type
        by_action.append(row_summary)
    return aggregate, by_action


def candidate_coverage(origins: Sequence[ActionOrigin]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    populations = {
        "all_action_origins": list(origins),
        "named_target_action_origins": [
            origin for origin in origins if normalize_name(origin.action.end_poi)
        ],
    }
    for population, selected in populations.items():
        exact_history = 0
        exact_current_action = 0
        exact_recent_actions = 0
        exact_history_or_recent = 0
        category_history = 0
        category_current_action = 0
        category_recent_actions = 0
        category_history_or_recent = 0
        multi_target = 0
        for origin in selected:
            outcome_name = normalize_name(origin.outcome.poi)
            history_names = {
                normalize_name(stay.poi) for stay in origin.history_stays
            }
            recent_names = {
                normalize_name(action.end_poi)
                for action in origin.recent_actions
                if normalize_name(action.end_poi)
            }
            history_categories = {
                stay.category for stay in origin.history_stays if stay.category
            }
            recent_categories = {
                action.end_category
                for action in origin.recent_actions
                if action.end_category
            }
            current_name = normalize_name(origin.action.end_poi)
            current_category = origin.action.end_category
            exact_history += outcome_name in history_names
            exact_current_action += bool(current_name) and outcome_name == current_name
            exact_recent_actions += outcome_name in recent_names
            exact_history_or_recent += (
                outcome_name in history_names or outcome_name in recent_names
            )
            category_history += origin.outcome.category in history_categories
            category_current_action += (
                bool(current_category)
                and origin.outcome.category == current_category
            )
            category_recent_actions += origin.outcome.category in recent_categories
            category_history_or_recent += (
                origin.outcome.category in history_categories
                or origin.outcome.category in recent_categories
            )
            multi_target += len(recent_names) >= 2
        denominator = len(selected)
        rows.append(
            {
                "population": population,
                "episodes": denominator,
                "exact_history_count": exact_history,
                "exact_history_rate": safe_ratio(exact_history, denominator),
                "exact_current_action_count": exact_current_action,
                "exact_current_action_rate": safe_ratio(
                    exact_current_action, denominator
                ),
                "exact_recent_actions_count": exact_recent_actions,
                "exact_recent_actions_rate": safe_ratio(
                    exact_recent_actions, denominator
                ),
                "exact_history_or_recent_count": exact_history_or_recent,
                "exact_history_or_recent_rate": safe_ratio(
                    exact_history_or_recent, denominator
                ),
                "category_history_count": category_history,
                "category_history_rate": safe_ratio(category_history, denominator),
                "category_current_action_count": category_current_action,
                "category_current_action_rate": safe_ratio(
                    category_current_action, denominator
                ),
                "category_recent_actions_count": category_recent_actions,
                "category_recent_actions_rate": safe_ratio(
                    category_recent_actions, denominator
                ),
                "category_history_or_recent_count": category_history_or_recent,
                "category_history_or_recent_rate": safe_ratio(
                    category_history_or_recent, denominator
                ),
                "multi_named_target_count": multi_target,
                "multi_named_target_rate": safe_ratio(multi_target, denominator),
            }
        )
    return rows


def semantic_completeness(origins: Sequence[ActionOrigin]) -> list[dict[str, Any]]:
    fields = {
        "action_type": lambda row: not missing_text(row.action.action_type),
        "start_poi": lambda row: not missing_text(row.action.start_poi),
        "start_category": lambda row: not missing_text(row.action.start_category),
        "end_poi": lambda row: not missing_text(row.action.end_poi),
        "end_category": lambda row: not missing_text(row.action.end_category),
        "travel_mode": lambda row: not missing_text(row.action.travel_mode),
        "location_type": lambda row: not missing_text(row.action.location_type),
        "weather": lambda row: not missing_text(row.action.weather),
        "distance": lambda row: row.action.distance is not None,
        "duration": lambda row: row.action.duration is not None,
    }
    output: list[dict[str, Any]] = []
    groups: dict[str, list[ActionOrigin]] = {"ALL": list(origins)}
    for action_type in sorted({row.action.action_type for row in origins}):
        groups[action_type] = [
            row for row in origins if row.action.action_type == action_type
        ]
    for action_type, rows in groups.items():
        for field, predicate in fields.items():
            present = sum(predicate(row) for row in rows)
            output.append(
                {
                    "action_type": action_type,
                    "field": field,
                    "episodes": len(rows),
                    "present": present,
                    "present_rate": safe_ratio(present, len(rows)),
                }
            )
    return output


def split_counts(origins: Sequence[ActionOrigin]) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for split in ("development", "validation"):
        selected = [origin for origin in origins if origin.split == split]
        output[split] = {
            "users": len({origin.user_id for origin in selected}),
            "all_action_origins": len(selected),
            "named_target_action_origins": sum(
                bool(normalize_name(origin.action.end_poi)) for origin in selected
            ),
        }
    return output


def build_taxonomy(
    development_origins: Sequence[ActionOrigin],
    minimum_count: int,
) -> tuple[list[str], dict[str, str], dict[str, int]]:
    counts = Counter(origin.outcome.category for origin in development_origins)
    retained = sorted(
        category for category, count in counts.items() if count >= minimum_count
    )
    class_order = retained + ["Other"]
    mapping = {
        category: category if category in retained else "Other"
        for category in counts
    }
    return class_order, mapping, dict(sorted(counts.items()))


def map_category(category: str, mapping: dict[str, str]) -> str:
    return mapping.get(category, "Other")


def common_features(
    origin: ActionOrigin,
    class_order: Sequence[str],
    mapping: dict[str, str],
) -> dict[str, float | str]:
    history_categories = [
        map_category(stay.category, mapping) for stay in origin.history_stays
    ]
    counts = Counter(history_categories)
    total = len(history_categories)
    features: dict[str, float | str] = {
        "last_category": history_categories[-1],
        "current_start_category": map_category(
            origin.action.start_category, mapping
        ),
        "history_length_log": math.log1p(total),
        "hour_sin": math.sin(2.0 * math.pi * origin.action.time.hour / 24.0),
        "hour_cos": math.cos(2.0 * math.pi * origin.action.time.hour / 24.0),
        "weekday_sin": math.sin(
            2.0 * math.pi * origin.action.time.weekday() / 7.0
        ),
        "weekday_cos": math.cos(
            2.0 * math.pi * origin.action.time.weekday() / 7.0
        ),
        "hours_since_last_completed_stay_log": math.log1p(
            max(
                0.0,
                (
                    origin.action.time - origin.history_stays[-1].end
                ).total_seconds()
                / 3600.0,
            )
        ),
    }
    for category in class_order:
        features[f"routine_fraction::{category}"] = (
            counts.get(category, 0) / total
        )
    return features


def action_features(
    origin: ActionOrigin,
    mapping: dict[str, str],
) -> dict[str, float | str]:
    action = origin.action
    history_names = {
        normalize_name(stay.poi) for stay in origin.history_stays
    }
    target_name = normalize_name(action.end_poi)
    return {
        "action_type": action.action_type or "MISSING",
        "target_category": map_category(action.end_category, mapping),
        "travel_mode": action.travel_mode or "MISSING",
        "location_type": action.location_type or "MISSING",
        "weather": action.weather or "MISSING",
        "distance_log": math.log1p(max(0.0, action.distance or 0.0)),
        "duration_log": math.log1p(max(0.0, action.duration or 0.0)),
        "distance_missing": float(action.distance is None),
        "duration_missing": float(action.duration is None),
        "named_target": float(bool(target_name)),
        "target_seen_in_history": float(
            bool(target_name) and target_name in history_names
        ),
        "recent_named_target_count_log": math.log1p(
            len(
                {
                    normalize_name(item.end_poi)
                    for item in origin.recent_actions
                    if normalize_name(item.end_poi)
                }
            )
        ),
    }


def prepare_model_rows(
    origins: Sequence[ActionOrigin],
    class_order: Sequence[str],
    mapping: dict[str, str],
) -> tuple[
    list[dict[str, float | str]],
    list[dict[str, float | str]],
    np.ndarray,
    np.ndarray,
]:
    class_index = {name: index for index, name in enumerate(class_order)}
    common: list[dict[str, float | str]] = []
    action: list[dict[str, float | str]] = []
    targets: list[int] = []
    groups: list[str] = []
    for origin in origins:
        common.append(common_features(origin, class_order, mapping))
        action.append(action_features(origin, mapping))
        targets.append(class_index[map_category(origin.outcome.category, mapping)])
        groups.append(origin.user_id)
    return common, action, np.asarray(targets), np.asarray(groups)


def merge_feature_rows(
    common: Sequence[dict[str, float | str]],
    action: Sequence[dict[str, float | str]] | None,
) -> list[dict[str, float | str]]:
    if action is None:
        return [dict(row) for row in common]
    return [dict(base, **extra) for base, extra in zip(common, action, strict=True)]


def equal_user_weights(groups: np.ndarray) -> np.ndarray:
    counts = Counter(groups.tolist())
    weights = np.asarray([1.0 / counts[group] for group in groups], dtype=float)
    return weights * (len(weights) / weights.sum())


def aligned_probabilities(
    model: SGDClassifier,
    matrix: Any,
    class_count: int,
) -> np.ndarray:
    raw = model.predict_proba(matrix)
    output = np.full((matrix.shape[0], class_count), 1e-15, dtype=float)
    for position, class_id in enumerate(model.classes_):
        output[:, int(class_id)] = raw[:, position]
    output /= output.sum(axis=1, keepdims=True)
    return output


def user_mean_nll(
    targets: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
) -> float:
    chosen = probabilities[np.arange(len(targets)), targets]
    losses = -np.log(np.clip(chosen, 1e-15, 1.0))
    return float(
        np.mean(
            [
                float(losses[groups == user].mean())
                for user in sorted(set(groups.tolist()))
            ]
        )
    )


def tune_regularization(
    model_name: str,
    matrix: Any,
    targets: np.ndarray,
    groups: np.ndarray,
    class_count: int,
    alpha_grid: Sequence[float],
    folds: int,
    seed: int,
) -> tuple[float, list[dict[str, Any]]]:
    splitter = GroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows: list[dict[str, Any]] = []
    for alpha in alpha_grid:
        fold_scores: list[float] = []
        for fold, (train_index, test_index) in enumerate(
            splitter.split(matrix, targets, groups)
        ):
            model = SGDClassifier(
                loss="log_loss",
                penalty="l2",
                alpha=float(alpha),
                max_iter=2000,
                tol=1e-4,
                average=True,
                random_state=seed,
            )
            model.fit(
                matrix[train_index],
                targets[train_index],
                sample_weight=equal_user_weights(groups[train_index]),
            )
            probabilities = aligned_probabilities(
                model, matrix[test_index], class_count
            )
            fold_scores.append(
                user_mean_nll(
                    targets[test_index],
                    probabilities,
                    groups[test_index],
                )
            )
        mean_score = float(np.mean(fold_scores))
        rows.append(
            {
                "model": model_name,
                "alpha": float(alpha),
                "mean_user_nll": mean_score,
                "fold_user_nll": fold_scores,
            }
        )
        print(
            f"{model_name}: alpha={float(alpha):g}, "
            f"mean-user CV NLL={mean_score:.6f}",
            flush=True,
        )
    best = min(rows, key=lambda row: (row["mean_user_nll"], row["alpha"]))
    return float(best["alpha"]), rows


def weighted_ece(
    targets: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    bins: int = 10,
) -> float:
    weights = equal_user_weights(groups)
    confidence = probabilities.max(axis=1)
    correct = probabilities.argmax(axis=1) == targets
    edges = np.linspace(0.0, 1.0, bins + 1)
    value = 0.0
    for lower, upper in zip(edges[:-1], edges[1:]):
        if upper == 1.0:
            mask = (confidence >= lower) & (confidence <= upper)
        else:
            mask = (confidence >= lower) & (confidence < upper)
        if not mask.any():
            continue
        bin_weight = float(weights[mask].sum() / weights.sum())
        accuracy = float(np.average(correct[mask], weights=weights[mask]))
        mean_confidence = float(
            np.average(confidence[mask], weights=weights[mask])
        )
        value += bin_weight * abs(accuracy - mean_confidence)
    return value


def per_user_metrics(
    model_name: str,
    targets: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
) -> list[dict[str, Any]]:
    chosen = probabilities[np.arange(len(targets)), targets]
    nll = -np.log(np.clip(chosen, 1e-15, 1.0))
    one_hot = np.eye(probabilities.shape[1], dtype=float)[targets]
    brier = np.sum((probabilities - one_hot) ** 2, axis=1)
    top1 = probabilities.argmax(axis=1) == targets
    top3_indices = np.argpartition(probabilities, -3, axis=1)[:, -3:]
    top3 = np.asarray(
        [target in choices for target, choices in zip(targets, top3_indices)]
    )
    rows: list[dict[str, Any]] = []
    for user in sorted(set(groups.tolist())):
        mask = groups == user
        rows.append(
            {
                "user_id": user,
                "model": model_name,
                "episodes": int(mask.sum()),
                "nll": float(nll[mask].mean()),
                "brier": float(brier[mask].mean()),
                "top1": float(top1[mask].mean()),
                "top3": float(top3[mask].mean()),
            }
        )
    return rows


def aggregate_model_metrics(
    model_name: str,
    targets: np.ndarray,
    probabilities: np.ndarray,
    groups: np.ndarray,
    user_rows: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    selected = [row for row in user_rows if row["model"] == model_name]
    return {
        "model": model_name,
        "users": len(selected),
        "episodes": len(targets),
        "mean_user_nll": float(np.mean([row["nll"] for row in selected])),
        "mean_user_brier": float(np.mean([row["brier"] for row in selected])),
        "mean_user_top1": float(np.mean([row["top1"] for row in selected])),
        "mean_user_top3": float(np.mean([row["top3"] for row in selected])),
        "equal_user_weight_ece_10": weighted_ece(
            targets, probabilities, groups, bins=10
        ),
    }


def paired_user_bootstrap(
    per_user_rows: Sequence[dict[str, Any]],
    comparisons: Sequence[tuple[str, str]],
    replicates: int,
    seed: int,
) -> list[dict[str, Any]]:
    table: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for row in per_user_rows:
        table[str(row["user_id"])][str(row["model"])] = {
            metric: float(row[metric])
            for metric in ("nll", "brier", "top1", "top3")
        }
    users = sorted(table)
    rng = np.random.default_rng(seed)
    output: list[dict[str, Any]] = []
    for left, right in comparisons:
        eligible = [
            user for user in users if left in table[user] and right in table[user]
        ]
        for metric in ("nll", "brier", "top1", "top3"):
            differences = np.asarray(
                [
                    table[user][left][metric] - table[user][right][metric]
                    for user in eligible
                ],
                dtype=float,
            )
            draws = np.empty(replicates, dtype=float)
            for draw in range(replicates):
                indices = rng.integers(0, len(differences), len(differences))
                draws[draw] = differences[indices].mean()
            output.append(
                {
                    "left_model": left,
                    "right_model": right,
                    "metric": metric,
                    "direction": "lower_is_better"
                    if metric in {"nll", "brier"}
                    else "higher_is_better",
                    "users": len(eligible),
                    "observed_difference": float(differences.mean()),
                    "ci95_low": float(np.quantile(draws, 0.025)),
                    "ci95_high": float(np.quantile(draws, 0.975)),
                }
            )
    return output


def run_minimal_signal_test(
    origins: Sequence[ActionOrigin],
    config: dict[str, Any],
) -> dict[str, Any]:
    # The primary gate uses target-bearing actions; untargeted actions remain in
    # the feasibility audit and can be added only after this signal is established.
    selected = [
        origin for origin in origins if normalize_name(origin.action.end_poi)
    ]
    development = [
        origin for origin in selected if origin.split == "development"
    ]
    validation = [origin for origin in selected if origin.split == "validation"]
    class_order, mapping, raw_counts = build_taxonomy(
        development,
        int(config["rare_category_min_development_episodes"]),
    )
    dev_common, dev_action, dev_targets, dev_groups = prepare_model_rows(
        development, class_order, mapping
    )
    val_common, val_action, val_targets, val_groups = prepare_model_rows(
        validation, class_order, mapping
    )

    rng = np.random.default_rng(int(config["seed"]))
    dev_permutation = rng.permutation(len(dev_action))
    val_permutation = rng.permutation(len(val_action))
    dev_placebo_action = [dev_action[index] for index in dev_permutation]
    val_placebo_action = [val_action[index] for index in val_permutation]

    m0_vectorizer = DictVectorizer(sparse=True)
    m0_dev = m0_vectorizer.fit_transform(merge_feature_rows(dev_common, None))
    m0_val = m0_vectorizer.transform(merge_feature_rows(val_common, None))

    m1_vectorizer = DictVectorizer(sparse=True)
    m1_dev = m1_vectorizer.fit_transform(
        merge_feature_rows(dev_common, dev_action)
    )
    m1_val = m1_vectorizer.transform(
        merge_feature_rows(val_common, val_action)
    )
    m2_dev = m1_vectorizer.transform(
        merge_feature_rows(dev_common, dev_placebo_action)
    )
    m2_val = m1_vectorizer.transform(
        merge_feature_rows(val_common, val_placebo_action)
    )

    matrices = {
        "M0_routine": (m0_dev, m0_val),
        "M1_routine_plus_action": (m1_dev, m1_val),
        "M2_permuted_action_placebo": (m2_dev, m2_val),
    }
    alpha_grid = [float(value) for value in config["regularization_grid"]]
    selected_alpha: dict[str, float] = {}
    cv_rows: list[dict[str, Any]] = []
    predictions: dict[str, np.ndarray] = {}
    for offset, (model_name, (train_matrix, test_matrix)) in enumerate(
        matrices.items()
    ):
        best_alpha, model_cv_rows = tune_regularization(
            model_name,
            train_matrix,
            dev_targets,
            dev_groups,
            len(class_order),
            alpha_grid,
            int(config["cv_folds"]),
            int(config["seed"]) + offset,
        )
        selected_alpha[model_name] = best_alpha
        cv_rows.extend(model_cv_rows)
        model = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=best_alpha,
            max_iter=2000,
            tol=1e-4,
            average=True,
            random_state=int(config["seed"]) + offset,
        )
        model.fit(
            train_matrix,
            dev_targets,
            sample_weight=equal_user_weights(dev_groups),
        )
        predictions[model_name] = aligned_probabilities(
            model, test_matrix, len(class_order)
        )

    user_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    for model_name, probabilities in predictions.items():
        model_user_rows = per_user_metrics(
            model_name, val_targets, probabilities, val_groups
        )
        user_rows.extend(model_user_rows)
        metric_rows.append(
            aggregate_model_metrics(
                model_name,
                val_targets,
                probabilities,
                val_groups,
                model_user_rows,
            )
        )
    bootstrap_rows = paired_user_bootstrap(
        user_rows,
        (
            ("M1_routine_plus_action", "M0_routine"),
            ("M1_routine_plus_action", "M2_permuted_action_placebo"),
        ),
        int(config["bootstrap_replicates"]),
        int(config["seed"]) + 100,
    )
    bootstrap_index = {
        (
            row["left_model"],
            row["right_model"],
            row["metric"],
        ): row
        for row in bootstrap_rows
    }
    nll_vs_m0 = bootstrap_index[
        ("M1_routine_plus_action", "M0_routine", "nll")
    ]
    nll_vs_m2 = bootstrap_index[
        (
            "M1_routine_plus_action",
            "M2_permuted_action_placebo",
            "nll",
        )
    ]
    gate_pass = (
        nll_vs_m0["ci95_high"] < 0.0 and nll_vs_m2["ci95_high"] < 0.0
    )
    return {
        "population": {
            "definition": "named-target action origins with at least the frozen warm-up completed stays and an observed next stay",
            "development_users": len(set(dev_groups.tolist())),
            "development_episodes": len(dev_targets),
            "validation_users": len(set(val_groups.tolist())),
            "validation_episodes": len(val_targets),
        },
        "taxonomy": {
            "source": "development action-origin outcomes only",
            "class_order": class_order,
            "raw_development_outcome_counts": raw_counts,
        },
        "selected_regularization_alpha": selected_alpha,
        "cv_rows": cv_rows,
        "metrics": metric_rows,
        "per_user_metrics": user_rows,
        "bootstrap": bootstrap_rows,
        "gate": {
            "status": "pass" if gate_pass else "fail",
            "rule": "M1 must reduce mean-user validation NLL versus both M0 and the independently permuted-action placebo with paired user-bootstrap 95% confidence intervals entirely below zero.",
            "nll_difference_m1_minus_m0": nll_vs_m0,
            "nll_difference_m1_minus_m2": nll_vs_m2,
            "confirmatory_users_opened": False,
        },
    }


def write_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run(
    input_path: Path,
    manifest_path: Path,
    config_path: Path,
    output_dir: Path,
    *,
    audit_only: bool,
) -> dict[str, Any]:
    config = load_config(config_path)
    manifest = read_manifest(manifest_path)
    timelines = read_timelines(
        input_path,
        manifest,
        timedelta(minutes=int(config["merge_same_poi_gap_minutes"])),
    )
    origins = build_action_origins(
        timelines, int(config["warmup_completed_stays"])
    )
    horizons = [float(value) for value in config["report_horizons_hours"]]
    match_aggregate, match_by_action = target_match_summary(origins, horizons)
    coverage_rows = candidate_coverage(origins)
    completeness_rows = semantic_completeness(origins)
    audit = {
        "status": "complete",
        "task": "action-origin prediction of the first subsequent physical stay",
        "split_counts": split_counts(origins),
        "target_match": match_aggregate,
        "candidate_coverage": coverage_rows,
        "report_horizons_hours": horizons,
        "report_horizons_are_descriptive_not_model_boundaries": True,
        "confirmatory_users_in_manifest": sum(
            split == "confirmatory" for split in manifest.values()
        ),
        "confirmatory_payloads_parsed": False,
        "row_level_trajectory_data_written": False,
        "input_sha256": sha256_path(input_path),
        "manifest_sha256": sha256_path(manifest_path),
        "config_sha256": sha256_path(config_path),
        "script_sha256_before_outputs": sha256_path(Path(__file__).resolve()),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "feasibility_audit.json", audit)
    write_csv(output_dir / "target_match_by_action.csv", match_by_action)
    write_csv(output_dir / "candidate_coverage.csv", coverage_rows)
    write_csv(output_dir / "semantic_field_completeness.csv", completeness_rows)

    summary: dict[str, Any] = {
        "audit": audit,
        "audit_only": audit_only,
    }
    if not audit_only:
        signal = run_minimal_signal_test(origins, config)
        write_json(
            output_dir / "minimal_signal_summary.json",
            {
                key: value
                for key, value in signal.items()
                if key not in {"per_user_metrics", "bootstrap", "cv_rows"}
            },
        )
        write_csv(output_dir / "minimal_signal_metrics.csv", signal["metrics"])
        write_csv(output_dir / "minimal_signal_cv.csv", signal["cv_rows"])
        write_csv(output_dir / "paired_user_bootstrap.csv", signal["bootstrap"])
        write_csv(output_dir / "per_user_metrics.csv", signal["per_user_metrics"])
        write_json(output_dir / "gate_decision.json", signal["gate"])
        summary["signal_gate"] = signal["gate"]
    write_json(output_dir / "run_summary.json", summary)
    return summary


def self_check() -> dict[str, Any]:
    current = parse_time("2026-01-03 00:00:00")
    stays = tuple(
        StayVisit(
            parse_time(f"2026-01-01 {hour:02d}:00:00"),
            parse_time(f"2026-01-01 {hour:02d}:20:00"),
            f"poi_{hour}",
            f"category_{hour % 2}",
        )
        for hour in range(8)
    )
    action = ActionEvent(
        time=parse_time("2026-01-01 05:30:00"),
        action_type="search",
        start_poi="poi_5",
        start_category="category_1",
        end_poi="poi_7",
        end_category="category_1",
        travel_mode="walk",
        location_type="current",
        weather="clear",
        distance=1000.0,
        duration=600.0,
    )
    timeline = UserTimeline(
        "synthetic",
        "development",
        current,
        stays,
        (action,),
    )
    origins = build_action_origins([timeline], warmup=5)
    assert len(origins) == 1
    origin = origins[0]
    assert len(origin.history_stays) == 6
    assert origin.outcome.poi == "poi_6"
    assert origin.exact_match_index == 2
    assert all(stay.end <= action.time for stay in origin.history_stays)
    assert origin.followup_hours > 0
    aggregate, rows = target_match_summary(origins, [6.0, 24.0])
    assert aggregate["named_target_action_origins"] == 1
    assert aggregate["any_future_exact_matches"] == 1
    assert rows[0]["action_type"] == "search"
    coverage = candidate_coverage(origins)[1]
    assert coverage["exact_current_action_count"] == 0
    assert coverage["category_current_action_count"] == 0
    assert normalize_name(" 商店_０００１ ") == "商店_0001"
    return {
        "status": "pass",
        "checks": [
            "action-time origin",
            "completed-history truncation",
            "first-future-stay outcome",
            "later exact-target realization",
            "descriptive horizon censoring",
            "candidate coverage accounting",
            "Unicode POI normalization",
        ],
    }


def main() -> None:
    args = parse_args()
    if args.self_check:
        result = self_check()
    else:
        result = run(
            args.input.resolve(),
            args.manifest.resolve(),
            args.config.resolve(),
            args.output_dir.resolve(),
            audit_only=args.audit_only,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
