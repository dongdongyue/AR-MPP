"""Read split labels and normalize observed stays and digital actions."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Sequence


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
