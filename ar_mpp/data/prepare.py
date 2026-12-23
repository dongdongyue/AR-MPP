"""Validate the benchmark and reconstruct the user splits."""

import csv
import json
from datetime import timedelta
from pathlib import Path

from . import preprocessing as source
from .sequences import build_sequences

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "configs/ar_mpp.json").read_text())
REFERENCE = json.loads((ROOT / "reference/primary.json").read_text())
DATA = ROOT / "LBS-IntentBench/data/task3_gmt/next_step_mobility_prediction.csv"
MANIFEST = ROOT / "outputs/splits/user_split_manifest.csv"


def prepare(path=DATA):
    """Bind split labels to the exact benchmark CSV before parsing open histories."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing CSV at {path}. Run python reproduce.py prepare."
        )
    if source.sha256_path(path) != REFERENCE["input_sha256"]:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Move the file aside and rerun python reproduce.py prepare."
        )
    labels = (ROOT / "reference/split.txt").read_text().strip()
    groups = dict(d="development", v="validation", c="confirmatory")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        mapping = {
            row["id"].strip(): groups[label]
            for row, label in zip(csv.DictReader(stream), labels, strict=True)
        }
    if len(mapping) != len(labels):
        raise ValueError("Duplicate user ID")
    users = source.read_timelines(
        path,
        mapping,
        timedelta(minutes=CONFIG["merge_same_poi_gap_minutes"]),
        include_confirmatory=False,
    )
    intervals, actions, counts = build_sequences(
        users, CONFIG["warmup_completed_stays"]
    )
    stats = dict(
        users=len({x.user_id for x in intervals}),
        intervals=len(intervals),
        events=sum(x.has_event for x in intervals),
        action_components=len(actions),
    )
    if any(v != REFERENCE[k] for k, v in stats.items()):
        raise ValueError(stats)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["user_id", "split"])
        writer.writerows(mapping.items())
    print(stats, flush=True)
    return intervals, actions, counts
