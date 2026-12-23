"""Audit leakage-safe support for replacing selected LAMPP action fields.

This script reads open Task 3 timelines only.  It does not fit a mobility
model, inspect confirmatory payloads, or use subsequent-stay outcomes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.model_selection import GroupKFold

import ar_mpp.data.preprocessing as source
import ar_mpp.training.cross_validation as lampp


FIELDS = {
    "target_category": "target_category=",
    "action_type": "action_type=",
    "travel_mode": "travel_mode=",
}


def parse_args() -> argparse.Namespace:
    study = Path(__file__).resolve().parents[2]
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
        default=study / "outputs" / "splits" / "user_split_manifest.csv",
    )
    parser.add_argument(
        "--lampp-config",
        type=Path,
        default=study / "configs" / "ar_mpp.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study / "outputs" / "field_recovery",
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def feature_value(features: dict[str, float], prefix: str) -> str:
    matches = [key[len(prefix) :] for key in features if key.startswith(prefix)]
    if len(matches) != 1:
        raise AssertionError(f"Expected one {prefix!r} feature, found {matches}")
    return matches[0]


def mask_semantic_text(text: str, field: str) -> str:
    """Remove the tested field from every action in the supplied sequence."""
    if field == "action_type":
        return re.sub(r"(?<=;)type=[^;|]+", "type=[MASKED]", text)
    if field == "travel_mode":
        return re.sub(r"(?<=;)mode=[^;|]+", "mode=[MASKED]", text)
    if field == "target_category":
        return re.sub(
            r"(target=P\d+)\[[^\]]*\]",
            r"\1[MASKED]",
            text,
        )
    raise ValueError(field)


def field_support(
    field: str,
    components: list[lampp.ActionComponent],
    splits: list[tuple[np.ndarray, np.ndarray]],
    users: np.ndarray,
) -> dict[str, Any]:
    prefix = FIELDS[field]
    labels = [feature_value(component.features, prefix) for component in components]
    counts = Counter(labels)
    masked = [
        mask_semantic_text(component.semantic_text, field) for component in components
    ]
    if field == "action_type" and any(
        ";type=" + label in text for label, text in zip(labels, masked)
    ):
        raise AssertionError("Current action type leaked after masking")
    if field == "travel_mode" and any(
        ";mode=" + label in text for label, text in zip(labels, masked)
    ):
        raise AssertionError("Current travel mode leaked after masking")

    fold_support: list[dict[str, Any]] = []
    component_users = np.asarray([component.user_id for component in components])
    for fold, (train_index, test_index) in enumerate(splits):
        train_users = set(users[train_index].tolist())
        test_users = set(users[test_index].tolist())
        train_counts = Counter(
            label for label, user in zip(labels, component_users) if user in train_users
        )
        test_counts = Counter(
            label for label, user in zip(labels, component_users) if user in test_users
        )
        fold_support.append(
            {
                "fold": fold,
                "train_actions": int(sum(train_counts.values())),
                "test_actions": int(sum(test_counts.values())),
                "train_classes": len(train_counts),
                "test_classes": len(test_counts),
                "test_actions_with_unseen_class": int(
                    sum(
                        count
                        for label, count in test_counts.items()
                        if label not in train_counts
                    )
                ),
                "minimum_train_class_count_for_tested_classes": int(
                    min(
                        (
                            train_counts[label]
                            for label in test_counts
                            if label in train_counts
                        ),
                        default=0,
                    )
                ),
            }
        )

    non_missing = {
        label: count for label, count in counts.items() if label != "missing"
    }
    return {
        "actions": len(labels),
        "classes": len(counts),
        "missing_actions": int(counts.get("missing", 0)),
        "missing_fraction": float(counts.get("missing", 0) / max(1, len(labels))),
        "most_common": counts.most_common(20),
        "minimum_nonmissing_class_count": int(min(non_missing.values(), default=0)),
        "fold_support": fold_support,
        "masked_text_sha256": hashlib.sha256(
            "\n".join(masked).encode("utf-8")
        ).hexdigest(),
        "masked_text_contains_field_marker": {
            "target_category": "target=P",
            "action_type": "type=[MASKED]",
            "travel_mode": "mode=[MASKED]",
        }[field],
        "confirmatory_payloads_parsed": 0,
    }


def main() -> None:
    args = parse_args()
    config = json.loads(args.lampp_config.read_text(encoding="utf-8"))
    manifest = source.read_manifest(args.manifest)
    timelines = source.read_timelines(
        args.input,
        manifest,
        timedelta(minutes=int(config["merge_same_poi_gap_minutes"])),
        include_confirmatory=False,
    )
    intervals, components, _ = lampp.build_sequences(
        timelines, int(config["warmup_completed_stays"])
    )
    users = np.asarray(sorted({interval.user_id for interval in intervals}))
    splitter = GroupKFold(
        n_splits=int(config["outer_cv_folds"]),
        shuffle=True,
        random_state=int(config["seed"]),
    )
    splits = list(splitter.split(np.zeros((len(users), 1)), groups=users))
    result = {
        "status": "complete",
        "confirmatory_payloads_parsed": 0,
        "users": len(users),
        "intervals": len(intervals),
        "actions": len(components),
        "fields": {
            field: field_support(field, components, splits, users) for field in FIELDS
        },
        "input_sha256": sha256(args.input),
        "manifest_sha256": sha256(args.manifest),
        "lampp_config_sha256": sha256(args.lampp_config),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "support_audit.json"
    output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
