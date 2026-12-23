"""Run frozen LAMPP action-link placebos on the same outer user folds."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

import mobility_data as source
import nested_cv as lampp


PAYLOAD_FIELDS = (
    "action_type",
    "start_poi",
    "start_category",
    "end_poi",
    "end_category",
    "travel_mode",
    "location_type",
    "weather",
    "distance",
    "duration",
)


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
        "--config",
        type=Path,
        default=study / "experiments" / "configs" / "lampp_v1_primary_frozen.json",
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
        "--output",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_v1_placebos"
        / "placebo_results.json",
    )
    return parser.parse_args()


def payload_replace(
    receiver: source.ActionEvent, donor: source.ActionEvent
) -> source.ActionEvent:
    return replace(
        receiver,
        **{field: getattr(donor, field) for field in PAYLOAD_FIELDS},
    )


def transformed_timelines(
    timelines: Sequence[source.UserTimeline],
    condition: str,
    seed: int,
) -> list[source.UserTimeline]:
    if condition == "true":
        return list(timelines)
    rng = np.random.default_rng(seed)
    output: list[source.UserTimeline] = []

    if condition == "cross_user_payload":
        slots = [
            (timeline.user_id, index)
            for timeline in timelines
            for index in range(len(timeline.actions))
        ]
        donors = [
            action for timeline in timelines for action in timeline.actions
        ]
        order = rng.permutation(len(donors))
        donor_by_slot = {
            slot: donors[int(donor_index)]
            for slot, donor_index in zip(slots, order)
        }

    for timeline in timelines:
        actions = list(timeline.actions)
        if condition == "within_user_time":
            times = [action.time for action in actions]
            order = rng.permutation(len(times))
            changed = [
                replace(action, time=times[int(order[index])])
                for index, action in enumerate(actions)
            ]
        elif condition == "within_user_target":
            target_pairs = [
                (action.end_poi, action.end_category) for action in actions
            ]
            order = rng.permutation(len(target_pairs))
            changed = [
                replace(
                    action,
                    end_poi=target_pairs[int(order[index])][0],
                    end_category=target_pairs[int(order[index])][1],
                )
                for index, action in enumerate(actions)
            ]
        elif condition == "cross_user_payload":
            changed = [
                payload_replace(
                    action,
                    donor_by_slot[(timeline.user_id, index)],
                )
                for index, action in enumerate(actions)
            ]
        else:
            raise ValueError(f"Unknown placebo condition: {condition}")
        output.append(
            replace(
                timeline,
                actions=tuple(
                    sorted(
                        changed,
                        key=lambda action: (
                            action.time,
                            action.action_type,
                            action.end_poi,
                        ),
                    )
                ),
            )
        )
    return output


def bootstrap_values(
    values: dict[str, float],
    replicates: int,
    seed: int,
) -> dict[str, float]:
    ordered = np.asarray(
        [values[user] for user in sorted(values)], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    for index in range(replicates):
        sample = rng.integers(0, len(ordered), len(ordered))
        draws[index] = float(np.mean(ordered[sample]))
    return {
        "users": len(ordered),
        "mean": float(np.mean(ordered)),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
    }


def bootstrap_comparison(
    true_values: dict[str, float],
    placebo_values: dict[str, float],
    replicates: int,
    seed: int,
) -> dict[str, float]:
    users = sorted(set(true_values) & set(placebo_values))
    difference = np.asarray(
        [true_values[user] - placebo_values[user] for user in users],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    for index in range(replicates):
        sample = rng.integers(0, len(difference), len(difference))
        draws[index] = float(np.mean(difference[sample]))
    return {
        "users": len(users),
        "mean_true_advantage_minus_placebo_advantage": float(
            np.mean(difference)
        ),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
    }


def evaluate_condition(
    condition: str,
    timelines: Sequence[source.UserTimeline],
    users: np.ndarray,
    outer_splits: list[tuple[np.ndarray, np.ndarray]],
    place_counts: dict[str, Any],
    primary: dict[str, Any],
    config: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[dict[str, float], dict[str, Any]]:
    changed = transformed_timelines(
        timelines, condition, seed + 10000 * (len(condition) + 1)
    )
    intervals, components, changed_place_counts = lampp.build_sequences(
        changed, int(config["warmup_completed_stays"])
    )
    # Stays never change, but use the rebuilt table as an integrity check.
    if changed_place_counts != place_counts:
        raise AssertionError("A placebo changed physical stay histories")
    action_matrix = lampp.hashed_action_matrix(
        components, int(config["action_hash_features"])
    )
    deltas: dict[str, float] = {}
    folds: list[dict[str, Any]] = []

    for fold, (train_index, test_index) in enumerate(outer_splits):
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
        per_mode: dict[str, dict[str, float]] = {}
        fold_record: dict[str, Any] = {"fold": fold}
        for mode in ("routine", "learned"):
            settings = primary["folds"][fold][mode]
            model = lampp.fit_for_epochs(
                train_batch,
                mode,
                float(settings["selected_l2"]),
                int(settings["selected_epochs"]),
                config,
                seed + fold,
            )
            mean_nll, per_user, attribution = lampp.user_mean_nll(
                model, test_batch
            )
            per_mode[mode] = per_user
            fold_record[mode] = {
                "mean_user_interval_nll": mean_nll,
                "mean_event_action_attribution": (
                    float(
                        np.mean(
                            attribution[
                                test_batch.event_mask.cpu().numpy()
                            ]
                        )
                    )
                    if mode == "learned"
                    else 0.0
                ),
            }
        for user in test_users:
            deltas[user] = (
                per_mode["learned"][user] - per_mode["routine"][user]
            )
        fold_record["learned_minus_routine"] = float(
            np.mean([deltas[user] for user in test_users])
        )
        folds.append(fold_record)
        print(
            f"condition={condition} fold={fold} "
            f"diff={fold_record['learned_minus_routine']:.6f}",
            flush=True,
        )
    return deltas, {
        "condition": condition,
        "intervals": len(intervals),
        "events": sum(interval.has_event for interval in intervals),
        "action_components": len(components),
        "folds": folds,
    }


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    primary = json.loads(args.primary_results.read_text(encoding="utf-8"))
    if not primary.get("primary_gate_passed"):
        raise RuntimeError("Primary structured LAMPP gate has not passed")
    seed = int(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = source.read_manifest(args.manifest)
    timelines = source.read_timelines(
        args.input,
        manifest,
        timedelta(minutes=int(config["merge_same_poi_gap_minutes"])),
        include_confirmatory=False,
    )
    true_intervals, _, place_counts = lampp.build_sequences(
        timelines, int(config["warmup_completed_stays"])
    )
    users = np.asarray(
        sorted({interval.user_id for interval in true_intervals})
    )
    splitter = GroupKFold(
        n_splits=int(config["outer_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    outer_splits = list(
        splitter.split(np.zeros((len(users), 1)), groups=users)
    )

    conditions = (
        "true",
        "within_user_time",
        "within_user_target",
        "cross_user_payload",
    )
    deltas: dict[str, dict[str, float]] = {}
    records: dict[str, Any] = {}
    for condition in conditions:
        condition_deltas, record = evaluate_condition(
            condition,
            timelines,
            users,
            outer_splits,
            place_counts,
            primary,
            config,
            seed,
            device,
        )
        deltas[condition] = condition_deltas
        record["advantage_bootstrap"] = bootstrap_values(
            condition_deltas,
            int(config["bootstrap_replicates"]),
            seed,
        )
        records[condition] = record

    comparisons = {
        condition: bootstrap_comparison(
            deltas["true"],
            deltas[condition],
            int(config["bootstrap_replicates"]),
            seed + index,
        )
        for index, condition in enumerate(conditions[1:], start=1)
    }
    output = {
        "protocol_version": config["protocol_version"],
        "device": str(device),
        "placebos_rebuild_timeline_and_candidate_space": True,
        "conditions": records,
        "true_minus_placebo_comparisons": comparisons,
        "placebo_gate_passed": all(
            result["ci_upper"] < 0.0 for result in comparisons.values()
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(comparisons, indent=2))
    print(f"placebo_gate_passed={output['placebo_gate_passed']}")


if __name__ == "__main__":
    main()
