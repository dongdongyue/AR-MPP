"""Compare learned LAMPP kernels with nested-selected fixed exponential decay."""

from __future__ import annotations

import argparse
import json
import math
from datetime import timedelta
from pathlib import Path
from statistics import median
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

import mobility_data as source
import nested_cv as lampp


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
        / "lampp_v1_fixed_decay"
        / "fixed_decay_results.json",
    )
    return parser.parse_args()


def inner_score(
    intervals: list[lampp.RiskInterval],
    components: list[lampp.ActionComponent],
    place_counts: dict[str, Any],
    action_matrix: np.ndarray,
    outer_users: np.ndarray,
    half_life: float,
    l2: float,
    config: dict[str, Any],
    device: torch.device,
    seed: int,
) -> tuple[float, list[int], list[float]]:
    splitter = GroupKFold(
        n_splits=int(config["inner_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    epochs: list[int] = []
    scores: list[float] = []
    dummy = np.zeros((len(outer_users), 1))
    for fold, (train_index, validation_index) in enumerate(
        splitter.split(dummy, groups=outer_users)
    ):
        train_users = set(outer_users[train_index].tolist())
        validation_users = set(
            outer_users[validation_index].tolist()
        )
        train_batch = lampp.build_batch(
            intervals,
            train_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            device,
        )
        validation_batch = lampp.build_batch(
            intervals,
            validation_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            device,
        )
        _, best_epoch, score = lampp.train_with_validation(
            train_batch,
            validation_batch,
            "fixed",
            l2,
            config,
            seed + fold,
            fixed_half_life=half_life,
        )
        epochs.append(best_epoch)
        scores.append(score)
    return float(np.mean(scores)), epochs, scores


def select_fixed(
    intervals: list[lampp.RiskInterval],
    components: list[lampp.ActionComponent],
    place_counts: dict[str, Any],
    action_matrix: np.ndarray,
    outer_users: np.ndarray,
    config: dict[str, Any],
    device: torch.device,
    seed: int,
) -> tuple[float, float, int, dict[str, Any]]:
    # Frozen coordinate-nested selection: choose half-life at the middle L2,
    # then choose L2 at that half-life. Both decisions use all inner folds.
    middle_l2 = float(config["l2_grid"][1])
    half_life_records: dict[str, Any] = {}
    selected_half_life = float(config["fixed_decay_half_lives_hours"][0])
    selected_score = math.inf
    for half_life_value in config["fixed_decay_half_lives_hours"]:
        half_life = float(half_life_value)
        score, epochs, fold_scores = inner_score(
            intervals,
            components,
            place_counts,
            action_matrix,
            outer_users,
            half_life,
            middle_l2,
            config,
            device,
            seed,
        )
        half_life_records[str(half_life)] = {
            "l2": middle_l2,
            "mean_score": score,
            "fold_scores": fold_scores,
            "fold_epochs": epochs,
        }
        if score < selected_score:
            selected_score = score
            selected_half_life = half_life

    l2_records: dict[str, Any] = {}
    selected_l2 = middle_l2
    selected_epochs: list[int] = []
    selected_score = math.inf
    for l2_value in config["l2_grid"]:
        l2 = float(l2_value)
        score, epochs, fold_scores = inner_score(
            intervals,
            components,
            place_counts,
            action_matrix,
            outer_users,
            selected_half_life,
            l2,
            config,
            device,
            seed + 100,
        )
        l2_records[str(l2)] = {
            "half_life": selected_half_life,
            "mean_score": score,
            "fold_scores": fold_scores,
            "fold_epochs": epochs,
        }
        if score < selected_score:
            selected_score = score
            selected_l2 = l2
            selected_epochs = epochs
    return (
        selected_half_life,
        selected_l2,
        max(1, int(round(median(selected_epochs)))),
        {
            "selection_order": "half_life_at_middle_l2_then_l2",
            "half_life_stage": half_life_records,
            "l2_stage": l2_records,
        },
    )


def bootstrap_difference(
    first: dict[str, float],
    second: dict[str, float],
    replicates: int,
    seed: int,
) -> dict[str, float]:
    users = sorted(set(first) & set(second))
    difference = np.asarray(
        [first[user] - second[user] for user in users],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    for index in range(replicates):
        sample = rng.integers(0, len(difference), len(difference))
        draws[index] = float(np.mean(difference[sample]))
    return {
        "users": len(users),
        "mean_difference": float(np.mean(difference)),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
    }


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    primary = json.loads(args.primary_results.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = source.read_manifest(args.manifest)
    timelines = source.read_timelines(
        args.input,
        manifest,
        timedelta(minutes=int(config["merge_same_poi_gap_minutes"])),
        include_confirmatory=False,
    )
    intervals, components, place_counts = lampp.build_sequences(
        timelines, int(config["warmup_completed_stays"])
    )
    action_matrix = lampp.hashed_action_matrix(
        components, int(config["action_hash_features"])
    )
    users = np.asarray(sorted({interval.user_id for interval in intervals}))
    splitter = GroupKFold(
        n_splits=int(config["outer_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    outer_splits = list(
        splitter.split(np.zeros((len(users), 1)), groups=users)
    )
    predictions = {
        "routine": {},
        "learned": {},
        "fixed": {},
    }
    fold_records: list[dict[str, Any]] = []
    args.output.parent.mkdir(parents=True, exist_ok=True)

    for fold, (train_index, test_index) in enumerate(outer_splits):
        train_users_array = users[train_index]
        train_users = set(train_users_array.tolist())
        test_users = set(users[test_index].tolist())
        half_life, fixed_l2, fixed_epochs, inner = select_fixed(
            intervals,
            components,
            place_counts,
            action_matrix,
            train_users_array,
            config,
            device,
            seed + 1000 * fold,
        )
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
        fold_record: dict[str, Any] = {
            "fold": fold,
            "fixed_half_life_hours": half_life,
            "fixed_l2": fixed_l2,
            "fixed_epochs": fixed_epochs,
            "inner": inner,
        }
        for mode in ("routine", "learned", "fixed"):
            if mode == "fixed":
                l2 = fixed_l2
                epochs = fixed_epochs
                fixed_value = half_life
            else:
                settings = primary["folds"][fold][mode]
                l2 = float(settings["selected_l2"])
                epochs = int(settings["selected_epochs"])
                fixed_value = None
            model = lampp.fit_for_epochs(
                train_batch,
                mode,
                l2,
                epochs,
                config,
                seed + fold,
                fixed_half_life=fixed_value,
            )
            mean_nll, per_user, attribution = lampp.user_mean_nll(
                model, test_batch
            )
            predictions[mode].update(per_user)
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
                    if mode != "routine"
                    else 0.0
                ),
            }
        fold_record["learned_minus_fixed"] = (
            fold_record["learned"]["mean_user_interval_nll"]
            - fold_record["fixed"]["mean_user_interval_nll"]
        )
        fold_records.append(fold_record)
        (args.output.parent / "checkpoint.json").write_text(
            json.dumps({"folds": fold_records}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(
            f"fold={fold} half_life={half_life} "
            f"learned_minus_fixed={fold_record['learned_minus_fixed']:.6f}",
            flush=True,
        )

    learned_vs_fixed = bootstrap_difference(
        predictions["learned"],
        predictions["fixed"],
        int(config["bootstrap_replicates"]),
        seed,
    )
    fixed_vs_routine = bootstrap_difference(
        predictions["fixed"],
        predictions["routine"],
        int(config["bootstrap_replicates"]),
        seed + 1,
    )
    output = {
        "protocol_version": config["protocol_version"],
        "device": str(device),
        "folds": fold_records,
        "learned_minus_fixed": learned_vs_fixed,
        "fixed_minus_routine": fixed_vs_routine,
        "learned_kernel_gate_passed": learned_vs_fixed["ci_upper"] < 0.0,
    }
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output["learned_minus_fixed"], indent=2))
    print(
        f"learned_kernel_gate_passed={output['learned_kernel_gate_passed']}"
    )


if __name__ == "__main__":
    main()
