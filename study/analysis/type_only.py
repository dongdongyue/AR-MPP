"""Run the frozen LAMPP target-identity ablation.

The type-only model keeps the learned action timing process but removes exact
action-target identity: action timing intensity is distributed across places
using the routine mark probabilities. Confirmatory payloads are never parsed.
"""

from __future__ import annotations

import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

import mobility_data as source
import nested_cv as lampp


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
        / "lampp_v1_primary_frozen.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study_root
        / "experiments"
        / "results"
        / "lampp_v1_type_only",
    )
    parser.add_argument(
        "--primary-result",
        type=Path,
        default=study_root
        / "experiments"
        / "results"
        / "lampp_v1_nested_converged"
        / "nested_results.json",
        help="Frozen training-only selections reused for routine and learned models.",
    )
    parser.add_argument("--smoke-fold", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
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
    if args.smoke_fold is not None:
        if args.smoke_fold < 0 or args.smoke_fold >= len(outer_splits):
            raise ValueError("--smoke-fold is out of range")
        outer_splits = [outer_splits[args.smoke_fold]]

    predictions: dict[str, dict[str, float]] = {
        "routine": {},
        "type_only": {},
        "learned": {},
    }
    folds: list[dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frozen_primary = json.loads(args.primary_result.read_text(encoding="utf-8"))
    primary_by_fold = {
        int(record["fold"]): record for record in frozen_primary["folds"]
    }

    for result_index, (train_index, test_index) in enumerate(outer_splits):
        fold = args.smoke_fold if args.smoke_fold is not None else result_index
        train_users_array = users[train_index]
        train_users = set(train_users_array.tolist())
        test_users = set(users[test_index].tolist())
        record: dict[str, Any] = {
            "fold": fold,
            "train_users": len(train_users),
            "test_users": len(test_users),
        }
        for mode_index, mode in enumerate(("routine", "type_only", "learned")):
            if args.smoke_fold is None and mode in {"routine", "learned"}:
                frozen = primary_by_fold[fold][mode]
                l2 = float(frozen["selected_l2"])
                epochs = int(frozen["selected_epochs"])
                inner = {
                    "source": "frozen_primary_training_only_selection",
                    "primary_result_sha256": source.sha256_path(
                        args.primary_result
                    ),
                }
            else:
                l2, epochs, inner = lampp.select_l2(
                    intervals,
                    train_users_array,
                    place_counts,
                    action_matrix,
                    components,
                    device,
                    config,
                    mode,
                    seed + 1000 * fold + 100 * mode_index,
                    smoke=args.smoke_fold is not None,
                )
            exact_target_only = mode != "type_only"
            train_batch = lampp.build_batch(
                intervals,
                train_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                device,
                exact_target_only=exact_target_only,
            )
            test_batch = lampp.build_batch(
                intervals,
                test_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                device,
                exact_target_only=exact_target_only,
            )
            model = lampp.fit_for_epochs(
                train_batch,
                mode,
                l2,
                epochs,
                config,
                seed + fold if mode in {"routine", "learned"} else seed + fold + 200,
            )
            mean_nll, per_user, attribution = lampp.user_mean_nll(
                model, test_batch
            )
            predictions[mode].update(per_user)
            record[mode] = {
                "selected_l2": l2,
                "selected_epochs": epochs,
                "inner": inner,
                "test_mean_user_interval_nll": mean_nll,
                "mean_event_action_attribution": (
                    float(
                        np.mean(
                            attribution[
                                test_batch.event_mask.detach().cpu().numpy()
                            ]
                        )
                    )
                    if mode != "routine"
                    else 0.0
                ),
            }
        record["type_only_minus_routine"] = (
            record["type_only"]["test_mean_user_interval_nll"]
            - record["routine"]["test_mean_user_interval_nll"]
        )
        record["learned_minus_type_only"] = (
            record["learned"]["test_mean_user_interval_nll"]
            - record["type_only"]["test_mean_user_interval_nll"]
        )
        folds.append(record)
        (args.output_dir / "checkpoint.json").write_text(
            json.dumps({"folds": folds}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"fold={fold} routine={record['routine']['test_mean_user_interval_nll']:.6f} "
            f"type_only={record['type_only']['test_mean_user_interval_nll']:.6f} "
            f"learned={record['learned']['test_mean_user_interval_nll']:.6f}",
            flush=True,
        )

    comparisons = {}
    for first, second, key in [
        ("type_only", "routine", "type_only_minus_routine"),
        ("learned", "type_only", "learned_minus_type_only"),
        ("learned", "routine", "learned_minus_routine"),
    ]:
        comparisons[key] = lampp.paired_bootstrap(
            predictions[second],
            predictions[first],
            int(config["bootstrap_replicates"]),
            seed,
        )

    output = {
        "protocol_version": config["protocol_version"],
        "engineering_smoke": args.smoke_fold is not None,
        "ablation_definition": (
            "learned action timing intensity distributed through routine "
            "mark probabilities; no exact action-target identity"
        ),
        "confirmatory_timelines_parsed": 0,
        "device": str(device),
        "users": len(users),
        "intervals": len(intervals),
        "events": sum(interval.has_event for interval in intervals),
        "action_components": len(components),
        "folds": folds,
        "comparisons": comparisons,
        "input_sha256": source.sha256_path(args.input),
        "manifest_sha256": source.sha256_path(args.manifest),
        "config_sha256": source.sha256_path(args.config),
        "primary_result_sha256": source.sha256_path(args.primary_result),
    }
    output["type_only_gate_passed"] = (
        not output["engineering_smoke"]
        and comparisons["learned_minus_type_only"]["ci_upper"] < 0.0
    )
    name = (
        f"smoke_fold_{args.smoke_fold}.json"
        if args.smoke_fold is not None
        else "type_only_results.json"
    )
    (args.output_dir / name).write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
