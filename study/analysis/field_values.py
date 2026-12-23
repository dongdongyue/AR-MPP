"""Test whether selected structured action fields add held-out LAMPP value.

Every variant is refitted after removing one field from all action components.
The script reads open Task 3 timelines only and reuses the frozen user folds.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from datetime import timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.model_selection import GroupKFold

import mobility_data as source
import nested_cv as lampp


FIELD_PREFIXES = {
    "target_category": "target_category=",
    "action_type": "action_type=",
    "travel_mode": "travel_mode=",
}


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
        "--lampp-config",
        type=Path,
        default=study
        / "experiments"
        / "configs"
        / "lampp_v1_primary_frozen.json",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=study
        / "experiments"
        / "configs"
        / "lampp_information_substitution_v1_frozen.json",
    )
    parser.add_argument(
        "--reference-results",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_v1_nested_converged"
        / "nested_results.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_information_substitution_v1",
    )
    parser.add_argument(
        "--fields",
        nargs="+",
        choices=sorted(FIELD_PREFIXES),
        default=sorted(FIELD_PREFIXES),
    )
    parser.add_argument("--smoke-fold", type=int, default=None)
    return parser.parse_args()


def without_field(
    components: Sequence[lampp.ActionComponent], field: str
) -> list[lampp.ActionComponent]:
    prefix = FIELD_PREFIXES[field]
    result: list[lampp.ActionComponent] = []
    for component in components:
        features = {
            key: value
            for key, value in component.features.items()
            if not key.startswith(prefix)
        }
        if len(features) != len(component.features) - 1:
            raise AssertionError(f"{field} was not represented exactly once")
        result.append(dataclasses.replace(component, features=features))
    return result


def full_reference_hyperparameters(
    reference: dict[str, Any], fold: int
) -> tuple[float, int, float]:
    record = next(item for item in reference["folds"] if int(item["fold"]) == fold)
    learned = record["learned"]
    return (
        float(learned["selected_l2"]),
        int(learned["selected_epochs"]),
        float(learned["test_mean_user_interval_nll"]),
    )


def main() -> None:
    args = parse_args()
    config = json.loads(args.lampp_config.read_text(encoding="utf-8"))
    protocol = json.loads(args.protocol.read_text(encoding="utf-8"))
    reference = json.loads(args.reference_results.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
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
    users = np.asarray(sorted({interval.user_id for interval in intervals}))
    splitter = GroupKFold(
        n_splits=int(config["outer_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    splits = list(splitter.split(np.zeros((len(users), 1)), groups=users))
    if args.smoke_fold is not None:
        if args.smoke_fold < 0 or args.smoke_fold >= len(splits):
            raise ValueError("--smoke-fold is out of range")
        indexed_splits = [(args.smoke_fold, splits[args.smoke_fold])]
    else:
        indexed_splits = list(enumerate(splits))

    full_matrix = lampp.hashed_action_matrix(
        components, int(config["action_hash_features"])
    )
    removed_components = {
        field: without_field(components, field) for field in args.fields
    }
    removed_matrices = {
        field: lampp.hashed_action_matrix(
            field_components, int(config["action_hash_features"])
        )
        for field, field_components in removed_components.items()
    }
    full_predictions: dict[str, float] = {}
    removed_predictions: dict[str, dict[str, float]] = {
        field: {} for field in args.fields
    }
    folds: list[dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for fold, (train_index, test_index) in indexed_splits:
        train_users_array = users[train_index]
        train_users = set(train_users_array.tolist())
        test_users = set(users[test_index].tolist())
        full_l2, full_epochs, reference_score = full_reference_hyperparameters(
            reference, fold
        )
        full_train = lampp.build_batch(
            intervals,
            train_users,
            train_users,
            place_counts,
            full_matrix,
            components,
            device,
        )
        full_test = lampp.build_batch(
            intervals,
            test_users,
            train_users,
            place_counts,
            full_matrix,
            components,
            device,
        )
        full_model = lampp.fit_for_epochs(
            full_train,
            "learned",
            full_l2,
            full_epochs,
            config,
            seed + fold,
        )
        full_score, per_user_full, _ = lampp.user_mean_nll(full_model, full_test)
        full_predictions.update(per_user_full)
        fold_record: dict[str, Any] = {
            "fold": fold,
            "train_users": len(train_users),
            "test_users": len(test_users),
            "full": {
                "selected_l2": full_l2,
                "selected_epochs": full_epochs,
                "mean_user_interval_joint_nll": full_score,
                "reference_score": reference_score,
                "reproduction_absolute_error": abs(full_score - reference_score),
            },
            "removed": {},
        }

        for field_index, field in enumerate(args.fields):
            matrix = removed_matrices[field]
            field_components = removed_components[field]
            l2, epochs, inner = lampp.select_l2(
                intervals,
                train_users_array,
                place_counts,
                matrix,
                field_components,
                device,
                config,
                "learned",
                seed + 1000 * fold + 100 * (field_index + 2),
                smoke=args.smoke_fold is not None,
            )
            train_batch = lampp.build_batch(
                intervals,
                train_users,
                train_users,
                place_counts,
                matrix,
                field_components,
                device,
            )
            test_batch = lampp.build_batch(
                intervals,
                test_users,
                train_users,
                place_counts,
                matrix,
                field_components,
                device,
            )
            model = lampp.fit_for_epochs(
                train_batch,
                "learned",
                l2,
                epochs,
                config,
                seed + fold + 10000 * (field_index + 1),
            )
            score, per_user, _ = lampp.user_mean_nll(model, test_batch)
            removed_predictions[field].update(per_user)
            fold_record["removed"][field] = {
                "selected_l2": l2,
                "selected_epochs": epochs,
                "mean_user_interval_joint_nll": score,
                "minus_full": score - full_score,
                "inner": inner,
            }
            print(
                f"fold={fold} field={field} full={full_score:.6f} "
                f"removed={score:.6f} delta={score-full_score:.6f}",
                flush=True,
            )
        folds.append(fold_record)
        (args.output_dir / "field_value_checkpoint.json").write_text(
            json.dumps(
                {
                    "status": "running",
                    "engineering_smoke": args.smoke_fold is not None,
                    "confirmatory_payloads_parsed": 0,
                    "folds": folds,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

    comparisons = {
        field: lampp.paired_bootstrap(
            full_predictions,
            removed_predictions[field],
            int(config["bootstrap_replicates"]),
            seed + 100 * (index + 1),
        )
        for index, field in enumerate(args.fields)
    }
    minimum_folds = int(
        protocol["field_value_gate"]["required_favourable_outer_folds"]
    )
    gates = {}
    for field in args.fields:
        favourable = sum(
            fold["removed"][field]["minus_full"] > 0.0 for fold in folds
        )
        gates[field] = {
            "favourable_outer_folds": favourable,
            "ci_lower_greater_than_zero": comparisons[field]["ci_lower"] > 0.0,
            "passed": (
                args.smoke_fold is None
                and favourable >= minimum_folds
                and comparisons[field]["ci_lower"] > 0.0
            ),
        }
    output = {
        "status": "complete",
        "protocol_version": protocol["protocol_version"],
        "engineering_smoke": args.smoke_fold is not None,
        "confirmatory_payloads_parsed": 0,
        "device": str(device),
        "users": len(users),
        "intervals": len(intervals),
        "events": sum(interval.has_event for interval in intervals),
        "action_components": len(components),
        "fields": args.fields,
        "folds": folds,
        "comparisons_removed_minus_full": comparisons,
        "field_value_gates": gates,
        "input_sha256": source.sha256_path(args.input),
        "manifest_sha256": source.sha256_path(args.manifest),
        "lampp_config_sha256": source.sha256_path(args.lampp_config),
        "protocol_sha256": source.sha256_path(args.protocol),
        "reference_results_sha256": source.sha256_path(args.reference_results),
    }
    filename = (
        f"field_value_smoke_fold_{args.smoke_fold}.json"
        if args.smoke_fold is not None
        else "field_value_results.json"
    )
    (args.output_dir / filename).write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"comparisons": comparisons, "gates": gates}, indent=2))


if __name__ == "__main__":
    main()
