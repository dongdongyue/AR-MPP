"""Nested user-level cross-validation for AR-MPP."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from datetime import timedelta
from pathlib import Path
from statistics import median
from typing import Any, Sequence
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
import ar_mpp.data.preprocessing as source
from ar_mpp.models.ar_mpp import (
    ARMPP,
    Batch,
    inverse_softplus,
    model_factory,
    regularization,
)
from ar_mpp.data.features import (
    cyclic_hour_affinity,
    action_features,
    semantic_action_text,
    interval_time_features,
    hashed_action_matrix,
)
from ar_mpp.data.sequences import (
    ActionComponent,
    CandidateState,
    RiskInterval,
    normalize_poi,
    action_target,
    build_sequences,
    training_place_prior,
    prepare_batch,
    attach_marked_pairs,
    build_batch,
)
from ar_mpp.evaluation.metrics import user_mean_nll, paired_bootstrap
from ar_mpp.training.trainer import train_with_validation, fit_for_epochs


# Re-export the original research API for baseline and ablation modules.
__all__ = [
    "ARMPP",
    "LamppModel",
    "Batch",
    "inverse_softplus",
    "model_factory",
    "regularization",
    "cyclic_hour_affinity",
    "action_features",
    "semantic_action_text",
    "interval_time_features",
    "hashed_action_matrix",
    "ActionComponent",
    "CandidateState",
    "RiskInterval",
    "normalize_poi",
    "action_target",
    "build_sequences",
    "training_place_prior",
    "prepare_batch",
    "attach_marked_pairs",
    "build_batch",
    "user_mean_nll",
    "paired_bootstrap",
    "source",
    "train_with_validation",
    "fit_for_epochs",
    "select_l2",
    "run_self_check",
    "main",
]
LamppModel = ARMPP


def parse_args() -> argparse.Namespace:
    study_root = Path(__file__).resolve().parents[2]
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
        default=study_root / "outputs" / "splits" / "user_split_manifest.csv",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=study_root / "configs" / "ar_mpp.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study_root / "outputs" / "cross_validation",
    )
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument(
        "--smoke-fold",
        type=int,
        default=None,
        help="Engineering-only outer fold with reduced epochs; not inferential.",
    )
    return parser.parse_args()


def select_l2(
    intervals: Sequence[RiskInterval],
    outer_training_users: np.ndarray,
    place_counts: dict[str, Counter[str]],
    action_matrix: np.ndarray,
    components: Sequence[ActionComponent],
    device: torch.device,
    config: dict[str, Any],
    mode: str,
    seed: int,
    *,
    smoke: bool,
) -> tuple[float, int, dict[str, Any]]:
    splitter = GroupKFold(
        n_splits=2 if smoke else int(config["inner_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    candidates = (
        [float(config["l2_grid"][1])]
        if smoke
        else [float(value) for value in config["l2_grid"]]
    )
    records: dict[str, Any] = {}
    best_l2 = candidates[0]
    best_score = math.inf
    best_epochs: list[int] = []
    dummy_x = np.zeros((len(outer_training_users), 1))
    for l2 in candidates:
        scores: list[float] = []
        epochs: list[int] = []
        for inner_fold, (train_index, validation_index) in enumerate(
            splitter.split(
                dummy_x,
                groups=outer_training_users,
            )
        ):
            train_users = set(outer_training_users[train_index].tolist())
            validation_users = set(outer_training_users[validation_index].tolist())
            train_batch = build_batch(
                intervals,
                train_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                device,
                exact_target_only=mode != "type_only",
            )
            validation_batch = build_batch(
                intervals,
                validation_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                device,
                exact_target_only=mode != "type_only",
            )
            _, epoch, score = train_with_validation(
                train_batch,
                validation_batch,
                mode,
                l2,
                config,
                seed + inner_fold,
                max_epochs=40 if smoke else None,
            )
            scores.append(score)
            epochs.append(epoch)
        mean_score = float(np.mean(scores))
        records[str(l2)] = {
            "fold_scores": scores,
            "fold_epochs": epochs,
            "mean_score": mean_score,
        }
        if mean_score < best_score:
            best_score = mean_score
            best_l2 = l2
            best_epochs = epochs
    return best_l2, max(1, int(round(median(best_epochs)))), records


def run_self_check() -> None:
    device = torch.device("cpu")
    batch = Batch(
        user_ids=np.asarray(["u", "u"], dtype=object),
        event_mask=torch.as_tensor([True, False]),
        time_features=torch.zeros((2, 2)),
        durations=torch.as_tensor([2.0, 3.0]),
        candidate_features=torch.as_tensor([[1.0, 0.0], [0.0, 1.0]]),
        candidate_interval=torch.as_tensor([0, 0]),
        observed_candidate_rows=torch.as_tensor([0]),
        action_features=torch.as_tensor([[1.0, 0.0]]),
        integral_interval=torch.as_tensor([0, 1]),
        integral_action=torch.as_tensor([0, 0]),
        integral_lower=torch.as_tensor([0.0, 2.0]),
        integral_upper=torch.as_tensor([2.0, 5.0]),
        marked_interval=torch.as_tensor([0]),
        marked_action=torch.as_tensor([0]),
        marked_delay=torch.as_tensor([2.0]),
        user_weights=torch.as_tensor([0.5, 0.5]),
    )
    for mode in ("routine", "learned", "fixed", "window", "type_only"):
        model = ARMPP(
            2,
            2,
            2,
            routine_median=2.0,
            routine_log_sd=0.8,
            mode=mode,
            fixed_half_life=6.0 if mode == "fixed" else None,
            fixed_window_hours=6.0 if mode == "window" else None,
        ).to(device)
        nll, attribution = model.interval_nll(batch)
        assert nll.shape == (2,)
        assert torch.isfinite(nll).all()
        assert torch.all((attribution >= 0.0) & (attribution <= 1.0))
        nll.sum().backward()
    print("LAMPP V1 tensor likelihood self-check passed")


def main() -> None:
    args = parse_args()
    if args.self_check:
        run_self_check()
        return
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
    intervals, components, place_counts = build_sequences(
        timelines, int(config["warmup_completed_stays"])
    )
    action_matrix = hashed_action_matrix(
        components, int(config["action_hash_features"])
    )
    users = np.asarray(sorted({interval.user_id for interval in intervals}))
    outer_splitter = GroupKFold(
        n_splits=int(config["outer_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    dummy_x = np.zeros((len(users), 1))
    fold_results: list[dict[str, Any]] = []
    routine_predictions: dict[str, float] = {}
    learned_predictions: dict[str, float] = {}
    outer_splits = list(outer_splitter.split(dummy_x, groups=users))
    if args.smoke_fold is not None:
        if args.smoke_fold < 0 or args.smoke_fold >= len(outer_splits):
            raise ValueError("--smoke-fold is out of range")
        outer_splits = [outer_splits[args.smoke_fold]]

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for result_index, (train_index, test_index) in enumerate(outer_splits):
        fold = args.smoke_fold if args.smoke_fold is not None else result_index
        train_users_array = users[train_index]
        test_users = set(users[test_index].tolist())
        train_users = set(train_users_array.tolist())
        fold_record: dict[str, Any] = {
            "fold": fold,
            "train_users": len(train_users),
            "test_users": len(test_users),
        }
        fitted: dict[str, tuple[ARMPP, Batch]] = {}
        for mode in ("routine", "learned"):
            l2, epochs, inner = select_l2(
                intervals,
                train_users_array,
                place_counts,
                action_matrix,
                components,
                device,
                config,
                mode,
                seed + 1000 * fold + (0 if mode == "routine" else 100),
                smoke=args.smoke_fold is not None,
            )
            train_batch = build_batch(
                intervals,
                train_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                device,
            )
            test_batch = build_batch(
                intervals,
                test_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                device,
            )
            model = fit_for_epochs(
                train_batch,
                mode,
                l2,
                epochs,
                config,
                seed + fold,
            )
            mean_nll, per_user, attribution = user_mean_nll(model, test_batch)
            if mode == "routine":
                routine_predictions.update(per_user)
            else:
                learned_predictions.update(per_user)
            fold_record[mode] = {
                "selected_l2": l2,
                "selected_epochs": epochs,
                "inner": inner,
                "test_mean_user_interval_nll": mean_nll,
                "mean_event_action_attribution": (
                    float(np.mean(attribution[test_batch.event_mask.cpu().numpy()]))
                    if mode == "learned"
                    else 0.0
                ),
            }
            fitted[mode] = (model, test_batch)
        fold_record["learned_minus_routine"] = (
            fold_record["learned"]["test_mean_user_interval_nll"]
            - fold_record["routine"]["test_mean_user_interval_nll"]
        )
        fold_results.append(fold_record)
        checkpoint = {
            "protocol_version": config["protocol_version"],
            "engineering_smoke": args.smoke_fold is not None,
            "device": str(device),
            "users": len(users),
            "intervals": len(intervals),
            "events": sum(interval.has_event for interval in intervals),
            "action_components": len(components),
            "folds": fold_results,
        }
        (args.output_dir / "checkpoint.json").write_text(
            json.dumps(checkpoint, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"fold={fold} routine={fold_record['routine']['test_mean_user_interval_nll']:.6f} "
            f"learned={fold_record['learned']['test_mean_user_interval_nll']:.6f} "
            f"diff={fold_record['learned_minus_routine']:.6f}",
            flush=True,
        )

    output = {
        "protocol_version": config["protocol_version"],
        "engineering_smoke": args.smoke_fold is not None,
        "device": str(device),
        "users": len(users),
        "intervals": len(intervals),
        "events": sum(interval.has_event for interval in intervals),
        "censored_intervals": sum(not interval.has_event for interval in intervals),
        "action_components": len(components),
        "folds": fold_results,
        "paired_user_bootstrap": paired_bootstrap(
            routine_predictions,
            learned_predictions,
            int(config["bootstrap_replicates"]),
            seed,
        ),
        "input_sha256": source.sha256_path(args.input),
        "manifest_sha256": source.sha256_path(args.manifest),
        "config_sha256": source.sha256_path(args.config),
    }
    output["primary_gate_passed"] = (
        not output["engineering_smoke"]
        and output["paired_user_bootstrap"]["ci_upper"] < 0.0
    )
    filename = (
        f"smoke_fold_{args.smoke_fold}.json"
        if args.smoke_fold is not None
        else "nested_results.json"
    )
    (args.output_dir / filename).write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output["paired_user_bootstrap"], indent=2))


if __name__ == "__main__":
    main()
