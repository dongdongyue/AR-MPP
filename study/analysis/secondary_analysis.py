"""Run the prespecified TBS secondary analyses around frozen LAMPP V1.

The script adds a nested fixed rectangular-window comparator, continuous
conflict diagnostics, learned delay profiles, hard-versus-marginal semantic
recovery, and deployment missing-rate sensitivity. Confirmatory payloads are
never parsed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import timedelta
from pathlib import Path
from statistics import median
from typing import Any, Sequence

import numpy as np
import torch
from scipy.stats import norm
from sklearn.model_selection import GroupKFold

import mobility_data as source
import likelihood_diagnostics as diagnostics
import field_values as field_value
import fixed_decay as fixed_check
import field_recovery as recovery
import partial_observations as partial
import nested_cv as lampp


MISSING_RATES = (0.0, 0.10, 0.25, 0.50, 0.75, 1.0)
EXTRA_POSTERIOR_KEYS = ("jina_v3", "qwen3_4b")
WINDOW_WIDTHS_HOURS = (3.0, 6.0, 12.0, 24.0, 48.0, 96.0, 168.0)
CONFLICT_BINS = 12
DELAY_GRID_HOURS = np.geomspace(0.25, 168.0, 80)


def parse_args() -> argparse.Namespace:
    study = Path(__file__).resolve().parents[1]
    project = Path(__file__).resolve().parents[2]
    result_dir = (
        study
        / "experiments"
        / "results"
        / "lampp_information_substitution_v1"
    )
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
        default=study
        / "experiments"
        / "configs"
        / "lampp_v1_primary_frozen.json",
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
        "--field-value-results",
        type=Path,
        default=result_dir / "field_value_results.json",
    )
    parser.add_argument(
        "--recovery-results",
        type=Path,
        default=result_dir / "recovery_results_all.json",
    )
    parser.add_argument(
        "--recovery-probabilities",
        type=Path,
        default=result_dir / "recovery_probabilities_all.npz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_tbs_secondary",
    )
    parser.add_argument("--smoke-fold", type=int, default=None)
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def stable_fraction(seed: int, field: str, user: str, index: int) -> float:
    digest = hashlib.sha256(
        f"{seed}|{field}|{user}|{index}".encode("utf-8")
    ).digest()
    return int.from_bytes(digest[:8], "big") / float(2**64)


def action_type(component: lampp.ActionComponent) -> str:
    for key in component.features:
        if key.startswith("action_type="):
            return key.split("=", 1)[1]
    return "missing"


def inner_window_score(
    intervals: Sequence[lampp.RiskInterval],
    components: Sequence[lampp.ActionComponent],
    place_counts: dict[str, Counter[str]],
    action_matrix: np.ndarray,
    outer_users: np.ndarray,
    width: float,
    l2: float,
    config: dict[str, Any],
    device: torch.device,
    seed: int,
    smoke: bool,
) -> tuple[float, list[int], list[float]]:
    splitter = GroupKFold(
        n_splits=2 if smoke else int(config["inner_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    epochs: list[int] = []
    scores: list[float] = []
    for fold, (train_index, validation_index) in enumerate(
        splitter.split(np.zeros((len(outer_users), 1)), groups=outer_users)
    ):
        train_users = set(outer_users[train_index].tolist())
        validation_users = set(outer_users[validation_index].tolist())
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
            "window",
            l2,
            config,
            seed + fold,
            fixed_window_hours=width,
            max_epochs=40 if smoke else None,
        )
        epochs.append(best_epoch)
        scores.append(score)
    return float(np.mean(scores)), epochs, scores


def select_window(
    intervals: Sequence[lampp.RiskInterval],
    components: Sequence[lampp.ActionComponent],
    place_counts: dict[str, Counter[str]],
    action_matrix: np.ndarray,
    outer_users: np.ndarray,
    config: dict[str, Any],
    device: torch.device,
    seed: int,
    smoke: bool,
) -> tuple[float, float, int, dict[str, Any]]:
    widths = (
        [WINDOW_WIDTHS_HOURS[1]]
        if smoke
        else list(WINDOW_WIDTHS_HOURS)
    )
    l2_values = (
        [float(config["l2_grid"][1])]
        if smoke
        else [float(value) for value in config["l2_grid"]]
    )
    middle_l2 = float(config["l2_grid"][1])
    width_records: dict[str, Any] = {}
    selected_width = widths[0]
    selected_score = math.inf
    for width in widths:
        score, epochs, fold_scores = inner_window_score(
            intervals,
            components,
            place_counts,
            action_matrix,
            outer_users,
            width,
            middle_l2,
            config,
            device,
            seed,
            smoke,
        )
        width_records[str(width)] = {
            "l2": middle_l2,
            "mean_score": score,
            "fold_scores": fold_scores,
            "fold_epochs": epochs,
        }
        if score < selected_score:
            selected_score = score
            selected_width = width

    l2_records: dict[str, Any] = {}
    selected_l2 = l2_values[0]
    selected_epochs: list[int] = []
    selected_score = math.inf
    for l2 in l2_values:
        score, epochs, fold_scores = inner_window_score(
            intervals,
            components,
            place_counts,
            action_matrix,
            outer_users,
            selected_width,
            l2,
            config,
            device,
            seed + 100,
            smoke,
        )
        l2_records[str(l2)] = {
            "width_hours": selected_width,
            "mean_score": score,
            "fold_scores": fold_scores,
            "fold_epochs": epochs,
        }
        if score < selected_score:
            selected_score = score
            selected_l2 = l2
            selected_epochs = epochs
    return (
        selected_width,
        selected_l2,
        max(1, int(round(median(selected_epochs)))),
        {
            "selection_order": "width_at_middle_l2_then_l2",
            "width_stage": width_records,
            "l2_stage": l2_records,
        },
    )


def field_inputs(
    components: Sequence[lampp.ActionComponent],
    dimensions: int,
    probability_artifact: Any,
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for field, spec in partial.FIELD_SPECS.items():
        removed = field_value.without_field(components, field)
        base_matrix = lampp.hashed_action_matrix(removed, dimensions)
        labels, classes = recovery.field_labels(components, field)
        artifact_classes = (
            probability_artifact[f"{field}__classes"].astype(str).tolist()
        )
        artifact_labels = probability_artifact[f"{field}__labels"].astype(
            np.int64
        )
        if classes != artifact_classes or not np.array_equal(
            labels, artifact_labels
        ):
            raise ValueError(f"Recovery class mapping changed for {field}")
        output[field] = {
            "components": removed,
            "base_matrix": base_matrix,
            "labels": labels,
            "classes": classes,
            "deltas": partial.class_hash_deltas(
                classes, str(spec["prefix"]), dimensions
            ),
            "generic_qwen": partial.normalise_probability(
                probability_artifact[f"{field}__generic_qwen"]
            ),
            "strongest_non_llm": partial.normalise_probability(
                probability_artifact[
                    f"{field}__{spec['strongest_non_llm']}"
                ]
            ),
            "strongest_non_llm_source": spec["strongest_non_llm"],
        }
        for variant in EXTRA_POSTERIOR_KEYS:
            artifact_key = f"{field}__{variant}"
            if artifact_key in probability_artifact.files:
                output[field][variant] = partial.normalise_probability(
                    probability_artifact[artifact_key]
                )
    return output


def extended_parameters(
    model: lampp.LamppModel,
    base_matrix: np.ndarray,
    deltas: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    alpha, mu, sigma = partial.action_state_parameters(
        model, base_matrix, deltas
    )
    device = model.action_alpha_weights.device
    base = torch.as_tensor(base_matrix, dtype=torch.float32, device=device)
    base_alpha = torch.nn.functional.softplus(
        model.action_alpha_bias + base @ model.action_alpha_weights
    ) + 1e-6
    base_mu = model.action_mu_bias + base @ model.action_mu_weights
    return (
        torch.cat([alpha, base_alpha[:, None]], dim=1),
        torch.cat([mu, base_mu[:, None]], dim=1),
        sigma,
    )


def mixed_probabilities(
    labels: np.ndarray,
    posterior: np.ndarray | None,
    mask: np.ndarray,
    *,
    missing_state: bool,
    hard: bool = False,
) -> np.ndarray:
    classes = int(np.max(labels)) + 1
    result = np.zeros((len(labels), classes + 1), dtype=np.float32)
    result[np.arange(len(labels)), labels] = 1.0
    if not np.any(mask):
        return result
    result[mask] = 0.0
    if missing_state:
        result[mask, -1] = 1.0
    elif posterior is not None and hard:
        chosen = np.argmax(posterior[mask], axis=1)
        result[np.flatnonzero(mask), chosen] = 1.0
    elif posterior is not None:
        result[mask, :-1] = posterior[mask]
    else:
        raise ValueError("A posterior is required outside the missing state")
    return result


def conflict_curve(
    conflicts: Sequence[float],
    differences: Sequence[float],
    users: Sequence[str],
    replicates: int,
    seed: int,
) -> list[dict[str, float | int]]:
    x = np.asarray(conflicts, dtype=np.float64)
    y = np.asarray(differences, dtype=np.float64)
    group = np.asarray(users, dtype=str)
    boundaries = np.quantile(x, np.linspace(0.0, 1.0, CONFLICT_BINS + 1))
    rows: list[dict[str, float | int]] = []
    rng = np.random.default_rng(seed)
    for index in range(CONFLICT_BINS):
        mask = (x >= boundaries[index]) & (
            x <= boundaries[index + 1]
            if index == CONFLICT_BINS - 1
            else x < boundaries[index + 1]
        )
        selected_users = np.unique(group[mask])
        per_user = np.asarray(
            [np.mean(y[mask & (group == user)]) for user in selected_users],
            dtype=np.float64,
        )
        draws = np.empty(replicates, dtype=np.float64)
        for replicate in range(replicates):
            sample = rng.integers(0, len(per_user), len(per_user))
            draws[replicate] = np.mean(per_user[sample])
        rows.append(
            {
                "bin": index + 1,
                "events": int(np.sum(mask)),
                "users": int(len(selected_users)),
                "mean_conflict": float(np.mean(x[mask])),
                "mean_learned_minus_routine_nll": float(np.mean(per_user)),
                "ci_lower": float(np.quantile(draws, 0.025)),
                "ci_upper": float(np.quantile(draws, 0.975)),
            }
        )
    return rows


def delay_report(
    values: dict[str, list[tuple[float, float]]],
) -> dict[str, Any]:
    output: dict[str, Any] = {"hours": DELAY_GRID_HOURS.tolist(), "types": {}}
    for kind, parameters in values.items():
        mu = np.asarray([item[0] for item in parameters], dtype=np.float64)
        sigma = np.asarray([item[1] for item in parameters], dtype=np.float64)
        cdf = norm.cdf(
            (
                np.log(DELAY_GRID_HOURS)[:, None]
                - mu[None, :]
            )
            / sigma[None, :]
        )
        output["types"][kind] = {
            "actions": len(parameters),
            "median_delay_hours": float(np.median(np.exp(mu))),
            "cdf_q25": np.quantile(cdf, 0.25, axis=1).tolist(),
            "cdf_median": np.quantile(cdf, 0.50, axis=1).tolist(),
            "cdf_q75": np.quantile(cdf, 0.75, axis=1).tolist(),
        }
    return output


def self_check() -> None:
    labels = np.asarray([0, 1, 0])
    posterior = np.asarray(
        [[0.2, 0.8], [0.6, 0.4], [0.5, 0.5]], dtype=np.float32
    )
    scores = np.asarray(
        [stable_fraction(7, "x", "u", index) for index in range(3)]
    )
    low = scores < 0.25
    high = scores < 0.75
    assert np.all(~low | high)
    for missing, hard in ((True, False), (False, False), (False, True)):
        values = mixed_probabilities(
            labels,
            posterior,
            high,
            missing_state=missing,
            hard=hard,
        )
        assert np.allclose(values.sum(axis=1), 1.0)
    lampp.run_self_check()
    print(json.dumps({"status": "passed"}))


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = json.loads(args.config.read_text(encoding="utf-8"))
    primary = json.loads(args.primary_results.read_text(encoding="utf-8"))
    field_results = json.loads(
        args.field_value_results.read_text(encoding="utf-8")
    )
    recovery_results = json.loads(
        args.recovery_results.read_text(encoding="utf-8")
    )
    if field_results["confirmatory_payloads_parsed"] != 0:
        raise ValueError("Field-value artifact touched confirmatory payloads")
    if recovery_results["confirmatory_payloads_parsed"] != 0:
        raise ValueError("Recovery artifact touched confirmatory payloads")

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
    dimensions = int(config["action_hash_features"])
    action_matrix = lampp.hashed_action_matrix(components, dimensions)
    users = np.asarray(sorted({item.user_id for item in intervals}))
    component_users = np.asarray([item.user_id for item in components])
    if len(users) != 781 or len(components) != 43_569:
        raise ValueError("Frozen open support changed")

    type_counts = Counter(action_type(component) for component in components)
    top_types = [
        kind
        for kind, _ in type_counts.most_common(4)
        if kind != "missing"
    ]
    probability_artifact = np.load(
        args.recovery_probabilities, allow_pickle=False
    )
    if not np.array_equal(
        probability_artifact["component_users"].astype(str),
        component_users.astype(str),
    ):
        raise ValueError("Recovery component order does not match LAMPP")
    fields = field_inputs(components, dimensions, probability_artifact)
    extra_posteriors = tuple(
        variant
        for variant in EXTRA_POSTERIOR_KEYS
        if all(variant in data for data in fields.values())
    )
    for variant in EXTRA_POSTERIOR_KEYS:
        present = [variant in data for data in fields.values()]
        if any(present) and not all(present):
            raise ValueError(f"Extra posterior is incomplete across fields: {variant}")

    splitter = GroupKFold(
        n_splits=int(config["outer_cv_folds"]),
        shuffle=True,
        random_state=seed,
    )
    splits = list(
        splitter.split(np.zeros((len(users), 1)), groups=users)
    )
    fold_ids = (
        [args.smoke_fold]
        if args.smoke_fold is not None
        else list(range(len(splits)))
    )
    if any(fold is None or fold < 0 or fold >= len(splits) for fold in fold_ids):
        raise ValueError("--smoke-fold is out of range")

    predictions = {mode: {} for mode in ("routine", "learned", "window")}
    conflicts: list[float] = []
    conflict_differences: list[float] = []
    conflict_users: list[str] = []
    delays: dict[str, list[tuple[float, float]]] = {
        kind: [] for kind in top_types
    }
    sensitivity: dict[
        str, dict[str, dict[str, dict[str, float]]]
    ] = {
        field: {
            str(rate): {
                model: {}
                for model in (
                    "full_information",
                    "missing_field",
                    "generic_qwen",
                    "strongest_non_llm",
                    *extra_posteriors,
                )
            }
            for rate in MISSING_RATES
        }
        for field in fields
    }
    argmax_results: dict[str, dict[str, dict[str, float]]] = {
        field: {"marginal": {}, "argmax": {}} for field in fields
    }
    fold_records: list[dict[str, Any]] = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for fold in fold_ids:
        train_index, test_index = splits[int(fold)]
        train_users_array = users[train_index]
        train_users = set(train_users_array.tolist())
        test_users = set(users[test_index].tolist())
        width, window_l2, window_epochs, window_inner = select_window(
            intervals,
            components,
            place_counts,
            action_matrix,
            train_users_array,
            config,
            device,
            seed + 1000 * int(fold),
            args.smoke_fold is not None,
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
        models: dict[str, lampp.LamppModel] = {}
        fold_record: dict[str, Any] = {
            "fold": int(fold),
            "train_users": len(train_users),
            "test_users": len(test_users),
            "window_selection": {
                "selected_width_hours": width,
                "selected_l2": window_l2,
                "selected_epochs": window_epochs,
                "inner": window_inner,
            },
        }
        for mode in ("routine", "learned", "window"):
            if mode == "window":
                l2 = window_l2
                epochs = window_epochs
            else:
                settings = primary["folds"][int(fold)][mode]
                l2 = float(settings["selected_l2"])
                epochs = int(settings["selected_epochs"])
            model = lampp.fit_for_epochs(
                train_batch,
                mode,
                l2,
                epochs,
                config,
                seed + int(fold),
                fixed_window_hours=width if mode == "window" else None,
            )
            mean_nll, per_user, attribution = lampp.user_mean_nll(
                model, test_batch
            )
            predictions[mode].update(per_user)
            models[mode] = model
            fold_record[mode] = {
                "mean_user_interval_nll": mean_nll,
                "mean_event_action_attribution": (
                    float(
                        np.mean(
                            attribution[test_batch.event_mask.cpu().numpy()]
                        )
                    )
                    if mode != "routine"
                    else 0.0
                ),
            }

        selected_intervals = [
            item for item in intervals if item.user_id in test_users
        ]
        diagnostic = diagnostics.fold_diagnostics(
            selected_intervals,
            components,
            test_batch,
            models["routine"],
            models["learned"],
            [6.0, 24.0, 72.0, 168.0],
        )
        conflicts.extend(diagnostic["event_conflicts"])
        conflict_differences.extend(diagnostic["event_nll_differences"])
        conflict_users.extend(diagnostic["event_users"])

        with torch.no_grad():
            _, action_mu, action_sigma = models["learned"].action_parameters(
                test_batch.action_features
            )
        mu_values = action_mu.detach().cpu().numpy()
        sigma_value = float(action_sigma.detach().cpu())
        test_action_mask = np.isin(component_users, list(test_users))
        for index in np.flatnonzero(test_action_mask):
            kind = action_type(components[index])
            if kind in delays:
                delays[kind].append((float(mu_values[index]), sigma_value))

        fold_record["fields"] = {}
        for field, data in fields.items():
            base_batch = lampp.build_batch(
                intervals,
                test_users,
                train_users,
                place_counts,
                data["base_matrix"],
                data["components"],
                device,
            )
            parameters = extended_parameters(
                models["learned"], data["base_matrix"], data["deltas"]
            )
            labels = np.asarray(data["labels"], dtype=np.int64)
            deterministic = np.asarray(
                [
                    stable_fraction(
                        seed, field, str(component_users[index]), index
                    )
                    for index in range(len(components))
                ],
                dtype=np.float64,
            )
            fold_field: dict[str, Any] = {"rates": {}}
            for rate in MISSING_RATES:
                mask = test_action_mask & (deterministic < rate)
                probability_sets = {
                    "full_information": mixed_probabilities(
                        labels,
                        None,
                        np.zeros_like(mask),
                        missing_state=True,
                    ),
                    "missing_field": mixed_probabilities(
                        labels, None, mask, missing_state=True
                    ),
                    "generic_qwen": mixed_probabilities(
                        labels,
                        data["generic_qwen"],
                        mask,
                        missing_state=False,
                    ),
                    "strongest_non_llm": mixed_probabilities(
                        labels,
                        data["strongest_non_llm"],
                        mask,
                        missing_state=False,
                    ),
                }
                probability_sets.update(
                    {
                        variant: mixed_probabilities(
                            labels,
                            data[variant],
                            mask,
                            missing_state=False,
                        )
                        for variant in extra_posteriors
                    }
                )
                rate_record: dict[str, Any] = {
                    "masked_test_actions": int(np.sum(mask)),
                    "models": {},
                }
                for model_name, probabilities in probability_sets.items():
                    score, per_user, attribution, _ = partial.score_marginal(
                        models["learned"],
                        base_batch,
                        probabilities,
                        parameters,
                    )
                    sensitivity[field][str(rate)][model_name].update(per_user)
                    rate_record["models"][model_name] = {
                        "score": score,
                        "attribution_mean": attribution,
                    }
                fold_field["rates"][str(rate)] = rate_record

            all_missing = test_action_mask
            marginal_probability = mixed_probabilities(
                labels,
                data["generic_qwen"],
                all_missing,
                missing_state=False,
            )
            argmax_probability = mixed_probabilities(
                labels,
                data["generic_qwen"],
                all_missing,
                missing_state=False,
                hard=True,
            )
            marginal_score, marginal_user, _, _ = partial.score_marginal(
                models["learned"],
                base_batch,
                marginal_probability,
                parameters,
            )
            argmax_score, argmax_user, _, _ = partial.score_marginal(
                models["learned"],
                base_batch,
                argmax_probability,
                parameters,
            )
            argmax_results[field]["marginal"].update(marginal_user)
            argmax_results[field]["argmax"].update(argmax_user)
            fold_field["hard_vs_marginal"] = {
                "marginal_score": marginal_score,
                "argmax_score": argmax_score,
                "marginal_minus_argmax": marginal_score - argmax_score,
            }
            fold_record["fields"][field] = fold_field

        fold_records.append(fold_record)
        (args.output_dir / "checkpoint.json").write_text(
            json.dumps(
                {
                    "status": "running",
                    "engineering_smoke": args.smoke_fold is not None,
                    "confirmatory_payloads_parsed": 0,
                    "folds": fold_records,
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        print(
            f"fold={fold} window={width:.0f}h "
            f"window_nll={fold_record['window']['mean_user_interval_nll']:.6f}",
            flush=True,
        )

    sensitivity_output: dict[str, Any] = {}
    for field, rate_values in sensitivity.items():
        rows: list[dict[str, Any]] = []
        for rate in MISSING_RATES:
            models = rate_values[str(rate)]
            means = {
                name: float(np.mean(list(values.values())))
                for name, values in models.items()
            }
            comparisons = {
                name: lampp.paired_bootstrap(
                    models["full_information"],
                    values,
                    int(config["bootstrap_replicates"]),
                    seed + int(rate * 1000) + len(field) + len(name),
                )
                for name, values in models.items()
                if name != "full_information"
            }
            rows.append(
                {
                    "missing_rate": rate,
                    "mean_user_joint_nll": means,
                    "comparisons_minus_full": comparisons,
                }
            )
        sensitivity_output[field] = {
            "strongest_non_llm_source": fields[field][
                "strongest_non_llm_source"
            ],
            "rates": rows,
        }

    argmax_output = {
        field: {
            "mean_user_joint_nll": {
                name: float(np.mean(list(values.values())))
                for name, values in variants.items()
            },
            "marginal_minus_argmax": lampp.paired_bootstrap(
                variants["argmax"],
                variants["marginal"],
                int(config["bootstrap_replicates"]),
                seed + 9000 + index,
            ),
        }
        for index, (field, variants) in enumerate(argmax_results.items())
    }

    output = {
        "status": "complete",
        "protocol_version": "lampp_tbs_secondary_v1",
        "engineering_smoke": args.smoke_fold is not None,
        "confirmatory_payloads_parsed": 0,
        "device": str(device),
        "users": len(users),
        "intervals": len(intervals),
        "events": sum(item.has_event for item in intervals),
        "action_components": len(components),
        "folds": fold_records,
        "fixed_window": {
            "window_minus_routine": fixed_check.bootstrap_difference(
                predictions["window"],
                predictions["routine"],
                int(config["bootstrap_replicates"]),
                seed,
            ),
            "learned_minus_window": fixed_check.bootstrap_difference(
                predictions["learned"],
                predictions["window"],
                int(config["bootstrap_replicates"]),
                seed + 1,
            ),
        },
        "continuous_conflict": {
            "definition": (
                "out-of-fold event total-variation distance between learned "
                "and routine place distributions; descriptive"
            ),
            "bins": conflict_curve(
                conflicts,
                conflict_differences,
                conflict_users,
                int(config["bootstrap_replicates"]),
                seed + 2,
            ),
        },
        "learned_delay_profiles": delay_report(delays),
        "hard_vs_marginal": argmax_output,
        "missing_rate_sensitivity": sensitivity_output,
        "input_sha256": source.sha256_path(args.input),
        "manifest_sha256": source.sha256_path(args.manifest),
        "config_sha256": source.sha256_path(args.config),
        "primary_results_sha256": source.sha256_path(args.primary_results),
        "recovery_probabilities_sha256": source.sha256_path(
            args.recovery_probabilities
        ),
    }
    filename = (
        f"smoke_fold_{args.smoke_fold}.json"
        if args.smoke_fold is not None
        else "secondary_results.json"
    )
    (args.output_dir / filename).write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output


def main() -> None:
    args = parse_args()
    if args.self_check:
        self_check()
        return
    output = run(args)
    print(
        json.dumps(
            {
                "fixed_window": output["fixed_window"],
                "hard_vs_marginal": output["hard_vs_marginal"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
