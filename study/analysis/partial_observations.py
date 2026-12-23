"""Evaluate probabilistic recovery under deployment-time missing LAMPP fields.

One full-information LAMPP is fitted per frozen outer fold. Held-out action
fields are then removed, left missing, or integrated over prespecified
out-of-fold recovery posteriors. Confirmatory payloads are never parsed.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from datetime import timedelta
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.feature_extraction import FeatureHasher
from sklearn.model_selection import GroupKFold

import mobility_data as source
import field_values as field_value
import field_recovery as recovery
import nested_cv as lampp


FIELD_SPECS = {
    "target_category": {
        "prefix": "target_category=",
        "strongest_non_llm": "tfidf",
    },
    "action_type": {
        "prefix": "action_type=",
        "strongest_non_llm": "structured_hash",
    },
}
POSTERIOR_VARIANTS = (
    "prior",
    "strongest_non_llm",
    "generic_qwen",
    "joint_qwen",
    "permuted_qwen",
)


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
        / "lampp_partial_observability_v1_frozen.json",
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
        "--extra-posterior",
        action="append",
        default=[],
        metavar="VARIANT=ARTIFACT_KEY",
        help=(
            "Add a post-formal posterior stored as FIELD__ARTIFACT_KEY in the "
            "recovery-probability artifact. Frozen primary gates are unchanged."
        ),
    )
    parser.add_argument(
        "--extra-recovery-probabilities",
        type=Path,
        default=None,
        help=(
            "Separate post-formal probability artifact used only by "
            "--extra-posterior. The frozen primary artifact remains unchanged."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "lampp_partial_observability_v1",
    )
    parser.add_argument("--smoke-fold", type=int, default=None)
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def parse_posterior_specs(values: Sequence[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected VARIANT=ARTIFACT_KEY: {value}")
        variant, source_name = (part.strip() for part in value.split("=", 1))
        for label, token in (("variant", variant), ("artifact key", source_name)):
            if not token or not token.replace("_", "").isalnum():
                raise ValueError(f"Invalid {label}: {token!r}")
        if variant in POSTERIOR_VARIANTS or variant in parsed:
            raise ValueError(f"Duplicate posterior variant: {variant}")
        parsed[variant] = source_name
    return parsed


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def normalise_probability(values: np.ndarray) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 2 or not np.isfinite(result).all():
        raise ValueError("Posterior matrix is not finite and two-dimensional")
    result = np.clip(result, 1e-7, 1.0)
    result /= result.sum(axis=1, keepdims=True)
    return result.astype(np.float32)


def class_hash_deltas(
    classes: Sequence[str],
    prefix: str,
    dimensions: int,
) -> np.ndarray:
    hasher = FeatureHasher(
        n_features=dimensions,
        input_type="dict",
        alternate_sign=True,
    )
    rows = [{f"{prefix}{value}": 1.0} for value in classes]
    return hasher.transform(rows).toarray().astype(np.float32)


def action_state_parameters(
    model: lampp.LamppModel,
    base_matrix: np.ndarray,
    class_deltas: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if model.mode != "learned":
        raise ValueError("Partial observability requires learned LAMPP")
    device = model.action_alpha_weights.device
    base = torch.as_tensor(base_matrix, dtype=torch.float32, device=device)
    deltas = torch.as_tensor(class_deltas, dtype=torch.float32, device=device)
    alpha_base = model.action_alpha_bias + base @ model.action_alpha_weights
    alpha_delta = deltas @ model.action_alpha_weights
    alpha = torch.nn.functional.softplus(
        alpha_base[:, None] + alpha_delta[None, :]
    ) + 1e-6
    mu_base = model.action_mu_bias + base @ model.action_mu_weights
    mu_delta = deltas @ model.action_mu_weights
    mu = mu_base[:, None] + mu_delta[None, :]
    sigma = torch.nn.functional.softplus(model.action_sigma_raw) + 0.05
    return alpha, mu, sigma


def routine_terms(
    model: lampp.LamppModel,
    batch: lampp.Batch,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    sigma_r = torch.nn.functional.softplus(model.routine_sigma_raw) + 0.05
    mu_r = model.routine_mu_bias + batch.time_features @ model.routine_mu_weights
    z = (torch.log(batch.durations) - mu_r) / sigma_r
    log_survival = torch.special.log_ndtr(-z)
    log_pdf = model.lognormal_log_pdf(batch.durations, mu_r, sigma_r)
    log_routine_hazard = log_pdf - log_survival
    nll = -log_survival

    event_intervals = torch.nonzero(batch.event_mask, as_tuple=False).flatten()
    if not len(event_intervals):
        return nll, event_intervals, torch.empty(
            0, dtype=batch.durations.dtype, device=batch.durations.device
        )
    candidate_scores = batch.candidate_features @ model.mark_weights
    maxima = torch.full(
        (len(batch.durations),),
        -torch.inf,
        dtype=batch.durations.dtype,
        device=batch.durations.device,
    )
    maxima.scatter_reduce_(
        0,
        batch.candidate_interval,
        candidate_scores,
        reduce="amax",
        include_self=True,
    )
    exp_scores = torch.exp(
        candidate_scores - maxima[batch.candidate_interval]
    )
    denominators = torch.zeros_like(maxima)
    denominators.scatter_add_(
        0, batch.candidate_interval, exp_scores
    )
    log_denominator = maxima + torch.log(
        torch.clamp(denominators, min=1e-30)
    )
    log_mark = (
        candidate_scores[batch.observed_candidate_rows]
        - log_denominator[event_intervals]
    )
    routine_marked = torch.exp(
        log_routine_hazard[event_intervals] + log_mark
    )
    return nll, event_intervals, routine_marked


def marginal_interval_nll(
    model: lampp.LamppModel,
    batch: lampp.Batch,
    probabilities: torch.Tensor,
    alpha: torch.Tensor,
    mu: torch.Tensor,
    sigma: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if probabilities.shape != alpha.shape or alpha.shape != mu.shape:
        raise ValueError("Posterior and latent-state parameter shapes differ")
    nll, event_intervals, routine_marked = routine_terms(model, batch)
    action_integral = torch.zeros_like(batch.durations)
    action_marked = torch.zeros_like(batch.durations)

    if len(batch.integral_action):
        component = batch.integral_action
        pair_probability = probabilities[component]
        pair_alpha = alpha[component]
        pair_mu = mu[component]
        upper_cdf = model.lognormal_cdf(
            batch.integral_upper[:, None], pair_mu, sigma
        )
        lower_cdf = model.lognormal_cdf(
            batch.integral_lower[:, None], pair_mu, sigma
        )
        pair_integral = torch.sum(
            pair_probability
            * pair_alpha
            * torch.clamp(upper_cdf - lower_cdf, min=0.0),
            dim=1,
        )
        action_integral.scatter_add_(
            0, batch.integral_interval, pair_integral
        )

    if len(batch.marked_action):
        component = batch.marked_action
        marked_density = torch.exp(
            model.lognormal_log_pdf(
                batch.marked_delay[:, None], mu[component], sigma
            )
        )
        marked_mass = torch.sum(
            probabilities[component] * alpha[component] * marked_density,
            dim=1,
        )
        action_marked.scatter_add_(
            0, batch.marked_interval, marked_mass
        )

    nll = nll + action_integral
    if len(event_intervals):
        total_marked = routine_marked + action_marked[event_intervals]
        nll[event_intervals] = nll[event_intervals] - torch.log(
            torch.clamp(total_marked, min=1e-30)
        )
    attribution = torch.zeros_like(batch.durations)
    if len(event_intervals):
        event_action = action_marked[event_intervals]
        attribution[event_intervals] = event_action / torch.clamp(
            routine_marked + event_action, min=1e-30
        )
    return nll, attribution


def summarise_values(
    batch: lampp.Batch,
    interval_nll: torch.Tensor,
    attribution: torch.Tensor,
) -> tuple[float, dict[str, float], float]:
    values = interval_nll.detach().cpu().numpy()
    users: dict[str, list[float]] = defaultdict(list)
    for user_id, value in zip(batch.user_ids.tolist(), values.tolist()):
        users[str(user_id)].append(float(value))
    per_user = {
        user_id: float(np.mean(user_values))
        for user_id, user_values in users.items()
    }
    return (
        float(np.mean(list(per_user.values()))),
        per_user,
        float(attribution.detach().mean().cpu()),
    )


def score_marginal(
    model: lampp.LamppModel,
    batch: lampp.Batch,
    probability: np.ndarray,
    parameters: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> tuple[float, dict[str, float], float, np.ndarray]:
    device = batch.durations.device
    posterior = torch.as_tensor(
        probability, dtype=torch.float32, device=device
    )
    with torch.no_grad():
        interval_nll, attribution = marginal_interval_nll(
            model, batch, posterior, *parameters
        )
    score, per_user, attribution_mean = summarise_values(
        batch, interval_nll, attribution
    )
    return (
        score,
        per_user,
        attribution_mean,
        interval_nll.detach().cpu().numpy(),
    )


def validate_frozen_inputs(
    args: argparse.Namespace,
    protocol: dict[str, Any],
) -> None:
    inputs = {
        "task3_csv": args.input,
        "user_manifest": args.manifest,
        "lampp_config": args.lampp_config,
        "lampp_reference_results": args.reference_results,
        "field_value_results": args.field_value_results,
        "recovery_results": args.recovery_results,
        "recovery_probabilities": args.recovery_probabilities,
    }
    for key, path in inputs.items():
        observed = source.sha256_path(path)
        expected = protocol["frozen_inputs_sha256"][key]
        if observed.lower() != expected.lower():
            raise ValueError(
                f"Frozen input changed for {key}: {observed} != {expected}"
            )


def self_check() -> None:
    device = torch.device("cpu")
    base = np.asarray([[0.2, -0.1], [-0.3, 0.4]], dtype=np.float32)
    deltas = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    labels = np.asarray([0, 1], dtype=np.int64)
    full = base + deltas[labels]
    batch = lampp.Batch(
        user_ids=np.asarray(["u", "u"], dtype=object),
        event_mask=torch.as_tensor([True, False]),
        time_features=torch.zeros((2, 2)),
        durations=torch.as_tensor([2.0, 3.0]),
        candidate_features=torch.as_tensor(
            [[1.0, 0.0], [0.0, 1.0]]
        ),
        candidate_interval=torch.as_tensor([0, 0]),
        observed_candidate_rows=torch.as_tensor([0]),
        action_features=torch.as_tensor(full),
        integral_interval=torch.as_tensor([0, 1]),
        integral_action=torch.as_tensor([0, 1]),
        integral_lower=torch.as_tensor([0.0, 1.0]),
        integral_upper=torch.as_tensor([2.0, 3.0]),
        marked_interval=torch.as_tensor([0]),
        marked_action=torch.as_tensor([0]),
        marked_delay=torch.as_tensor([2.0]),
        user_weights=torch.as_tensor([0.5, 0.5]),
    )
    model = lampp.LamppModel(
        2, 2, 2, 2.0, 0.8, mode="learned"
    ).to(device)
    with torch.no_grad():
        model.action_alpha_weights.copy_(torch.as_tensor([0.7, -0.4]))
        model.action_mu_weights.copy_(torch.as_tensor([-0.2, 0.5]))
        direct, _ = model.interval_nll(batch)
        parameters = action_state_parameters(model, base, deltas)
        one_hot = torch.nn.functional.one_hot(
            torch.as_tensor(labels), num_classes=2
        ).to(torch.float32)
        marginal, attribution = marginal_interval_nll(
            model, batch, one_hot, *parameters
        )
    error = float(torch.max(torch.abs(direct - marginal)))
    assert error < 1e-6
    assert torch.isfinite(marginal).all()
    assert torch.all((attribution >= 0.0) & (attribution <= 1.0))
    probability = normalise_probability(
        np.asarray([[0.2, 0.8], [0.0, 2.0]])
    )
    assert np.allclose(probability.sum(axis=1), 1.0)
    assert parse_posterior_specs(["jina_v3=jina_v3"]) == {
        "jina_v3": "jina_v3"
    }
    print(json.dumps({"status": "passed", "one_hot_max_error": error}))


def run(args: argparse.Namespace) -> dict[str, Any]:
    config = read_json(args.lampp_config)
    protocol = read_json(args.protocol)
    reference = read_json(args.reference_results)
    field_results = read_json(args.field_value_results)
    recovery_results = read_json(args.recovery_results)
    validate_frozen_inputs(args, protocol)

    if field_results["confirmatory_payloads_parsed"] != 0:
        raise ValueError("Field-value artifact touched confirmatory payloads")
    if recovery_results["confirmatory_payloads_parsed"] != 0:
        raise ValueError("Recovery artifact touched confirmatory payloads")
    for field in FIELD_SPECS:
        if not field_results["field_value_gates"][field]["passed"]:
            raise ValueError(f"Field is not eligible: {field}")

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
    users = np.asarray(sorted({item.user_id for item in intervals}))
    component_users = np.asarray([item.user_id for item in components])
    if len(users) != 781 or len(components) != 43_569:
        raise ValueError("Frozen open support changed")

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
    if any(fold < 0 or fold >= len(splits) for fold in fold_ids):
        raise ValueError("--smoke-fold is out of range")

    extra_posteriors = parse_posterior_specs(args.extra_posterior)
    if extra_posteriors and args.extra_recovery_probabilities is None:
        raise ValueError(
            "--extra-recovery-probabilities is required with --extra-posterior"
        )
    posterior_variants = (*POSTERIOR_VARIANTS, *extra_posteriors)
    probability_artifact = np.load(
        args.recovery_probabilities, allow_pickle=False
    )
    if not np.array_equal(
        probability_artifact["component_users"].astype(str),
        component_users.astype(str),
    ):
        raise ValueError("Recovery component order does not match LAMPP")
    extra_probability_artifact = (
        np.load(args.extra_recovery_probabilities, allow_pickle=False)
        if args.extra_recovery_probabilities is not None
        else None
    )
    if extra_probability_artifact is not None and not np.array_equal(
        extra_probability_artifact["component_users"].astype(str),
        component_users.astype(str),
    ):
        raise ValueError("Extra recovery component order does not match LAMPP")

    dimensions = int(config["action_hash_features"])
    full_matrix = lampp.hashed_action_matrix(components, dimensions)
    field_data: dict[str, dict[str, Any]] = {}
    for field, spec in FIELD_SPECS.items():
        removed_components = field_value.without_field(components, field)
        base_matrix = lampp.hashed_action_matrix(
            removed_components, dimensions
        )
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
            raise ValueError(f"Class mapping changed for {field}")
        if extra_probability_artifact is not None:
            extra_classes = extra_probability_artifact[
                f"{field}__classes"
            ].astype(str).tolist()
            extra_labels = extra_probability_artifact[
                f"{field}__labels"
            ].astype(np.int64)
            if classes != extra_classes or not np.array_equal(
                labels, extra_labels
            ):
                raise ValueError(f"Extra class mapping changed for {field}")
        deltas = class_hash_deltas(
            classes, str(spec["prefix"]), dimensions
        )
        reconstruction = base_matrix + deltas[labels]
        reconstruction_error = float(
            np.max(np.abs(reconstruction - full_matrix))
        )
        if reconstruction_error > 1e-6:
            raise AssertionError(
                f"Hashed state reconstruction failed for {field}"
            )
        source_variants = {
            "prior": "prior",
            "strongest_non_llm": str(spec["strongest_non_llm"]),
            "generic_qwen": "generic_qwen",
            "joint_qwen": "joint_qwen",
            "permuted_qwen": "permuted_qwen",
        }
        posteriors = {
            variant: normalise_probability(
                probability_artifact[f"{field}__{source_name}"]
            )
            for variant, source_name in source_variants.items()
        }
        if extra_probability_artifact is not None:
            posteriors.update(
                {
                    variant: normalise_probability(
                        extra_probability_artifact[f"{field}__{source_name}"]
                    )
                    for variant, source_name in extra_posteriors.items()
                }
            )
        field_data[field] = {
            "components": removed_components,
            "base_matrix": base_matrix,
            "labels": labels,
            "classes": classes,
            "deltas": deltas,
            "posteriors": posteriors,
            "strongest_non_llm_source": spec["strongest_non_llm"],
            "reconstruction_error": reconstruction_error,
        }

    variants = (
        "full_information",
        "missing_field",
        *posterior_variants,
    )
    per_user: dict[str, dict[str, dict[str, float]]] = {
        field: {variant: {} for variant in variants}
        for field in FIELD_SPECS
    }
    folds: list[dict[str, Any]] = []
    maximum_one_hot_error = 0.0
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for fold in fold_ids:
        train_index, test_index = splits[fold]
        train_users_array = users[train_index]
        train_users = set(train_users_array.tolist())
        test_users = set(users[test_index].tolist())
        test_component_mask = np.isin(
            component_users, list(test_users)
        )
        expected_test_actions = int(test_component_mask.sum())

        for field in FIELD_SPECS:
            recovery_fold = next(
                item
                for item in recovery_results["fields"][field]["folds"]
                if int(item["fold"]) == fold
            )
            if int(recovery_fold["test_actions"]) != expected_test_actions:
                raise ValueError(
                    f"Recovery/LAMPP fold mismatch for {field}, fold {fold}"
                )

        l2, epochs, reference_score = (
            field_value.full_reference_hyperparameters(reference, fold)
        )
        train_batch = lampp.build_batch(
            intervals,
            train_users,
            train_users,
            place_counts,
            full_matrix,
            components,
            device,
        )
        full_test_batch = lampp.build_batch(
            intervals,
            test_users,
            train_users,
            place_counts,
            full_matrix,
            components,
            device,
        )
        model = lampp.fit_for_epochs(
            train_batch,
            "learned",
            l2,
            epochs,
            config,
            seed + fold,
        )
        full_score, full_users, full_attribution = lampp.user_mean_nll(
            model, full_test_batch
        )
        full_values, _ = model.interval_nll(full_test_batch)
        fold_record: dict[str, Any] = {
            "fold": fold,
            "train_users": len(train_users),
            "test_users": len(test_users),
            "test_actions": expected_test_actions,
            "full_model": {
                "selected_l2": l2,
                "selected_epochs": epochs,
                "score": full_score,
                "reference_score": reference_score,
                "reproduction_absolute_error": abs(
                    full_score - reference_score
                ),
                "attribution_mean": float(
                    np.asarray(full_attribution).mean()
                ),
            },
            "fields": {},
        }

        for field, data in field_data.items():
            missing_batch = lampp.build_batch(
                intervals,
                test_users,
                train_users,
                place_counts,
                data["base_matrix"],
                data["components"],
                device,
            )
            missing_score, missing_users, missing_attribution = (
                lampp.user_mean_nll(model, missing_batch)
            )
            parameters = action_state_parameters(
                model, data["base_matrix"], data["deltas"]
            )
            one_hot = np.eye(
                len(data["classes"]), dtype=np.float32
            )[data["labels"]]
            (
                one_hot_score,
                _,
                _,
                one_hot_values,
            ) = score_marginal(
                model, missing_batch, one_hot, parameters
            )
            fold_one_hot_error = float(
                np.max(
                    np.abs(
                        one_hot_values
                        - full_values.detach().cpu().numpy()
                    )
                )
            )
            maximum_one_hot_error = max(
                maximum_one_hot_error, fold_one_hot_error
            )
            if fold_one_hot_error > 2e-5:
                raise AssertionError(
                    f"One-hot marginalisation failed for {field}, fold {fold}"
                )

            field_record: dict[str, Any] = {
                "full_information": {
                    "score": full_score,
                    "attribution_mean": float(
                        np.asarray(full_attribution).mean()
                    ),
                },
                "missing_field": {
                    "score": missing_score,
                    "minus_full": missing_score - full_score,
                    "attribution_mean": float(
                        np.asarray(missing_attribution).mean()
                    ),
                },
                "one_hot_reproduction": {
                    "score": one_hot_score,
                    "maximum_interval_nll_error": fold_one_hot_error,
                },
                "posterior_variants": {},
            }
            per_user[field]["full_information"].update(full_users)
            per_user[field]["missing_field"].update(missing_users)
            denominator = missing_score - full_score

            for variant in posterior_variants:
                score, users_variant, attribution, _ = score_marginal(
                    model,
                    missing_batch,
                    data["posteriors"][variant],
                    parameters,
                )
                per_user[field][variant].update(users_variant)
                recovery_fraction = (
                    (missing_score - score) / denominator
                    if abs(denominator) > 1e-12
                    else None
                )
                field_record["posterior_variants"][variant] = {
                    "score": score,
                    "minus_missing": score - missing_score,
                    "minus_full": score - full_score,
                    "gap_recovery_fraction": recovery_fraction,
                    "attribution_mean": attribution,
                }
            fold_record["fields"][field] = field_record
            print(
                f"fold={fold} field={field} full={full_score:.6f} "
                f"missing={missing_score:.6f} "
                f"generic={field_record['posterior_variants']['generic_qwen']['score']:.6f} "
                f"strong={field_record['posterior_variants']['strongest_non_llm']['score']:.6f}",
                flush=True,
            )

        folds.append(fold_record)
        checkpoint = {
            "status": "running",
            "engineering_smoke": args.smoke_fold is not None,
            "confirmatory_payloads_parsed": 0,
            "folds": folds,
            "maximum_one_hot_interval_nll_error": maximum_one_hot_error,
        }
        (args.output_dir / "checkpoint.json").write_text(
            json.dumps(checkpoint, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    field_outputs: dict[str, Any] = {}
    for field_index, (field, data) in enumerate(field_data.items()):
        aggregate = {
            variant: float(np.mean(list(per_user[field][variant].values())))
            for variant in variants
        }
        denominator = (
            aggregate["missing_field"] - aggregate["full_information"]
        )
        comparisons = {
            variant: lampp.paired_bootstrap(
                per_user[field]["missing_field"],
                per_user[field][variant],
                int(protocol["inference"]["bootstrap_replicates"]),
                seed + 1000 * (field_index + 1) + 10 * variant_index,
            )
            for variant_index, variant in enumerate(variants)
            if variant != "missing_field"
        }
        gap_recovery = {
            variant: (
                (aggregate["missing_field"] - aggregate[variant])
                / denominator
                if abs(denominator) > 1e-12
                else None
            )
            for variant in posterior_variants
        }
        favourable = {
            variant: int(
                sum(
                    fold["fields"][field]["posterior_variants"][variant][
                        "minus_missing"
                    ]
                    < 0.0
                    for fold in folds
                )
            )
            for variant in posterior_variants
        }
        required = int(
            protocol["primary_success_gate"][
                "required_favourable_outer_folds"
            ]
        )
        primary_gates = {
            llm_variant: {
                "comparison": f"{llm_variant}_minus_missing_field",
                "ci_upper_less_than_zero": (
                    comparisons[llm_variant]["ci_upper"] < 0.0
                ),
                "favourable_outer_folds": favourable[llm_variant],
                "passed": (
                    args.smoke_fold is None
                    and comparisons[llm_variant]["ci_upper"] < 0.0
                    and favourable[llm_variant] >= required
                ),
            }
            for llm_variant in ("generic_qwen", "joint_qwen")
        }
        specificity_comparisons = {
            llm_variant: lampp.paired_bootstrap(
                per_user[field]["strongest_non_llm"],
                per_user[field][llm_variant],
                int(protocol["inference"]["bootstrap_replicates"]),
                seed + 5000 + 100 * field_index + index,
            )
            for index, llm_variant in enumerate(
                ("generic_qwen", "joint_qwen")
            )
        }
        specificity_folds = {
            llm_variant: int(
                sum(
                    fold["fields"][field]["posterior_variants"][llm_variant][
                        "score"
                    ]
                    < fold["fields"][field]["posterior_variants"][
                        "strongest_non_llm"
                    ]["score"]
                    for fold in folds
                )
            )
            for llm_variant in ("generic_qwen", "joint_qwen")
        }
        specificity_gates = {
            llm_variant: {
                "comparison": (
                    f"{llm_variant}_minus_"
                    f"{data['strongest_non_llm_source']}"
                ),
                "ci_upper_less_than_zero": (
                    specificity_comparisons[llm_variant]["ci_upper"] < 0.0
                ),
                "favourable_outer_folds": specificity_folds[llm_variant],
                "passed": (
                    args.smoke_fold is None
                    and specificity_comparisons[llm_variant]["ci_upper"] < 0.0
                    and specificity_folds[llm_variant] >= required
                ),
            }
            for llm_variant in ("generic_qwen", "joint_qwen")
        }
        # Post-formal diagnostic only: these comparisons distinguish semantic
        # recovery from gains obtainable by marginalising an uninformative
        # class distribution. They do not alter either frozen success gate.
        diagnostic_control_comparisons = {
            llm_variant: {
                control: lampp.paired_bootstrap(
                    per_user[field][control],
                    per_user[field][llm_variant],
                    int(protocol["inference"]["bootstrap_replicates"]),
                    seed
                    + 7000
                    + 100 * field_index
                    + 10 * llm_index
                    + control_index,
                )
                for control_index, control in enumerate(
                    ("prior", "permuted_qwen")
                )
            }
            for llm_index, llm_variant in enumerate(
                ("generic_qwen", "joint_qwen")
            )
        }
        extra_posterior_comparisons = {
            variant: {
                "minus_strongest_non_llm": lampp.paired_bootstrap(
                    per_user[field]["strongest_non_llm"],
                    per_user[field][variant],
                    int(protocol["inference"]["bootstrap_replicates"]),
                    seed + 9000 + 100 * field_index + 10 * index,
                ),
                "minus_generic_qwen": lampp.paired_bootstrap(
                    per_user[field]["generic_qwen"],
                    per_user[field][variant],
                    int(protocol["inference"]["bootstrap_replicates"]),
                    seed + 9500 + 100 * field_index + 10 * index,
                ),
            }
            for index, variant in enumerate(extra_posteriors)
        }
        field_outputs[field] = {
            "classes": data["classes"],
            "strongest_non_llm_source": data["strongest_non_llm_source"],
            "hashed_reconstruction_max_error": data[
                "reconstruction_error"
            ],
            "aggregate_mean_user_joint_nll": aggregate,
            "gap_recovery_fraction": gap_recovery,
            "comparisons_minus_missing_field": comparisons,
            "favourable_outer_folds_vs_missing": favourable,
            "primary_robustness_gates": primary_gates,
            "comparisons_minus_strongest_non_llm": (
                specificity_comparisons
            ),
            "llm_specificity_gates": specificity_gates,
            "post_formal_diagnostic_control_comparisons": (
                diagnostic_control_comparisons
            ),
            "post_formal_extra_posterior_comparisons": (
                extra_posterior_comparisons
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
        "action_components": len(components),
        "post_formal_extra_posteriors": extra_posteriors,
        "folds": folds,
        "fields": field_outputs,
        "maximum_one_hot_interval_nll_error": maximum_one_hot_error,
        "input_sha256": source.sha256_path(args.input),
        "manifest_sha256": source.sha256_path(args.manifest),
        "lampp_config_sha256": source.sha256_path(args.lampp_config),
        "protocol_sha256": source.sha256_path(args.protocol),
        "reference_results_sha256": source.sha256_path(
            args.reference_results
        ),
        "recovery_results_sha256": source.sha256_path(
            args.recovery_results
        ),
        "recovery_probabilities_sha256": source.sha256_path(
            args.recovery_probabilities
        ),
        "extra_recovery_probabilities_sha256": (
            source.sha256_path(args.extra_recovery_probabilities)
            if args.extra_recovery_probabilities is not None
            else None
        ),
    }
    filename = (
        f"smoke_fold_{args.smoke_fold}.json"
        if args.smoke_fold is not None
        else "formal_results.json"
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
    result = run(args)
    print(
        json.dumps(
            {
                "status": result["status"],
                "engineering_smoke": result["engineering_smoke"],
                "fields": {
                    field: {
                        "aggregate": values[
                            "aggregate_mean_user_joint_nll"
                        ],
                        "gap_recovery": values[
                            "gap_recovery_fraction"
                        ],
                        "primary_gates": values[
                            "primary_robustness_gates"
                        ],
                        "specificity_gates": values[
                            "llm_specificity_gates"
                        ],
                    }
                    for field, values in result["fields"].items()
                },
                "maximum_one_hot_interval_nll_error": result[
                    "maximum_one_hot_interval_nll_error"
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
