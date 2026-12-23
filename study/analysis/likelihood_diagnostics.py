"""Out-of-fold calibration, horizon, mark, conflict, and heterogeneity diagnostics."""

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
from scipy.stats import norm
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
        / "lampp_v1_diagnostics"
        / "diagnostics.json",
    )
    return parser.parse_args()


def lognormal_pdf(value: np.ndarray, mu: np.ndarray, sigma: float) -> np.ndarray:
    safe = np.maximum(value, 1e-9)
    z = (np.log(safe) - mu) / sigma
    return np.exp(-0.5 * z * z) / (
        safe * sigma * math.sqrt(2.0 * math.pi)
    )


def cumulative_hazard(value: float, mu: float, sigma: float) -> float:
    if value <= 0.0:
        return 0.0
    return float(-norm.logsf((math.log(value) - mu) / sigma))


def lognormal_cdf(value: np.ndarray, mu: np.ndarray, sigma: float) -> np.ndarray:
    safe = np.maximum(value, 1e-9)
    result = norm.cdf((np.log(safe) - mu) / sigma)
    return np.where(value <= 0.0, 0.0, result)


def parameter_arrays(
    model: lampp.LamppModel, batch: lampp.Batch
) -> dict[str, Any]:
    model.eval()
    with torch.no_grad():
        sigma_r = float(
            (torch.nn.functional.softplus(model.routine_sigma_raw) + 0.05)
            .cpu()
            .item()
        )
        mu_r = (
            model.routine_mu_bias
            + batch.time_features @ model.routine_mu_weights
        ).cpu().numpy()
        mark_weights = model.mark_weights.detach().cpu().numpy()
        output: dict[str, Any] = {
            "routine_mu": mu_r,
            "routine_sigma": sigma_r,
            "mark_weights": mark_weights,
        }
        if model.mode == "learned":
            alpha, action_mu, action_sigma = model.action_parameters(
                batch.action_features
            )
            output.update(
                {
                    "action_alpha": alpha.cpu().numpy(),
                    "action_mu": action_mu.cpu().numpy(),
                    "action_sigma": float(action_sigma.cpu().item()),
                }
            )
    return output


def paired_bootstrap(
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


def mean_by_user(values: dict[str, list[float]]) -> dict[str, float]:
    return {
        user: float(np.mean(user_values))
        for user, user_values in values.items()
        if user_values
    }


def fold_diagnostics(
    selected_intervals: Sequence[lampp.RiskInterval],
    components: Sequence[lampp.ActionComponent],
    batch: lampp.Batch,
    routine_model: lampp.LamppModel,
    learned_model: lampp.LamppModel,
    horizons: Sequence[float],
    action_cdf=lognormal_cdf,
    action_pdf=lognormal_pdf,
) -> dict[str, Any]:
    routine_parameters = parameter_arrays(routine_model, batch)
    learned_parameters = parameter_arrays(learned_model, batch)
    with torch.no_grad():
        routine_nll, _ = routine_model.interval_nll(batch)
        learned_nll, learned_attribution = learned_model.interval_nll(batch)
    routine_nll_np = routine_nll.cpu().numpy()
    learned_nll_np = learned_nll.cpu().numpy()
    attribution_np = learned_attribution.cpu().numpy()

    brier_values: dict[str, dict[float, dict[str, list[float]]]] = {
        mode: {
            float(horizon): defaultdict(list) for horizon in horizons
        }
        for mode in ("routine", "learned")
    }
    predicted_values: dict[str, dict[float, list[float]]] = {
        mode: {float(h): [] for h in horizons}
        for mode in ("routine", "learned")
    }
    observed_values: dict[float, list[float]] = {
        float(h): [] for h in horizons
    }
    mark_metrics: dict[str, dict[str, list[float]]] = {
        mode: {
            "top1": defaultdict(list),
            "mrr": defaultdict(list),
            "correct_probability": defaultdict(list),
        }
        for mode in ("routine", "learned")
    }
    event_conflicts: list[float] = []
    event_nll_differences: list[float] = []
    event_attributions: list[float] = []
    event_users: list[str] = []
    candidate_cursor = 0

    for interval_index, interval in enumerate(selected_intervals):
        mu_routine = float(routine_parameters["routine_mu"][interval_index])
        sigma_routine = float(routine_parameters["routine_sigma"])
        mu_learned = float(learned_parameters["routine_mu"][interval_index])
        sigma_learned = float(learned_parameters["routine_sigma"])
        landmark_times = [interval.start]
        landmark_times.extend(
            sorted(
                {
                    components[action_id].time
                    for action_id in interval.active_action_ids
                    if interval.start < components[action_id].time < interval.end
                }
            )
        )

        for landmark in landmark_times:
            elapsed = (landmark - interval.start).total_seconds() / 3600.0
            remaining = (interval.end - landmark).total_seconds() / 3600.0
            known_ids = [
                action_id
                for action_id in interval.active_action_ids
                if components[action_id].time <= landmark
            ]
            for horizon_value in horizons:
                horizon = float(horizon_value)
                if interval.has_event:
                    outcome = float(remaining <= horizon)
                    known = True
                else:
                    outcome = 0.0
                    known = remaining >= horizon
                if not known:
                    continue
                routine_increment = cumulative_hazard(
                    elapsed + horizon, mu_routine, sigma_routine
                ) - cumulative_hazard(
                    elapsed, mu_routine, sigma_routine
                )
                learned_increment = cumulative_hazard(
                    elapsed + horizon, mu_learned, sigma_learned
                ) - cumulative_hazard(
                    elapsed, mu_learned, sigma_learned
                )
                if known_ids:
                    action_ids = np.asarray(known_ids, dtype=np.int64)
                    delays = np.asarray(
                        [
                            (
                                landmark - components[action_id].time
                            ).total_seconds()
                            / 3600.0
                            for action_id in known_ids
                        ],
                        dtype=np.float64,
                    )
                    action_integral = learned_parameters["action_alpha"][
                        action_ids
                    ] * (
                        action_cdf(
                            delays + horizon,
                            learned_parameters["action_mu"][action_ids],
                            learned_parameters["action_sigma"],
                        )
                        - action_cdf(
                            delays,
                            learned_parameters["action_mu"][action_ids],
                            learned_parameters["action_sigma"],
                        )
                    )
                    learned_increment += float(np.sum(action_integral))
                probabilities = {
                    "routine": 1.0 - math.exp(-routine_increment),
                    "learned": 1.0 - math.exp(-learned_increment),
                }
                for mode, probability in probabilities.items():
                    brier_values[mode][horizon][interval.user_id].append(
                        (probability - outcome) ** 2
                    )
                    predicted_values[mode][horizon].append(probability)
                observed_values[horizon].append(outcome)

        if not interval.has_event:
            continue
        candidate_count = len(interval.candidates)
        rows = batch.candidate_features[
            candidate_cursor : candidate_cursor + candidate_count
        ].cpu().numpy()
        candidate_cursor += candidate_count
        observed_index = next(
            index
            for index, candidate in enumerate(interval.candidates)
            if candidate.observed
        )
        event_probabilities: dict[str, np.ndarray] = {}
        for mode, model_parameters, model in (
            ("routine", routine_parameters, routine_model),
            ("learned", learned_parameters, learned_model),
        ):
            scores = rows @ model_parameters["mark_weights"]
            scores = scores - np.max(scores)
            routine_marks = np.exp(scores)
            routine_marks /= np.sum(routine_marks)
            duration = interval.duration_hours
            mu = float(model_parameters["routine_mu"][interval_index])
            sigma = float(model_parameters["routine_sigma"])
            z = (math.log(duration) - mu) / sigma
            routine_hazard = math.exp(
                -math.log(duration)
                - math.log(sigma)
                - 0.5 * math.log(2.0 * math.pi)
                - 0.5 * z * z
                - norm.logsf(z)
            )
            intensities = routine_hazard * routine_marks
            if mode == "learned" and interval.active_action_ids:
                ids = np.asarray(interval.active_action_ids, dtype=np.int64)
                delays = np.asarray(
                    interval.action_upper_hours, dtype=np.float64
                )
                densities = model_parameters["action_alpha"][ids] * action_pdf(
                    delays,
                    model_parameters["action_mu"][ids],
                    model_parameters["action_sigma"],
                )
                candidate_index = {
                    candidate.poi: index
                    for index, candidate in enumerate(interval.candidates)
                }
                for action_id, density in zip(ids.tolist(), densities.tolist()):
                    intensities[
                        candidate_index[components[action_id].target]
                    ] += density
            probabilities = intensities / np.sum(intensities)
            event_probabilities[mode] = probabilities
            correct = float(probabilities[observed_index])
            rank = 1 + int(np.sum(probabilities > correct))
            mark_metrics[mode]["top1"][interval.user_id].append(
                float(rank == 1)
            )
            mark_metrics[mode]["mrr"][interval.user_id].append(1.0 / rank)
            mark_metrics[mode]["correct_probability"][
                interval.user_id
            ].append(correct)

        conflict = 0.5 * float(
            np.sum(
                np.abs(
                    event_probabilities["learned"]
                    - event_probabilities["routine"]
                )
            )
        )
        event_conflicts.append(conflict)
        event_nll_differences.append(
            float(learned_nll_np[interval_index] - routine_nll_np[interval_index])
        )
        event_attributions.append(float(attribution_np[interval_index]))
        event_users.append(interval.user_id)

    if candidate_cursor != len(batch.candidate_features):
        raise AssertionError("Candidate rows were not consumed exactly once")
    return {
        "brier_values": brier_values,
        "predicted_values": predicted_values,
        "observed_values": observed_values,
        "mark_metrics": mark_metrics,
        "event_conflicts": event_conflicts,
        "event_nll_differences": event_nll_differences,
        "event_attributions": event_attributions,
        "event_users": event_users,
    }


def main() -> None:
    args = parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    primary = json.loads(args.primary_results.read_text(encoding="utf-8"))
    seed = int(config["seed"])
    horizons = [float(value) for value in config["report_horizons_hours"]]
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

    all_brier: dict[str, dict[float, dict[str, list[float]]]] = {
        mode: {h: defaultdict(list) for h in horizons}
        for mode in ("routine", "learned")
    }
    all_mark: dict[str, dict[str, dict[str, list[float]]]] = {
        mode: {
            metric: defaultdict(list)
            for metric in ("top1", "mrr", "correct_probability")
        }
        for mode in ("routine", "learned")
    }
    calibration_predictions = {
        mode: {h: [] for h in horizons}
        for mode in ("routine", "learned")
    }
    calibration_outcomes = {h: [] for h in horizons}
    conflicts: list[float] = []
    nll_differences: list[float] = []
    attributions: list[float] = []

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
        models = {}
        for mode in ("routine", "learned"):
            settings = primary["folds"][fold][mode]
            models[mode] = lampp.fit_for_epochs(
                train_batch,
                mode,
                float(settings["selected_l2"]),
                int(settings["selected_epochs"]),
                config,
                seed + fold,
            )
        selected_intervals = [
            interval for interval in intervals if interval.user_id in test_users
        ]
        result = fold_diagnostics(
            selected_intervals,
            components,
            test_batch,
            models["routine"],
            models["learned"],
            horizons,
        )
        for mode in ("routine", "learned"):
            for horizon in horizons:
                for user, values in result["brier_values"][mode][horizon].items():
                    all_brier[mode][horizon][user].extend(values)
                calibration_predictions[mode][horizon].extend(
                    result["predicted_values"][mode][horizon]
                )
            for metric in all_mark[mode]:
                for user, values in result["mark_metrics"][mode][metric].items():
                    all_mark[mode][metric][user].extend(values)
        for horizon in horizons:
            calibration_outcomes[horizon].extend(
                result["observed_values"][horizon]
            )
        conflicts.extend(result["event_conflicts"])
        nll_differences.extend(result["event_nll_differences"])
        attributions.extend(result["event_attributions"])
        print(f"diagnostics fold={fold} complete", flush=True)

    brier_report: dict[str, Any] = {}
    for horizon in horizons:
        routine_user = mean_by_user(all_brier["routine"][horizon])
        learned_user = mean_by_user(all_brier["learned"][horizon])
        brier_report[str(horizon)] = {
            "routine_mean_user_brier": float(
                np.mean(list(routine_user.values()))
            ),
            "learned_mean_user_brier": float(
                np.mean(list(learned_user.values()))
            ),
            "learned_minus_routine": paired_bootstrap(
                learned_user,
                routine_user,
                int(config["bootstrap_replicates"]),
                seed + int(horizon),
            ),
            "routine_mean_predicted_risk": float(
                np.mean(calibration_predictions["routine"][horizon])
            ),
            "learned_mean_predicted_risk": float(
                np.mean(calibration_predictions["learned"][horizon])
            ),
            "observed_event_fraction": float(
                np.mean(calibration_outcomes[horizon])
            ),
            "known_landmarks": len(calibration_outcomes[horizon]),
        }

    mark_report: dict[str, Any] = {}
    for metric in ("top1", "mrr", "correct_probability"):
        routine_user = mean_by_user(all_mark["routine"][metric])
        learned_user = mean_by_user(all_mark["learned"][metric])
        mark_report[metric] = {
            "routine_mean_user": float(np.mean(list(routine_user.values()))),
            "learned_mean_user": float(np.mean(list(learned_user.values()))),
            "learned_minus_routine": paired_bootstrap(
                learned_user,
                routine_user,
                int(config["bootstrap_replicates"]),
                seed + len(metric),
            ),
        }

    conflict_array = np.asarray(conflicts)
    nll_array = np.asarray(nll_differences)
    attribution_array = np.asarray(attributions)
    boundaries = np.quantile(conflict_array, [0.0, 0.25, 0.5, 0.75, 1.0])
    conflict_strata = []
    for index in range(4):
        if index < 3:
            mask = (
                (conflict_array >= boundaries[index])
                & (conflict_array < boundaries[index + 1])
            )
        else:
            mask = (
                (conflict_array >= boundaries[index])
                & (conflict_array <= boundaries[index + 1])
            )
        conflict_strata.append(
            {
                "quartile": index + 1,
                "lower": float(boundaries[index]),
                "upper": float(boundaries[index + 1]),
                "events": int(np.sum(mask)),
                "mean_learned_minus_routine_nll": float(
                    np.mean(nll_array[mask])
                ),
                "mean_action_attribution": float(
                    np.mean(attribution_array[mask])
                ),
            }
        )

    output = {
        "protocol_version": config["protocol_version"],
        "horizon_definition": (
            "online landmarks at each risk start and observed in-risk action; "
            "forecasts condition on no future action arrival"
        ),
        "horizon_brier": brier_report,
        "mark_metrics": mark_report,
        "conflict_tv": {
            "mean": float(np.mean(conflict_array)),
            "median": float(np.median(conflict_array)),
            "quartile_strata": conflict_strata,
        },
        "events": len(conflict_array),
        "mean_event_action_attribution": float(np.mean(attribution_array)),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
