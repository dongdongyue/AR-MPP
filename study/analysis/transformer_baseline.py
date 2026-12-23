"""Fit and evaluate a matched Action-Transformer-MTPP baseline.

The baseline uses the same routine features, dynamic destination candidates,
action fields, user folds, right-censored intervals, and user-weighted joint
likelihood as AR-MPP. A causal observation protocol exposes only actions known
at each time. A Transformer encodes the active action sequence, but the model
does not use AR-MPP's additive action-realisation kernel.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from statistics import median
from typing import Any, Iterable, Sequence

import numpy as np
import torch
from torch import nn

import mobility_data as source
import nested_cv as lampp


def shuffled_group_splits(
    groups: np.ndarray, n_splits: int, seed: int
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Match scikit-learn 1.6 GroupKFold(shuffle=True) exactly."""
    groups = np.asarray(groups)
    unique_groups = np.unique(groups)
    if n_splits > len(unique_groups):
        raise ValueError("n_splits exceeds the number of groups")
    shuffled = np.random.RandomState(seed).permutation(unique_groups)
    output: list[tuple[np.ndarray, np.ndarray]] = []
    all_indices = np.arange(len(groups))
    for test_groups in np.array_split(shuffled, n_splits):
        test = np.flatnonzero(np.isin(groups, test_groups))
        train = all_indices[~np.isin(all_indices, test)]
        output.append((train, test))
    return output


@dataclass
class TransformerBatch:
    user_ids: np.ndarray
    event_mask: torch.Tensor
    time_features: torch.Tensor
    durations: torch.Tensor
    candidate_features: torch.Tensor
    candidate_interval: torch.Tensor
    observed_candidate_rows: torch.Tensor
    segment_interval: torch.Tensor
    segment_lower: torch.Tensor
    segment_upper: torch.Tensor
    segment_action_ids: torch.Tensor
    segment_action_offsets: torch.Tensor
    event_action_ids: torch.Tensor
    event_action_offsets: torch.Tensor
    event_action_candidate_rows: torch.Tensor
    user_weights: torch.Tensor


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
        "--primary-config",
        type=Path,
        default=study
        / "experiments"
        / "configs"
        / "lampp_v1_primary_frozen.json",
    )
    parser.add_argument(
        "--analysis-config",
        type=Path,
        default=study
        / "experiments"
        / "configs"
        / "action_transformer_mtpp_v1.json",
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
        "--output-dir",
        type=Path,
        default=study
        / "experiments"
        / "results"
        / "action_transformer_mtpp_v1",
    )
    parser.add_argument("--smoke-fold", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--evaluate-only", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    return parser.parse_args()


def sequence_arrays(
    action_ids: Sequence[int],
    interval: lampp.RiskInterval,
    components: Sequence[lampp.ActionComponent],
    when: datetime,
    max_actions: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    known = [
        action_id
        for action_id in action_ids
        if components[action_id].time <= when
    ]
    known.sort(key=lambda action_id: components[action_id].time)
    if len(known) > max_actions:
        known = known[-max_actions:]
    ids = np.full(max_actions, -1, dtype=np.int64)
    offsets = np.zeros(max_actions, dtype=np.float32)
    if known:
        ids[: len(known)] = known
        offsets[: len(known)] = np.asarray(
            [
                (
                    components[action_id].time - interval.start
                ).total_seconds()
                / 3600.0
                for action_id in known
            ],
            dtype=np.float32,
        )
    return ids, offsets, known


def interval_boundaries(
    interval: lampp.RiskInterval,
    components: Sequence[lampp.ActionComponent],
) -> list[float]:
    boundaries = {0.0, float(interval.duration_hours)}
    for action_id in interval.active_action_ids:
        arrival = (
            components[action_id].time - interval.start
        ).total_seconds() / 3600.0
        if 0.0 < arrival < interval.duration_hours:
            boundaries.add(float(arrival))
    return sorted(boundaries)


def build_transformer_batch(
    selected: Sequence[lampp.RiskInterval],
    prior_training_users: set[str],
    place_counts: dict[str, Counter[str]],
    action_matrix: np.ndarray,
    components: Sequence[lampp.ActionComponent],
    user_interval_counts: Counter[str],
    max_actions: int,
    device: torch.device,
) -> TransformerBatch:
    selected_users = {interval.user_id for interval in selected}
    base = lampp.prepare_batch(
        selected,
        selected_users,
        prior_training_users,
        place_counts,
        action_matrix,
        device,
    )
    segment_intervals: list[int] = []
    segment_lower: list[float] = []
    segment_upper: list[float] = []
    segment_ids: list[np.ndarray] = []
    segment_offsets: list[np.ndarray] = []
    event_ids: list[np.ndarray] = []
    event_offsets: list[np.ndarray] = []
    event_candidate_rows: list[np.ndarray] = []
    candidate_cursor = 0

    for interval_index, interval in enumerate(selected):
        ids, offsets, known = sequence_arrays(
            interval.active_action_ids,
            interval,
            components,
            interval.end,
            max_actions,
        )
        event_ids.append(ids)
        event_offsets.append(offsets)
        mapping = np.full(max_actions, -1, dtype=np.int64)
        if interval.has_event:
            target_rows = {
                candidate.poi: candidate_cursor + index
                for index, candidate in enumerate(interval.candidates)
            }
            for position, action_id in enumerate(known):
                mapping[position] = target_rows[components[action_id].target]
            candidate_cursor += len(interval.candidates)
        event_candidate_rows.append(mapping)

        boundaries = interval_boundaries(interval, components)
        covered = 0.0
        for lower, upper in zip(boundaries[:-1], boundaries[1:]):
            if upper <= lower:
                continue
            midpoint = interval.start + timedelta(hours=0.5 * (lower + upper))
            seg_ids, seg_offsets, _ = sequence_arrays(
                interval.active_action_ids,
                interval,
                components,
                midpoint,
                max_actions,
            )
            segment_intervals.append(interval_index)
            segment_lower.append(lower)
            segment_upper.append(upper)
            segment_ids.append(seg_ids)
            segment_offsets.append(seg_offsets)
            covered += upper - lower
        if not math.isclose(
            covered,
            interval.duration_hours,
            rel_tol=1e-8,
            abs_tol=1e-8,
        ):
            raise AssertionError("Transformer exposure segments are incomplete")

    if candidate_cursor != len(base.candidate_features):
        raise AssertionError("Transformer candidate rows were not fully mapped")
    weights = np.asarray(
        [1.0 / user_interval_counts[interval.user_id] for interval in selected],
        dtype=np.float32,
    )
    return TransformerBatch(
        user_ids=base.user_ids,
        event_mask=base.event_mask,
        time_features=base.time_features,
        durations=base.durations,
        candidate_features=base.candidate_features,
        candidate_interval=base.candidate_interval,
        observed_candidate_rows=base.observed_candidate_rows,
        segment_interval=torch.as_tensor(
            segment_intervals, dtype=torch.long, device=device
        ),
        segment_lower=torch.as_tensor(
            segment_lower, dtype=torch.float32, device=device
        ),
        segment_upper=torch.as_tensor(
            segment_upper, dtype=torch.float32, device=device
        ),
        segment_action_ids=torch.as_tensor(
            np.asarray(segment_ids), dtype=torch.long, device=device
        ),
        segment_action_offsets=torch.as_tensor(
            np.asarray(segment_offsets), dtype=torch.float32, device=device
        ),
        event_action_ids=torch.as_tensor(
            np.asarray(event_ids), dtype=torch.long, device=device
        ),
        event_action_offsets=torch.as_tensor(
            np.asarray(event_offsets), dtype=torch.float32, device=device
        ),
        event_action_candidate_rows=torch.as_tensor(
            np.asarray(event_candidate_rows), dtype=torch.long, device=device
        ),
        user_weights=torch.as_tensor(weights, device=device),
    )


def build_transformer_batches(
    intervals: Sequence[lampp.RiskInterval],
    selected_users: set[str],
    prior_training_users: set[str],
    place_counts: dict[str, Counter[str]],
    action_matrix: np.ndarray,
    components: Sequence[lampp.ActionComponent],
    config: dict[str, Any],
    device: torch.device,
) -> tuple[list[TransformerBatch], list[lampp.RiskInterval]]:
    selected = [
        interval for interval in intervals if interval.user_id in selected_users
    ]
    counts = Counter(interval.user_id for interval in selected)
    chunk_size = int(config["batch_intervals"])
    batches = [
        build_transformer_batch(
            selected[start : start + chunk_size],
            prior_training_users,
            place_counts,
            action_matrix,
            components,
            counts,
            int(config["max_active_actions"]),
            device,
        )
        for start in range(0, len(selected), chunk_size)
    ]
    return batches, selected


def inverse_softplus(value: float) -> float:
    return math.log(math.expm1(max(value, 1e-5)))


class ActionTransformerMTPP(nn.Module):
    def __init__(
        self,
        action_features: np.ndarray,
        time_dimensions: int,
        candidate_dimensions: int,
        routine_median: float,
        routine_log_sd: float,
        config: dict[str, Any],
    ) -> None:
        super().__init__()
        d_model = int(config["d_model"])
        max_actions = int(config["max_active_actions"])
        self.register_buffer(
            "action_features",
            torch.as_tensor(action_features, dtype=torch.float32),
        )
        self.action_projection = nn.Linear(
            int(action_features.shape[1]) + 1, d_model
        )
        self.position_embedding = nn.Parameter(
            torch.zeros(max_actions + 1, d_model)
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        if int(config["transformer_layers"]) != 1:
            raise ValueError("The matched baseline uses one attention block")
        self.null_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.attention = nn.MultiheadAttention(
            d_model,
            int(config["attention_heads"]),
            dropout=float(config["dropout"]),
            batch_first=True,
        )
        self.attention_norm = nn.LayerNorm(d_model)
        self.feedforward = nn.Sequential(
            nn.Linear(d_model, int(config["feedforward_dimensions"])),
            nn.GELU(),
            nn.Dropout(float(config["dropout"])),
            nn.Linear(int(config["feedforward_dimensions"]), d_model),
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.token_norm = nn.LayerNorm(d_model)
        self.time_action_head = nn.Linear(d_model, 1, bias=False)
        self.mark_action_head = nn.Linear(d_model, 1, bias=False)
        self.routine_mu_bias = nn.Parameter(
            torch.tensor(math.log(max(routine_median, 0.1)))
        )
        self.routine_mu_weights = nn.Parameter(torch.zeros(time_dimensions))
        self.routine_sigma_raw = nn.Parameter(
            torch.tensor(inverse_softplus(max(routine_log_sd, 0.3)))
        )
        self.mark_weights = nn.Parameter(torch.zeros(candidate_dimensions))
        with torch.no_grad():
            self.mark_weights[-1] = 1.0
        nn.init.normal_(self.position_embedding, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.null_token, std=0.02)
        nn.init.zeros_(self.time_action_head.weight)
        nn.init.zeros_(self.mark_action_head.weight)

    @staticmethod
    def cumulative_hazard(
        value: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        safe = torch.clamp(value, min=1e-6)
        z = (torch.log(safe) - mu) / sigma
        result = -torch.special.log_ndtr(-z)
        return torch.where(value <= 0.0, torch.zeros_like(result), result)

    @staticmethod
    def lognormal_log_pdf(
        value: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        safe = torch.clamp(value, min=1e-6)
        log_value = torch.log(safe)
        return (
            -log_value
            - torch.log(sigma)
            - 0.5 * math.log(2.0 * math.pi)
            - 0.5 * ((log_value - mu) / sigma).square()
        )

    def encode(
        self, action_ids: torch.Tensor, offsets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        padding = action_ids < 0
        safe_ids = torch.clamp(action_ids, min=0)
        raw = self.action_features[safe_ids]
        signed_offsets = torch.sign(offsets) * torch.log1p(torch.abs(offsets))
        tokens = self.action_projection(
            torch.cat((raw, signed_offsets.unsqueeze(-1)), dim=-1)
        )
        tokens = tokens + self.position_embedding[1 : tokens.shape[1] + 1]
        query = self.cls_token.expand(tokens.shape[0], -1, -1)
        query = query + self.position_embedding[0].view(1, 1, -1)
        null = self.null_token.expand(tokens.shape[0], -1, -1)
        memory = torch.cat((null, tokens), dim=1)
        null_padding = torch.zeros(
            (padding.shape[0], 1), dtype=torch.bool, device=padding.device
        )
        attended, _ = self.attention(
            query,
            memory,
            memory,
            key_padding_mask=torch.cat((null_padding, padding), dim=1),
            need_weights=False,
        )
        context = self.attention_norm(query + attended)
        context = self.output_norm(context + self.feedforward(context))
        token_context = self.token_norm(tokens + context)
        valid = ~padding
        return context[:, 0], token_context, valid

    def action_time_score(
        self, action_ids: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        context, _, valid = self.encode(action_ids, offsets)
        score = self.time_action_head(context).squeeze(-1)
        score = torch.where(valid.any(dim=1), score, torch.zeros_like(score))
        return torch.clamp(score, min=-12.0, max=12.0)

    def candidate_scores(
        self, batch: TransformerBatch
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context, token_context, valid = self.encode(
            batch.event_action_ids, batch.event_action_offsets
        )
        del context
        candidate_context = torch.zeros(
            (len(batch.candidate_features), token_context.shape[-1]),
            device=token_context.device,
        )
        counts = torch.zeros(
            len(batch.candidate_features), device=token_context.device
        )
        rows = batch.event_action_candidate_rows
        usable = valid & (rows >= 0)
        if usable.any():
            flat_rows = rows[usable]
            candidate_context.index_add_(0, flat_rows, token_context[usable])
            counts.index_add_(0, flat_rows, torch.ones_like(flat_rows, dtype=torch.float32))
        candidate_context = candidate_context / torch.clamp(
            counts.unsqueeze(-1), min=1.0
        )
        scores = (
            batch.candidate_features @ self.mark_weights
            + self.mark_action_head(candidate_context).squeeze(-1)
        )
        return scores, counts

    def interval_nll(self, batch: TransformerBatch) -> torch.Tensor:
        sigma = torch.nn.functional.softplus(self.routine_sigma_raw) + 0.05
        mu = self.routine_mu_bias + batch.time_features @ self.routine_mu_weights
        segment_mu = mu[batch.segment_interval]
        base_increment = self.cumulative_hazard(
            batch.segment_upper, segment_mu, sigma
        ) - self.cumulative_hazard(batch.segment_lower, segment_mu, sigma)
        segment_score = self.action_time_score(
            batch.segment_action_ids, batch.segment_action_offsets
        )
        nll = torch.zeros_like(batch.durations)
        nll.scatter_add_(
            0,
            batch.segment_interval,
            torch.clamp(base_increment, min=0.0) * torch.exp(segment_score),
        )

        event_intervals = torch.nonzero(batch.event_mask, as_tuple=False).flatten()
        if not len(event_intervals):
            return nll
        candidate_scores, _ = self.candidate_scores(batch)
        maxima = torch.full(
            (len(batch.durations),),
            -torch.inf,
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
        denominators.scatter_add_(0, batch.candidate_interval, exp_scores)
        log_mark = (
            candidate_scores[batch.observed_candidate_rows]
            - maxima[event_intervals]
            - torch.log(torch.clamp(denominators[event_intervals], min=1e-30))
        )
        duration = batch.durations[event_intervals]
        event_mu = mu[event_intervals]
        log_survival = torch.special.log_ndtr(
            -(torch.log(duration) - event_mu) / sigma
        )
        log_hazard = self.lognormal_log_pdf(duration, event_mu, sigma) - log_survival
        event_score = self.action_time_score(
            batch.event_action_ids[event_intervals],
            batch.event_action_offsets[event_intervals],
        )
        nll[event_intervals] -= log_hazard + event_score + log_mark
        return nll

    def mark_probabilities(self, batch: TransformerBatch) -> torch.Tensor:
        scores, _ = self.candidate_scores(batch)
        maxima = torch.full(
            (len(batch.durations),), -torch.inf, device=scores.device
        )
        maxima.scatter_reduce_(
            0,
            batch.candidate_interval,
            scores,
            reduce="amax",
            include_self=True,
        )
        values = torch.exp(scores - maxima[batch.candidate_interval])
        denominators = torch.zeros_like(maxima)
        denominators.scatter_add_(0, batch.candidate_interval, values)
        return values / torch.clamp(
            denominators[batch.candidate_interval], min=1e-30
        )


def model_factory(
    batches: Sequence[TransformerBatch],
    action_matrix: np.ndarray,
    config: dict[str, Any],
    routine_state: dict[str, torch.Tensor] | None = None,
) -> ActionTransformerMTPP:
    durations = np.concatenate(
        [batch.durations.detach().cpu().numpy() for batch in batches]
    )
    model = ActionTransformerMTPP(
        action_features=action_matrix,
        time_dimensions=int(batches[0].time_features.shape[1]),
        candidate_dimensions=int(batches[0].candidate_features.shape[1]),
        routine_median=float(np.median(durations)),
        routine_log_sd=float(np.std(np.log(durations))),
        config=config,
    )
    model = model.to(batches[0].durations.device)
    if routine_state is not None:
        with torch.no_grad():
            for name in (
                "routine_mu_bias",
                "routine_mu_weights",
                "routine_sigma_raw",
                "mark_weights",
            ):
                getattr(model, name).copy_(routine_state[name])
    return model


def routine_state(model: lampp.LamppModel) -> dict[str, torch.Tensor]:
    return {
        name: getattr(model, name).detach().clone()
        for name in (
            "routine_mu_bias",
            "routine_mu_weights",
            "routine_sigma_raw",
            "mark_weights",
        )
    }


def regularization(model: ActionTransformerMTPP) -> torch.Tensor:
    terms = [parameter.square().mean() for parameter in model.parameters()]
    return torch.stack(terms).sum()


def evaluate_nll(
    model: ActionTransformerMTPP,
    batches: Sequence[TransformerBatch],
) -> tuple[float, dict[str, float]]:
    model.eval()
    values: dict[str, list[float]] = defaultdict(list)
    with torch.no_grad():
        for batch in batches:
            nll = model.interval_nll(batch).cpu().numpy()
            for user, value in zip(batch.user_ids.tolist(), nll.tolist()):
                values[str(user)].append(float(value))
    per_user = {user: float(np.mean(rows)) for user, rows in values.items()}
    return float(np.mean(list(per_user.values()))), per_user


def train_with_validation(
    train_batches: Sequence[TransformerBatch],
    validation_batches: Sequence[TransformerBatch],
    action_matrix: np.ndarray,
    initial_routine_state: dict[str, torch.Tensor],
    l2: float,
    config: dict[str, Any],
    seed: int,
    *,
    max_epochs: int | None = None,
) -> tuple[ActionTransformerMTPP, int, float]:
    torch.manual_seed(seed)
    model = model_factory(
        train_batches, action_matrix, config, initial_routine_state
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_validation, _ = evaluate_nll(model, validation_batches)
    stale = 0
    total_weight = sum(float(batch.user_weights.sum()) for batch in train_batches)
    epoch_limit = int(max_epochs or config["max_epochs"])
    for epoch in range(1, epoch_limit + 1):
        model.train()
        optimizer.zero_grad()
        for batch in train_batches:
            nll = model.interval_nll(batch)
            loss = (nll * batch.user_weights).sum() / total_weight
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite Action-Transformer loss")
            loss.backward()
        (float(l2) * regularization(model)).backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip_norm"])
        )
        optimizer.step()
        validation, _ = evaluate_nll(model, validation_batches)
        if validation < best_validation - float(
            config["minimum_validation_improvement"]
        ):
            best_validation = validation
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if stale >= int(config["patience"]):
            break
    model.load_state_dict(best_state)
    return model, best_epoch, best_validation


def fit_for_epochs(
    batches: Sequence[TransformerBatch],
    action_matrix: np.ndarray,
    initial_routine_state: dict[str, torch.Tensor],
    l2: float,
    epochs: int,
    config: dict[str, Any],
    seed: int,
) -> ActionTransformerMTPP:
    torch.manual_seed(seed)
    model = model_factory(batches, action_matrix, config, initial_routine_state)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    total_weight = sum(float(batch.user_weights.sum()) for batch in batches)
    for _ in range(max(0, epochs)):
        model.train()
        optimizer.zero_grad()
        for batch in batches:
            nll = model.interval_nll(batch)
            ((nll * batch.user_weights).sum() / total_weight).backward()
        (float(l2) * regularization(model)).backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip_norm"])
        )
        optimizer.step()
    return model


def select_l2(
    intervals: Sequence[lampp.RiskInterval],
    outer_training_users: np.ndarray,
    place_counts: dict[str, Counter[str]],
    action_matrix: np.ndarray,
    components: Sequence[lampp.ActionComponent],
    primary_config: dict[str, Any],
    routine_settings: dict[str, Any],
    config: dict[str, Any],
    device: torch.device,
    seed: int,
    *,
    smoke: bool,
) -> tuple[float, int, dict[str, Any]]:
    splits = shuffled_group_splits(
        outer_training_users,
        2 if smoke else int(primary_config["inner_cv_folds"]),
        seed,
    )
    prepared = []
    for train_index, validation_index in splits:
        train_users = set(outer_training_users[train_index].tolist())
        validation_users = set(outer_training_users[validation_index].tolist())
        train_batches, _ = build_transformer_batches(
            intervals,
            train_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            config,
            device,
        )
        validation_batches, _ = build_transformer_batches(
            intervals,
            validation_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            config,
            device,
        )
        routine_batch = lampp.build_batch(
            intervals,
            train_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            device,
        )
        initial_routine = lampp.fit_for_epochs(
            routine_batch,
            "routine",
            float(routine_settings["selected_l2"]),
            int(routine_settings["selected_epochs"]),
            primary_config,
            seed,
        )
        prepared.append(
            (train_batches, validation_batches, routine_state(initial_routine))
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
    for l2 in candidates:
        scores: list[float] = []
        epochs: list[int] = []
        for inner_fold, (
            train_batches,
            validation_batches,
            initial_routine_state,
        ) in enumerate(prepared):
            _, epoch, score = train_with_validation(
                train_batches,
                validation_batches,
                action_matrix,
                initial_routine_state,
                l2,
                config,
                seed + inner_fold,
                max_epochs=30 if smoke else None,
            )
            scores.append(score)
            epochs.append(epoch)
            print(
                f"inner={inner_fold} l2={l2:g} "
                f"epoch={epoch} validation={score:.6f}",
                flush=True,
            )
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
    return best_l2, max(0, int(round(median(best_epochs)))), records


def user_means(values: dict[str, list[float]]) -> dict[str, float]:
    return {user: float(np.mean(rows)) for user, rows in values.items()}


def bootstrap_difference(
    left: dict[str, float],
    right: dict[str, float],
    replicates: int,
    seed: int,
    *,
    lower_is_better: bool = False,
) -> dict[str, float]:
    users = sorted(set(left) & set(right))
    differences = np.asarray([left[user] - right[user] for user in users])
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates)
    for index in range(replicates):
        sample = rng.integers(0, len(users), len(users))
        draws[index] = float(np.mean(differences[sample]))
    return {
        "users": len(users),
        "mean_difference": float(np.mean(differences)),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
        "win_fraction": float(
            np.mean(differences < 0.0)
            if lower_is_better
            else np.mean(differences > 0.0)
        ),
    }


def rank_metrics(probability: np.ndarray, observed: int) -> dict[str, float]:
    correct = float(probability[observed])
    rank = 1 + int(np.sum(probability > correct))
    return {
        "top1": float(rank == 1),
        "mrr": 1.0 / rank,
        "correct_probability": correct,
    }


def accumulate_mark_metrics(
    model: ActionTransformerMTPP,
    batches: Sequence[TransformerBatch],
    intervals: Sequence[lampp.RiskInterval],
    routine_model: lampp.LamppModel,
    values: dict[str, dict[str, dict[str, list[float]]]],
) -> None:
    model.eval()
    routine_weights = routine_model.mark_weights.detach().cpu().numpy()
    interval_cursor = 0
    with torch.no_grad():
        for batch in batches:
            transformer_probability = model.mark_probabilities(batch).cpu().numpy()
            candidates = batch.candidate_features.cpu().numpy()
            routine_scores = candidates @ routine_weights
            candidate_cursor = 0
            for local_index in range(len(batch.user_ids)):
                interval = intervals[interval_cursor]
                interval_cursor += 1
                if not interval.has_event:
                    continue
                count = len(interval.candidates)
                observed = next(
                    index
                    for index, candidate in enumerate(interval.candidates)
                    if candidate.observed
                )
                score = routine_scores[candidate_cursor : candidate_cursor + count]
                score -= np.max(score)
                routine_probability = np.exp(score)
                routine_probability /= routine_probability.sum()
                transformer = transformer_probability[
                    candidate_cursor : candidate_cursor + count
                ]
                candidate_cursor += count
                for mode, probability in (
                    ("routine", routine_probability),
                    ("action_transformer", transformer),
                ):
                    metrics = rank_metrics(probability, observed)
                    for key, value in metrics.items():
                        values[mode][key][interval.user_id].append(value)
            if candidate_cursor != len(candidates):
                raise AssertionError("Candidate probabilities were not consumed")
    if interval_cursor != len(intervals):
        raise AssertionError("Held-out intervals were not consumed")


def sequence_for_landmark(
    interval: lampp.RiskInterval,
    components: Sequence[lampp.ActionComponent],
    landmark: datetime,
    max_actions: int,
) -> tuple[np.ndarray, np.ndarray]:
    ids, offsets, _ = sequence_arrays(
        interval.active_action_ids,
        interval,
        components,
        landmark,
        max_actions,
    )
    return ids, offsets


def accumulate_brier(
    model: ActionTransformerMTPP,
    routine_model: lampp.LamppModel,
    routine_batch: lampp.Batch,
    intervals: Sequence[lampp.RiskInterval],
    components: Sequence[lampp.ActionComponent],
    horizons: np.ndarray,
    config: dict[str, Any],
    output: dict[str, dict[str, np.ndarray]],
    device: torch.device,
) -> None:
    records: list[tuple[str, int, float, float, bool, np.ndarray, np.ndarray]] = []
    max_actions = int(config["max_active_actions"])
    for interval_index, interval in enumerate(intervals):
        landmarks = [interval.start]
        landmarks.extend(
            sorted(
                {
                    components[action_id].time
                    for action_id in interval.active_action_ids
                    if interval.start < components[action_id].time < interval.end
                }
            )
        )
        for landmark in landmarks:
            elapsed = (landmark - interval.start).total_seconds() / 3600.0
            remaining = (interval.end - landmark).total_seconds() / 3600.0
            ids, offsets = sequence_for_landmark(
                interval, components, landmark, max_actions
            )
            records.append(
                (
                    interval.user_id,
                    interval_index,
                    elapsed,
                    remaining,
                    interval.has_event,
                    ids,
                    offsets,
                )
            )
    model.eval()
    scores: list[np.ndarray] = []
    batch_size = int(config["batch_intervals"])
    with torch.no_grad():
        for start in range(0, len(records), batch_size):
            block = records[start : start + batch_size]
            ids = torch.as_tensor(
                np.asarray([row[5] for row in block]), dtype=torch.long, device=device
            )
            offsets = torch.as_tensor(
                np.asarray([row[6] for row in block]),
                dtype=torch.float32,
                device=device,
            )
            scores.append(model.action_time_score(ids, offsets).cpu().numpy())
    action_scores = np.concatenate(scores)
    transformer_sigma = float(
        (torch.nn.functional.softplus(model.routine_sigma_raw) + 0.05)
        .detach()
        .cpu()
    )
    transformer_weights = model.routine_mu_weights.detach().cpu().numpy()
    transformer_bias = float(model.routine_mu_bias.detach().cpu())
    routine_sigma = float(
        (
            torch.nn.functional.softplus(routine_model.routine_sigma_raw)
            + 0.05
        )
        .detach()
        .cpu()
    )
    routine_mu = (
        routine_model.routine_mu_bias
        + routine_batch.time_features @ routine_model.routine_mu_weights
    ).detach().cpu().numpy()
    for record, action_score in zip(records, action_scores):
        user, interval_index, elapsed, remaining, has_event, _, _ = record
        interval = intervals[interval_index]
        transformer_mu = (
            transformer_bias
            + np.asarray(interval.time_features) @ transformer_weights
        )
        upper = elapsed + horizons
        routine_lower_z = (
            math.log(max(elapsed, 1e-6)) - routine_mu[interval_index]
        ) / routine_sigma
        routine_lower_hazard = 0.0 if elapsed <= 0.0 else -math.log(
            max(
                0.5 * math.erfc(routine_lower_z / math.sqrt(2.0)),
                1e-300,
            )
        )
        routine_upper_z = (
            np.log(np.maximum(upper, 1e-6)) - routine_mu[interval_index]
        ) / routine_sigma
        routine_survival = np.maximum(
            0.5 * np.fromiter(
                (
                    math.erfc(value / math.sqrt(2.0))
                    for value in routine_upper_z
                ),
                dtype=float,
                count=len(routine_upper_z),
            ),
            1e-300,
        )
        routine_increment = -np.log(routine_survival) - routine_lower_hazard
        transformer_lower_z = (
            math.log(max(elapsed, 1e-6)) - transformer_mu
        ) / transformer_sigma
        transformer_lower_hazard = 0.0 if elapsed <= 0.0 else -math.log(
            max(
                0.5 * math.erfc(transformer_lower_z / math.sqrt(2.0)),
                1e-300,
            )
        )
        transformer_upper_z = (
            np.log(np.maximum(upper, 1e-6)) - transformer_mu
        ) / transformer_sigma
        transformer_survival = np.maximum(
            0.5 * np.fromiter(
                (
                    math.erfc(value / math.sqrt(2.0))
                    for value in transformer_upper_z
                ),
                dtype=float,
                count=len(transformer_upper_z),
            ),
            1e-300,
        )
        transformer_increment = (
            -np.log(transformer_survival) - transformer_lower_hazard
        )
        routine_probability = 1.0 - np.exp(
            -np.maximum(routine_increment, 0.0)
        )
        transformer_probability = 1.0 - np.exp(
            -np.maximum(transformer_increment, 0.0)
            * math.exp(float(action_score))
        )
        known = np.ones(len(horizons), dtype=bool)
        if has_event:
            outcome = (remaining <= horizons).astype(float)
        else:
            outcome = np.zeros(len(horizons), dtype=float)
            known = remaining >= horizons
        output[user]["routine_sum"][known] += (
            routine_probability[known] - outcome[known]
        ) ** 2
        output[user]["transformer_sum"][known] += (
            transformer_probability[known] - outcome[known]
        ) ** 2
        output[user]["count"][known] += 1.0


def summarize_mark_metrics(
    values: dict[str, dict[str, dict[str, list[float]]]],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for metric in ("top1", "mrr", "correct_probability"):
        means = {
            mode: user_means(mode_values[metric])
            for mode, mode_values in values.items()
        }
        output[metric] = {
            "mean_user": {
                mode: float(np.mean(list(rows.values())))
                for mode, rows in means.items()
            },
            "action_transformer_minus_routine": bootstrap_difference(
                means["action_transformer"],
                means["routine"],
                replicates,
                seed + len(metric),
            ),
        }
    return output


def summarize_brier(
    values: dict[str, dict[str, np.ndarray]],
    horizons: np.ndarray,
    replicates: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, float]]]:
    users = sorted(values)
    counts = np.vstack([values[user]["count"] for user in users])
    routine = np.divide(
        np.vstack([values[user]["routine_sum"] for user in users]),
        counts,
        out=np.full_like(counts, np.nan),
        where=counts > 0.0,
    )
    transformer = np.divide(
        np.vstack([values[user]["transformer_sum"] for user in users]),
        counts,
        out=np.full_like(counts, np.nan),
        where=counts > 0.0,
    )
    result: dict[str, Any] = {}
    rows: list[dict[str, float]] = []
    for index, horizon in enumerate(horizons):
        valid_rows = np.flatnonzero(counts[:, index] > 0.0)
        left = {
            users[row]: float(transformer[row, index]) for row in valid_rows
        }
        right = {users[row]: float(routine[row, index]) for row in valid_rows}
        estimate = bootstrap_difference(
            left,
            right,
            replicates,
            seed + index,
            lower_is_better=True,
        )
        result[str(float(horizon))] = {
            "mean_user": {
                "routine": float(np.nanmean(routine[:, index])),
                "action_transformer": float(
                    np.nanmean(transformer[:, index])
                ),
            },
            "action_transformer_minus_routine": estimate,
        }
        rows.append(
            {
                "horizon_hours": float(horizon),
                "improvement": -estimate["mean_difference"],
                "ci_lower": -estimate["ci_upper"],
                "ci_upper": -estimate["ci_lower"],
            }
        )
    return result, rows


def write_csv(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def self_check() -> None:
    device = torch.device("cpu")
    action_matrix = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    config = {
        "d_model": 8,
        "attention_heads": 2,
        "transformer_layers": 1,
        "feedforward_dimensions": 16,
        "dropout": 0.0,
        "max_active_actions": 2,
    }
    batch = TransformerBatch(
        user_ids=np.asarray(["u", "u"], dtype=object),
        event_mask=torch.as_tensor([True, False]),
        time_features=torch.zeros((2, 2)),
        durations=torch.as_tensor([2.0, 3.0]),
        candidate_features=torch.as_tensor([[1.0, 0.0], [0.0, 1.0]]),
        candidate_interval=torch.as_tensor([0, 0]),
        observed_candidate_rows=torch.as_tensor([0]),
        segment_interval=torch.as_tensor([0, 1]),
        segment_lower=torch.as_tensor([0.0, 0.0]),
        segment_upper=torch.as_tensor([2.0, 3.0]),
        segment_action_ids=torch.as_tensor([[0, -1], [1, -1]]),
        segment_action_offsets=torch.zeros((2, 2)),
        event_action_ids=torch.as_tensor([[0, -1], [1, -1]]),
        event_action_offsets=torch.zeros((2, 2)),
        event_action_candidate_rows=torch.as_tensor([[0, -1], [-1, -1]]),
        user_weights=torch.as_tensor([0.5, 0.5]),
    )
    model = ActionTransformerMTPP(
        action_matrix, 2, 2, 2.0, 0.8, config
    ).to(device)
    nll = model.interval_nll(batch)
    probability = model.mark_probabilities(batch)
    assert nll.shape == (2,) and torch.isfinite(nll).all()
    assert torch.isclose(probability.sum(), torch.tensor(1.0), atol=1e-6)
    nll.sum().backward()
    assert model.action_projection.weight.grad is not None
    splits = shuffled_group_splits(np.asarray(["a", "b", "c", "d"]), 2, 7)
    assert sorted(np.concatenate([test for _, test in splits]).tolist()) == [0, 1, 2, 3]
    print(json.dumps({"status": "passed"}))


def run(args: argparse.Namespace) -> dict[str, Any]:
    primary_config = json.loads(args.primary_config.read_text(encoding="utf-8"))
    config = json.loads(args.analysis_config.read_text(encoding="utf-8"))
    primary = json.loads(args.primary_results.read_text(encoding="utf-8"))
    if config["confirmatory_payloads_allowed"]:
        raise ValueError("Action-Transformer protocol must exclude lockbox payloads")
    if args.evaluate_only and args.smoke_fold is not None:
        raise ValueError("--evaluate-only is available only for the full five-fold run")
    prior_output = None
    if args.evaluate_only:
        result_path = args.output_dir / "formal_results.json"
        if not result_path.exists():
            raise FileNotFoundError("No formal result is available for evaluation-only mode")
        prior_output = json.loads(result_path.read_text(encoding="utf-8"))
    seed = int(primary_config["seed"])
    analysis_seed = int(config["analysis_seed"])
    torch.manual_seed(analysis_seed)
    np.random.seed(analysis_seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = source.read_manifest(args.manifest)
    timelines = source.read_timelines(
        args.input,
        manifest,
        timedelta(minutes=int(primary_config["merge_same_poi_gap_minutes"])),
        include_confirmatory=False,
    )
    intervals, components, place_counts = lampp.build_sequences(
        timelines, int(primary_config["warmup_completed_stays"])
    )
    action_matrix = lampp.hashed_action_matrix(
        components, int(primary_config["action_hash_features"])
    )
    users = np.asarray(sorted({interval.user_id for interval in intervals}))
    outer_splits = shuffled_group_splits(
        users, int(primary_config["outer_cv_folds"]), seed
    )
    if args.smoke_fold is not None:
        outer_splits = [outer_splits[args.smoke_fold]]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fold_results: list[dict[str, Any]] = []
    routine_nll_users: dict[str, float] = {}
    transformer_nll_users: dict[str, float] = {}
    mark_values = {
        mode: {
            metric: defaultdict(list)
            for metric in ("top1", "mrr", "correct_probability")
        }
        for mode in ("routine", "action_transformer")
    }
    horizons = np.arange(
        int(config["hourly_horizon_start"]),
        int(config["hourly_horizon_end"]) + 1,
        dtype=float,
    )
    brier_values = {
        user: {
            "routine_sum": np.zeros(len(horizons)),
            "transformer_sum": np.zeros(len(horizons)),
            "count": np.zeros(len(horizons)),
        }
        for user in users.tolist()
    }

    for result_index, (train_index, test_index) in enumerate(outer_splits):
        fold = args.smoke_fold if args.smoke_fold is not None else result_index
        train_users_array = users[train_index]
        train_users = set(train_users_array.tolist())
        test_users = set(users[test_index].tolist())
        routine_settings = primary["folds"][fold]["routine"]
        if args.evaluate_only:
            prior_fold = next(
                row for row in prior_output["folds"] if int(row["fold"]) == fold
            )
            l2 = float(prior_fold["selected_l2"])
            epochs = int(prior_fold["selected_epochs"])
            inner = prior_fold["inner"]
        else:
            l2, epochs, inner = select_l2(
                intervals,
                train_users_array,
                place_counts,
                action_matrix,
                components,
                primary_config,
                routine_settings,
                config,
                device,
                analysis_seed
                + int(config["baseline_seed_offset"])
                + 1000 * fold,
                smoke=args.smoke_fold is not None,
            )
        test_batches, test_intervals = build_transformer_batches(
            intervals,
            test_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            config,
            device,
        )
        routine_train = lampp.build_batch(
            intervals,
            train_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            device,
        )
        routine_test = lampp.build_batch(
            intervals,
            test_users,
            train_users,
            place_counts,
            action_matrix,
            components,
            device,
        )
        routine_model = lampp.fit_for_epochs(
            routine_train,
            "routine",
            float(routine_settings["selected_l2"]),
            int(routine_settings["selected_epochs"]),
            primary_config,
            seed + fold,
        )
        if args.evaluate_only:
            model = model_factory(test_batches, action_matrix, config)
            checkpoint = torch.load(
                args.output_dir / f"fold_{fold}_model.pt",
                map_location=device,
            )
            model.load_state_dict(checkpoint["state_dict"])
        else:
            train_batches, _ = build_transformer_batches(
                intervals,
                train_users,
                train_users,
                place_counts,
                action_matrix,
                components,
                config,
                device,
            )
            model = fit_for_epochs(
                train_batches,
                action_matrix,
                routine_state(routine_model),
                l2,
                epochs,
                config,
                analysis_seed + fold,
            )
        transformer_mean, transformer_users = evaluate_nll(model, test_batches)
        transformer_nll_users.update(transformer_users)
        routine_mean, routine_users, _ = lampp.user_mean_nll(
            routine_model, routine_test
        )
        routine_nll_users.update(routine_users)
        accumulate_mark_metrics(
            model, test_batches, test_intervals, routine_model, mark_values
        )
        accumulate_brier(
            model,
            routine_model,
            routine_test,
            test_intervals,
            components,
            horizons,
            config,
            brier_values,
            device,
        )
        fold_record = {
            "fold": fold,
            "train_users": len(train_users),
            "test_users": len(test_users),
            "selected_l2": l2,
            "selected_epochs": epochs,
            "inner": inner,
            "routine_mean_user_interval_nll": routine_mean,
            "action_transformer_mean_user_interval_nll": transformer_mean,
            "action_transformer_minus_routine": transformer_mean - routine_mean,
        }
        fold_results.append(fold_record)
        if not args.evaluate_only:
            torch.save(
                {"state_dict": model.state_dict(), "config": config},
                args.output_dir / f"fold_{fold}_model.pt",
            )
        print(
            f"fold={fold} routine={routine_mean:.6f} "
            f"transformer={transformer_mean:.6f} "
            f"diff={transformer_mean-routine_mean:.6f}",
            flush=True,
        )

    replicates = int(config["bootstrap_replicates"])
    mark_summary = summarize_mark_metrics(mark_values, replicates, analysis_seed)
    brier_summary, brier_rows = summarize_brier(
        brier_values, horizons, replicates, analysis_seed + 1000
    )
    output = {
        "protocol_version": config["protocol_version"],
        "engineering_smoke": args.smoke_fold is not None,
        "device": str(device),
        "users": len(transformer_nll_users),
        "intervals": sum(
            interval.user_id in transformer_nll_users for interval in intervals
        ),
        "events": sum(
            interval.has_event and interval.user_id in transformer_nll_users
            for interval in intervals
        ),
        "action_components": len(components),
        "architecture": {
            key: config[key]
            for key in (
                "d_model",
                "attention_heads",
                "transformer_layers",
                "feedforward_dimensions",
                "dropout",
                "max_active_actions",
            )
        },
        "folds": fold_results,
        "joint_nll": {
            "mean_user": {
                "routine": float(np.mean(list(routine_nll_users.values()))),
                "action_transformer": float(
                    np.mean(list(transformer_nll_users.values()))
                ),
            },
            "action_transformer_minus_routine": bootstrap_difference(
                transformer_nll_users,
                routine_nll_users,
                replicates,
                analysis_seed,
                lower_is_better=True,
            ),
        },
        "mark_metrics": mark_summary,
        "horizon_brier": brier_summary,
        "input_sha256": source.sha256_path(args.input),
        "manifest_sha256": source.sha256_path(args.manifest),
        "primary_config_sha256": source.sha256_path(args.primary_config),
        "analysis_config_sha256": source.sha256_path(args.analysis_config),
        "confirmatory_payloads_parsed": 0,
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
    write_csv(args.output_dir / "hourly_brier_gain.csv", brier_rows)
    write_csv(
        args.output_dir / "per_user_nll.csv",
        [
            {
                "user_id": user,
                "routine_nll": routine_nll_users[user],
                "action_transformer_nll": transformer_nll_users[user],
                "routine_minus_action_transformer_gain": (
                    routine_nll_users[user] - transformer_nll_users[user]
                ),
            }
            for user in sorted(set(routine_nll_users) & set(transformer_nll_users))
        ],
    )
    return output


def main() -> None:
    args = parse_args()
    if args.self_check:
        self_check()
        return
    output = run(args)
    print(json.dumps(output["joint_nll"], indent=2))


if __name__ == "__main__":
    main()
