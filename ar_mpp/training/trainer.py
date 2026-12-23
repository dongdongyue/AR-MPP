"""Fit shared model parameters with or without early stopping."""

from __future__ import annotations

import copy
import math
from typing import Any
import torch
from ar_mpp.models.ar_mpp import ARMPP, Batch, model_factory, regularization
from ar_mpp.evaluation.metrics import user_mean_nll


def train_with_validation(
    train_batch: Batch,
    validation_batch: Batch,
    mode: str,
    l2: float,
    config: dict[str, Any],
    seed: int,
    *,
    fixed_half_life: float | None = None,
    fixed_window_hours: float | None = None,
    max_epochs: int | None = None,
) -> tuple[ARMPP, int, float]:
    torch.manual_seed(seed)
    model = model_factory(train_batch, mode, fixed_half_life, fixed_window_hours)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_validation = math.inf
    stale = 0
    epoch_limit = int(max_epochs or config["max_epochs"])
    for epoch in range(1, epoch_limit + 1):
        model.train()
        optimizer.zero_grad()
        interval_nll, _ = model.interval_nll(train_batch)
        weighted = (
            interval_nll * train_batch.user_weights
        ).sum() / train_batch.user_weights.sum()
        loss = weighted + float(l2) * regularization(model)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite LAMPP training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip_norm"])
        )
        optimizer.step()
        validation, _, _ = user_mean_nll(model, validation_batch)
        if validation < best_validation - 1e-5:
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
    batch: Batch,
    mode: str,
    l2: float,
    epochs: int,
    config: dict[str, Any],
    seed: int,
    *,
    fixed_half_life: float | None = None,
    fixed_window_hours: float | None = None,
) -> ARMPP:
    torch.manual_seed(seed)
    model = model_factory(batch, mode, fixed_half_life, fixed_window_hours)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["learning_rate"]))
    for _ in range(max(1, epochs)):
        model.train()
        optimizer.zero_grad()
        interval_nll, _ = model.interval_nll(batch)
        loss = (interval_nll * batch.user_weights).sum() / batch.user_weights.sum()
        loss = loss + float(l2) * regularization(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip_norm"])
        )
        optimizer.step()
    return model
