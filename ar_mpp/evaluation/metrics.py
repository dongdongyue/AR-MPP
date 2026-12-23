"""User-level negative log-likelihood and paired bootstrap."""

from __future__ import annotations

from collections import defaultdict
import numpy as np
import torch
from ar_mpp.models.ar_mpp import ARMPP, Batch


def user_mean_nll(
    model: ARMPP, batch: Batch
) -> tuple[float, dict[str, float], np.ndarray]:
    model.eval()
    with torch.no_grad():
        interval_nll, attribution = model.interval_nll(batch)
    values = interval_nll.detach().cpu().numpy()
    users: dict[str, list[float]] = defaultdict(list)
    for user_id, value in zip(batch.user_ids.tolist(), values.tolist()):
        users[str(user_id)].append(float(value))
    per_user = {
        user_id: float(np.mean(user_values)) for user_id, user_values in users.items()
    }
    return (
        float(np.mean(list(per_user.values()))),
        per_user,
        attribution.detach().cpu().numpy(),
    )


def paired_bootstrap(
    routine: dict[str, float],
    learned: dict[str, float],
    replicates: int,
    seed: int,
) -> dict[str, float]:
    users = sorted(set(routine) & set(learned))
    differences = np.asarray(
        [learned[user] - routine[user] for user in users],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = np.empty(replicates, dtype=np.float64)
    for index in range(replicates):
        sample = rng.integers(0, len(differences), size=len(differences))
        draws[index] = float(np.mean(differences[sample]))
    return {
        "users": len(users),
        "mean_difference": float(np.mean(differences)),
        "ci_lower": float(np.quantile(draws, 0.025)),
        "ci_upper": float(np.quantile(draws, 0.975)),
        "win_fraction": float(np.mean(differences < 0.0)),
    }
