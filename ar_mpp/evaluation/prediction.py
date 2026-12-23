"""Destination scores conditional on stay start time."""

import numpy as np
from scipy.special import softmax, log_ndtr
from .likelihood import parameter_arrays


def scores(model, batch, intervals, actions, *, on_rates=None):
    """Yield conditional mark distributions at event times, skipping censored rows."""
    p = parameter_arrays(model, batch)
    features = batch.candidate_features.cpu().numpy().astype(float)
    pos = 0
    for i, row in enumerate(intervals):
        if not row.has_event:
            continue
        names = [c.poi for c in row.candidates]
        prior = softmax(features[pos : pos + len(names)] @ p["mark_weights"])
        pos += len(names)
        t = row.duration_hours
        sd = p["routine_sigma"]
        z = (np.log(t) - p["routine_mu"][i]) / sd
        rates = (
            prior * np.exp(-0.5 * z * z - log_ndtr(-z)) / (t * sd * np.sqrt(2 * np.pi))
        )
        if on_rates is not None:
            baseline = dict(zip(names, rates.tolist()))
            contributions = []
        if model.mode == "learned":
            idx = np.asarray(row.active_action_ids, dtype=int)
            age = np.asarray(row.action_upper_hours)
            sd = p["action_sigma"]
            z = (np.log(age) - p["action_mu"][idx]) / sd
            additions = (
                p["action_alpha"][idx]
                * np.exp(-0.5 * z * z)
                / (age * sd * np.sqrt(2 * np.pi))
            )
            lookup = {name: j for j, name in enumerate(names)}
            for k, value in zip(idx, additions, strict=True):
                rates[lookup[actions[k].target]] += value
                if on_rates is not None:
                    contributions.append((actions[k].target, float(value)))
        elif model.mode != "routine":
            raise ValueError(model.mode)
        if on_rates is not None:
            on_rates(row, baseline, contributions)
        yield row, names, rates / rates.sum()
    assert pos == len(features)
