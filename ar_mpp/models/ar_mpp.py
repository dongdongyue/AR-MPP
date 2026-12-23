"""AR-MPP model, batch tensors and training objective."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn


@dataclass
class Batch:
    user_ids: np.ndarray
    event_mask: torch.Tensor
    time_features: torch.Tensor
    durations: torch.Tensor
    candidate_features: torch.Tensor
    candidate_interval: torch.Tensor
    observed_candidate_rows: torch.Tensor
    action_features: torch.Tensor
    integral_interval: torch.Tensor
    integral_action: torch.Tensor
    integral_lower: torch.Tensor
    integral_upper: torch.Tensor
    marked_interval: torch.Tensor
    marked_action: torch.Tensor
    marked_delay: torch.Tensor
    user_weights: torch.Tensor


def inverse_softplus(value: float) -> float:
    return math.log(math.expm1(max(value, 1e-5)))


class ARMPP(nn.Module):
    """Destination-specific intensities for next-stay prediction (Eq. 3).

    Use mode="learned" for AR-MPP or "routine" for Routine-MTPP.
    The fixed, window and type_only modes implement experimental controls.
    """

    def __init__(
        self,
        time_dimensions: int,
        mark_dimensions: int,
        action_dimensions: int,
        routine_median: float,
        routine_log_sd: float,
        mode: str,
        fixed_half_life: float | None = None,
        fixed_window_hours: float | None = None,
    ):
        super().__init__()
        if mode not in {"routine", "learned", "fixed", "window", "type_only"}:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.fixed_half_life = fixed_half_life
        self.fixed_window_hours = fixed_window_hours
        self.routine_mu_bias = nn.Parameter(
            torch.tensor(math.log(max(routine_median, 0.1)))
        )
        self.routine_mu_weights = nn.Parameter(torch.zeros(time_dimensions))
        self.routine_sigma_raw = nn.Parameter(
            torch.tensor(inverse_softplus(max(routine_log_sd, 0.3)))
        )
        self.mark_weights = nn.Parameter(torch.zeros(mark_dimensions))
        with torch.no_grad():
            self.mark_weights[-1] = 1.0

        if mode != "routine":
            self.action_alpha_bias = nn.Parameter(torch.tensor(-2.0))
            self.action_alpha_weights = nn.Parameter(torch.zeros(action_dimensions))
        if mode in {"learned", "type_only"}:
            self.action_mu_bias = nn.Parameter(torch.tensor(math.log(8.0)))
            self.action_mu_weights = nn.Parameter(torch.zeros(action_dimensions))
            self.action_sigma_raw = nn.Parameter(torch.tensor(inverse_softplus(0.8)))
        if mode == "fixed" and (fixed_half_life is None or fixed_half_life <= 0):
            raise ValueError("A positive half-life is required for fixed mode")
        if mode == "window" and (fixed_window_hours is None or fixed_window_hours <= 0):
            raise ValueError("A positive width is required for window mode")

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

    @staticmethod
    def lognormal_cdf(
        value: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor
    ) -> torch.Tensor:
        safe = torch.clamp(value, min=1e-6)
        result = torch.special.ndtr((torch.log(safe) - mu) / sigma)
        return torch.where(value <= 0.0, torch.zeros_like(result), result)

    def action_cdf(
        self, value: torch.Tensor, location: torch.Tensor, shape: torch.Tensor
    ) -> torch.Tensor:
        return self.lognormal_cdf(value, location, shape)

    def action_log_pdf(
        self, value: torch.Tensor, location: torch.Tensor, shape: torch.Tensor
    ) -> torch.Tensor:
        return self.lognormal_log_pdf(value, location, shape)

    def action_parameters(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        alpha = (
            torch.nn.functional.softplus(
                self.action_alpha_bias + features @ self.action_alpha_weights
            )
            + 1e-6
        )
        if self.mode in {"learned", "type_only"}:
            mu = self.action_mu_bias + features @ self.action_mu_weights
            sigma = torch.nn.functional.softplus(self.action_sigma_raw) + 0.05
            return alpha, mu, sigma
        return alpha, None, None

    def interval_nll(self, batch: Batch) -> tuple[torch.Tensor, torch.Tensor]:
        """Return interval NLL and the action share at each observed stay."""
        # Routine timing starts at departure. Censored intervals retain survival.
        sigma_r = torch.nn.functional.softplus(self.routine_sigma_raw) + 0.05
        mu_r = self.routine_mu_bias + batch.time_features @ self.routine_mu_weights
        z = (torch.log(batch.durations) - mu_r) / sigma_r
        log_survival = torch.special.log_ndtr(-z)
        log_pdf = self.lognormal_log_pdf(batch.durations, mu_r, sigma_r)
        log_routine_hazard = log_pdf - log_survival
        nll = -log_survival

        # Normalize destination scores within each observed interval.
        candidate_scores = (
            batch.candidate_features @ self.mark_weights
            if batch.candidate_features.numel()
            else torch.empty(0, device=batch.durations.device)
        )
        event_intervals = torch.nonzero(batch.event_mask, as_tuple=False).flatten()
        if len(event_intervals):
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
            exp_scores = torch.exp(candidate_scores - maxima[batch.candidate_interval])
            denominators = torch.zeros_like(maxima)
            denominators.scatter_add_(0, batch.candidate_interval, exp_scores)
            log_denominator = maxima + torch.log(torch.clamp(denominators, min=1e-30))
            observed_scores = candidate_scores[batch.observed_candidate_rows]
            log_mark = observed_scores - log_denominator[event_intervals]
            routine_marked = torch.exp(log_routine_hazard[event_intervals] + log_mark)
        else:
            routine_marked = torch.empty(0, device=batch.durations.device)

        # Integrate each action over exposure measured from its own timestamp.
        action_marked = torch.zeros_like(batch.durations)
        action_integral = torch.zeros_like(batch.durations)
        if self.mode != "routine" and len(batch.action_features):
            alpha, action_mu, action_sigma = self.action_parameters(
                batch.action_features
            )
            if len(batch.integral_action):
                pair_alpha = alpha[batch.integral_action]
                if self.mode in {"learned", "type_only"}:
                    pair_mu = action_mu[batch.integral_action]
                    upper_cdf = self.action_cdf(
                        batch.integral_upper, pair_mu, action_sigma
                    )
                    lower_cdf = self.action_cdf(
                        batch.integral_lower, pair_mu, action_sigma
                    )
                    pair_integral = pair_alpha * torch.clamp(
                        upper_cdf - lower_cdf, min=0.0
                    )
                else:
                    if self.mode == "fixed":
                        rate = math.log(2.0) / float(self.fixed_half_life)
                        pair_integral = pair_alpha * (
                            torch.exp(-rate * batch.integral_lower)
                            - torch.exp(-rate * batch.integral_upper)
                        )
                    else:
                        width = float(self.fixed_window_hours)
                        overlap = torch.clamp(
                            torch.minimum(
                                batch.integral_upper,
                                torch.full_like(batch.integral_upper, width),
                            )
                            - batch.integral_lower,
                            min=0.0,
                        )
                        pair_integral = pair_alpha * overlap / width
                action_integral.scatter_add_(0, batch.integral_interval, pair_integral)
            if len(batch.marked_action):
                marked_alpha = alpha[batch.marked_action]
                if self.mode in {"learned", "type_only"}:
                    marked_density = torch.exp(
                        self.action_log_pdf(
                            batch.marked_delay,
                            action_mu[batch.marked_action],
                            action_sigma,
                        )
                    )
                else:
                    if self.mode == "fixed":
                        rate = math.log(2.0) / float(self.fixed_half_life)
                        marked_density = rate * torch.exp(-rate * batch.marked_delay)
                    else:
                        width = float(self.fixed_window_hours)
                        marked_density = torch.where(
                            batch.marked_delay <= width,
                            torch.full_like(batch.marked_delay, 1.0 / width),
                            torch.zeros_like(batch.marked_delay),
                        )
                action_marked.scatter_add_(
                    0,
                    batch.marked_interval,
                    marked_alpha * marked_density,
                )

        # All intervals pay exposure. Only observed stays add a log intensity.
        nll = nll + action_integral
        if len(event_intervals):
            event_action_marked = action_marked[event_intervals]
            if self.mode == "type_only":
                # ponytail: this protocol ablation removes exact action-target
                # identity by assigning action timing mass through the routine
                # mark distribution; a richer free mark head would answer a
                # different question and duplicate the learned target model.
                event_action_marked = event_action_marked * torch.exp(log_mark)
            total_marked = routine_marked + event_action_marked
            nll[event_intervals] = nll[event_intervals] - torch.log(
                torch.clamp(total_marked, min=1e-30)
            )
        attribution = torch.zeros_like(batch.durations)
        if len(event_intervals):
            event_action_marked = action_marked[event_intervals]
            if self.mode == "type_only":
                event_action_marked = event_action_marked * torch.exp(log_mark)
            attribution[event_intervals] = event_action_marked / torch.clamp(
                routine_marked + event_action_marked, min=1e-30
            )
        return nll, attribution


def regularization(model: ARMPP) -> torch.Tensor:
    terms = [
        model.routine_mu_weights.square().mean(),
        model.mark_weights.square().mean(),
    ]
    if model.mode != "routine":
        terms.append(model.action_alpha_weights.square().mean())
    if model.mode == "learned":
        terms.append(model.action_mu_weights.square().mean())
    return torch.stack(terms).sum()


def model_factory(
    batch: Batch,
    mode: str,
    fixed_half_life: float | None = None,
    fixed_window_hours: float | None = None,
) -> ARMPP:
    durations = batch.durations.detach().cpu().numpy()
    log_durations = np.log(durations)
    return ARMPP(
        time_dimensions=batch.time_features.shape[1],
        mark_dimensions=batch.candidate_features.shape[1],
        action_dimensions=batch.action_features.shape[1],
        routine_median=float(np.median(durations)),
        routine_log_sd=float(np.std(log_durations)),
        mode=mode,
        fixed_half_life=fixed_half_life,
        fixed_window_hours=fixed_window_hours,
    ).to(batch.durations.device)
