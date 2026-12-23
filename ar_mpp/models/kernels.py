"""Matched action-delay families; the routine component stays lognormal."""

import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
import ar_mpp.training.cross_validation as lm


class GammaCDF(torch.autograd.Function):
    """Regularized gamma CDF with validated double-precision shape differences.

    ponytail: first-order optimization only. PyTorch lacks the shape derivative;
    use a central difference for that scalar shared parameter and the exact
    density for x. Replace with a supported analytic shape derivative if added.
    """

    @staticmethod
    def forward(ctx, shape, x):
        ctx.save_for_backward(shape, x)
        return torch.special.gammainc(shape, x)

    @staticmethod
    def backward(ctx, gradient):
        shape, x = ctx.saved_tensors
        h = 1e-4 * torch.maximum(torch.ones_like(shape), shape.abs())
        ds = (
            torch.special.gammainc(shape + h, x) - torch.special.gammainc(shape - h, x)
        ) / (2 * h)
        dx = torch.where(
            x > 0,
            torch.exp(
                (shape - 1) * torch.log(x.clamp_min(1e-300)) - x - torch.lgamma(shape)
            ),
            torch.zeros_like(x),
        )
        return (gradient * ds).sum_to_size(shape.shape), gradient * dx


class KernelModel(lm.LamppModel):
    family = "lognormal"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.mode in {"learned", "type_only"} and self.family != "lognormal":
            if self.family == "weibull":
                scale = 8 / math.sqrt(math.log(2))
            elif self.family == "gamma":
                from scipy.special import gammaincinv

                scale = 8 / float(gammaincinv(2, 0.5))
            else:
                raise ValueError(self.family)
            with torch.no_grad():
                self.action_mu_bias.fill_(math.log(scale))
                self.action_sigma_raw.fill_(lm.inverse_softplus(2 - 0.05))

    def action_cdf(self, value, location, shape):
        if self.family == "lognormal":
            return super().action_cdf(value, location, shape)
        ratio = torch.log(value.double().clamp_min(1e-300)) - location.double()
        if self.family == "weibull":
            result = -torch.expm1(-torch.exp((shape.double() * ratio).clamp_max(30)))
        else:
            x = torch.where(
                value > 0, torch.exp(ratio.clamp_max(30)), torch.zeros_like(ratio)
            )
            result = GammaCDF.apply(shape.double(), x)
        return torch.where(value > 0, result, torch.zeros_like(result)).to(value.dtype)

    def action_log_pdf(self, value, location, shape):
        if self.family == "lognormal":
            return super().action_log_pdf(value, location, shape)
        ratio = torch.log(value.double().clamp_min(1e-300)) - location.double()
        k = shape.double()
        if self.family == "weibull":
            result = (
                torch.log(k)
                - location
                + (k - 1) * ratio
                - torch.exp((k * ratio).clamp_max(30))
            )
        else:
            result = (
                (k - 1) * ratio
                - torch.exp(ratio.clamp_max(30))
                - location
                - torch.lgamma(k)
            )
        return result.to(value.dtype)
