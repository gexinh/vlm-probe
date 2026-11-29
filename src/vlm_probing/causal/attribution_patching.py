"""Local or path-integrated estimates of a directed activation replacement."""

import torch
from torch import Tensor

from ..core.precision import analysis_dtype
from ..core.types import ProbeResult
from .integrated_gradients import integrate_gradients
from .base import (
    BaseCausal, Runner, scalar_metric, selection_mask, validate_activation,
    validate_pair,
)


class AttributionPatching(BaseCausal):
    """Compute ``(source - receiver) * grad(metric, receiver)``.

    Supply either a precomputed gradient evaluated at the receiver, or a scalar
    differentiable metric that replays computation from the receiver activation.
    Scores approximate source-into-receiver metric change; they are not exact
    patch effects. Positive values predict an increase in the caller's metric.

    Choose ``estimator="integrated_gradients"`` explicitly for simultaneous
    straight-path integration. ``ig_steps`` counts intervals (default 32), with
    ``ig_steps + 1`` trapezoidal gradient evaluations and exact masked endpoints.
    This is residual-activation integration, not the input-embedding EAP-IG path
    or an independently measured effect for each token. Native-dtype gradients
    can impose a numerical error floor even as the integration is refined.
    """

    name = "attribution_patching"

    def run(
        self,
        receiver: Tensor,
        source: Tensor,
        *,
        gradient: Tensor | None = None,
        metric: Runner | None = None,
        mask: Tensor | None = None,
        estimator: str = "first_order",
        ig_steps: int | None = None,
    ) -> ProbeResult:
        if not isinstance(estimator, str) or estimator not in {"first_order", "integrated_gradients"}:
            raise ValueError("estimator must be 'first_order' or 'integrated_gradients'")
        if estimator == "first_order":
            if ig_steps is not None:
                raise ValueError("ig_steps requires estimator='integrated_gradients'")
        else:
            if ig_steps is not None and (type(ig_steps) is not int or ig_steps < 1):
                raise ValueError("ig_steps must be a positive integer or None")
            if gradient is not None:
                raise ValueError("integrated gradients does not accept gradient")
            if metric is None:
                raise ValueError("integrated gradients requires metric")
        validate_pair(receiver, source)
        if (gradient is None) == (metric is None):
            raise ValueError("supply exactly one of gradient or metric")
        selected = selection_mask(receiver, mask)
        if estimator == "integrated_gradients":
            return self._integrated(receiver, source, metric, selected,
                                    32 if ig_steps is None else ig_steps)
        if metric is not None:
            with torch.enable_grad():
                point = receiver.detach().clone().requires_grad_(True)
                gradient = torch.autograd.grad(scalar_metric(metric, point), point)[0]
        validate_activation(gradient, "gradient")
        if gradient.shape != receiver.shape:
            raise ValueError("gradient and receiver must have exactly the same shape")
        if gradient.device != receiver.device or gradient.dtype != receiver.dtype:
            raise ValueError("gradient and receiver must share a device and dtype")
        # Difference, products and their sum use at least FP32 (FP64 is
        # preserved); reduced-precision rounding would bias the estimate.
        dtype = analysis_dtype(receiver, source)
        receiver_wide = receiver.to(dtype)
        delta = torch.where(selected, source.to(dtype) - receiver_wide, torch.zeros_like(receiver_wide))
        attribution = delta * gradient.to(dtype)
        return ProbeResult(
            method=self.name,
            tensors={"attribution": attribution, "estimated_effect": attribution.sum(),
                     "gradient": gradient, "delta": delta, "mask": selected},
            metadata={"approximation": "first_order", "gradient_at": "receiver",
                      "sign": "source_metric - receiver_metric", "analysis_dtype": str(dtype)},
        )

    def _integrated(self, receiver, source, metric, selected, steps):
        path = integrate_gradients(
            (receiver,), (source,), metric=lambda points: metric(points[0]),
            masks=(selected,), steps=steps,
        )
        return ProbeResult(
            method=self.name,
            tensors={
                "attribution": path.attributions[0], "estimated_effect": path.estimated_effect,
                "average_gradient": path.average_gradients[0], "delta": path.deltas[0],
                "mask": path.masks[0], "baseline_score": path.baseline_score,
                "intervention_score": path.intervention_score, "effect": path.effect,
                "completeness_error": path.completeness_error,
            },
            metadata={"approximation": "integrated_gradients", "ig_steps": steps,
                      "path": "simultaneous_linear_residual_activations", "quadrature": "trapezoid",
                      "sign": "source_metric - receiver_metric",
                      "analysis_dtype": str(path.attributions[0].dtype),
                      "metric_calls": steps + 1, "gradient_passes": steps + 1},
        )
