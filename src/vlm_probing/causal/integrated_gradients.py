"""Shared integration of a simultaneous path through editable tensor inputs."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ..core.precision import analysis_difference, analysis_dtype
from .base import scalar_metric, selection_mask, validate_pair


@dataclass(frozen=True)
class IntegratedGradientsResult:
    """Per-input path allocations and the measured joint endpoint effect."""

    attributions: tuple[Tensor, ...]
    average_gradients: tuple[Tensor, ...]
    deltas: tuple[Tensor, ...]
    masks: tuple[Tensor, ...]
    baseline_score: Tensor
    intervention_score: Tensor
    estimated_effect: Tensor
    effect: Tensor
    completeness_error: Tensor


def integrate_gradients(
    receiver: tuple[Tensor, ...],
    source: tuple[Tensor, ...],
    *,
    metric: Callable[[tuple[Tensor, ...]], Tensor],
    masks: tuple[Tensor | None, ...] | None = None,
    steps: int = 32,
) -> IntegratedGradientsResult:
    """Integrate one joint activation path with the trapezoidal rule.

    Each tuple item is an independently editable input of ``metric``. Items
    may differ in shape, native dtype and device; each source matches its
    receiver. All selected inputs move at the same alpha. A shared state used
    by several consumers belongs in this tuple once, with ``metric`` routing
    that value to every consumer. The caller defines that computation graph.

    ``steps`` counts intervals: the metric and all input gradients are evaluated
    together at ``steps + 1`` points, including exact masked endpoints. Replay
    stays in native dtype; differences and accumulation use at least FP32 and
    preserve FP64. Existing tensor/parameter gradient buffers are untouched.
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    if not isinstance(receiver, tuple) or not isinstance(source, tuple):
        raise TypeError("receiver and source must be tuples of tensors")
    if not receiver or len(receiver) != len(source):
        raise ValueError("receiver and source require the same nonzero number of tensors")
    if masks is None:
        masks = (None,) * len(receiver)
    elif not isinstance(masks, tuple):
        raise TypeError("masks must be a tuple or None")
    if len(masks) != len(receiver):
        raise ValueError("provide one mask per input tensor")
    if not callable(metric):
        raise TypeError("metric must be callable")
    if torch.is_inference_mode_enabled():
        raise ValueError("integrated gradients cannot run inside torch.inference_mode()")

    selected, baselines, deltas, endpoints, gradient_sums = [], [], [], [], []
    for original, donor, mask in zip(receiver, source, masks):
        validate_pair(original, donor)
        active = selection_mask(original, mask)
        baseline = original.detach().to(analysis_dtype(original, donor))
        delta = torch.where(active, donor.detach().to(baseline.dtype) - baseline,
                            torch.zeros_like(baseline))
        if not torch.isfinite(delta).all():
            raise ValueError("activation difference must be finite in analysis precision")
        selected.append(active)
        baselines.append(baseline)
        deltas.append(delta)
        endpoints.append(torch.where(active, donor.detach(), original.detach()))
        gradient_sums.append(torch.zeros_like(baseline))

    endpoint_scores = []
    with torch.enable_grad():
        for index in range(steps + 1):
            values = receiver if index == 0 else endpoints if index == steps else tuple(
                (baseline + (index / steps) * delta).to(original.dtype)
                for original, baseline, delta in zip(receiver, baselines, deltas)
            )
            points = tuple(value.detach().clone().requires_grad_(True) for value in values)
            if any(not torch.isfinite(point).all() for point in points):
                raise ValueError("interpolation produced nonfinite activation values")
            score = scalar_metric(metric, points)
            gradients = torch.autograd.grad(score, points)
            if any(not torch.isfinite(gradient).all() for gradient in gradients):
                raise ValueError("metric produced nonfinite gradients on the path")
            weight = .5 if index in (0, steps) else 1.
            for accumulated, gradient in zip(gradient_sums, gradients):
                accumulated.add_(gradient.detach().to(accumulated.dtype), alpha=weight)
            if index in (0, steps):
                endpoint_scores.append(score.detach())

    averages = tuple(total / steps for total in gradient_sums)
    attributions = tuple(torch.where(mask, delta * gradient, torch.zeros_like(delta))
                         for mask, delta, gradient in zip(selected, deltas, averages))
    if any(not torch.isfinite(value).all() for value in (*averages, *attributions)):
        raise ValueError("integrated gradients produced nonfinite analysis values")
    baseline_score, intervention_score = endpoint_scores
    dtype = analysis_dtype(*attributions)
    estimated = torch.zeros((), dtype=dtype, device=baseline_score.device)
    for attribution in attributions:
        estimated = estimated + attribution.to(dtype).sum().to(estimated.device)
    if not torch.isfinite(estimated):
        raise ValueError("integrated gradients produced a nonfinite total")
    effect = analysis_difference(intervention_score, baseline_score)
    return IntegratedGradientsResult(
        attributions=attributions, average_gradients=averages, deltas=tuple(deltas),
        masks=tuple(selected), baseline_score=baseline_score,
        intervention_score=intervention_score, estimated_effect=estimated,
        effect=effect, completeness_error=estimated - effect,
    )
