"""Differentiate one native model replay at several residual sites."""

import torch

from ..causal.base import scalar_metric
from ..core.precision import analysis_dtype
from ..core.types import ForwardTrace
from .common import evaluate


def residual_gradients(probe, inputs, sites, metric, layout=None):
    """Return a detached receiver trace and its gradients in one forward/backward.

    A clone makes each hook value a distinct differentiation target, including
    consecutive identity modules that otherwise return the same tensor. Frozen
    prefixes acquire a gradient leaf on that clone. Later clones keep their
    connection to earlier sites, so all requested derivatives include the live
    downstream computation. No model parameters or caller-owned tensors need
    their gradient settings changed.
    """
    sites = tuple(dict.fromkeys(sites))

    def differentiable_copy(value):
        point = value.clone()
        return point if point.requires_grad else point.requires_grad_(True)

    with torch.enable_grad():
        trace = probe._run(
            inputs, capture=sites, grad=True,
            interventions={site: differentiable_copy for site in sites},
        )

        if layout is None:
            layout = probe._layout(inputs, trace.logits)

        def objective(logits):
            scores = evaluate(metric, logits, layout)
            return scores.to(analysis_dtype(scores)).sum()

        score = scalar_metric(objective, trace.logits)
        gradients = torch.autograd.grad(
            score, tuple(trace.activations[site] for site in sites),
        )
    detached = ForwardTrace(trace.logits.detach(),
                            {site: value.detach() for site, value in trace.activations.items()},
                            trace.metadata)
    return detached, {site: gradient.detach() for site, gradient in zip(sites, gradients)}
