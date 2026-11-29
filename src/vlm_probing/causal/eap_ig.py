"""Integrated-gradient scoring on caller-defined computational edges."""

from collections.abc import Sequence

from torch import Tensor

from ..core.types import ProbeResult
from .base import BaseCausal, Runner, validate_pair
from .integrated_gradients import integrate_gradients


class EAPIG(BaseCausal):
    """Score actual computation edges along a straight edge-activation path.

    ``receiver`` and ``source`` have shape ``[edges, ...]``. Each named edge must
    be an independently replaceable message at a destination in the caller's
    computation graph. ``metric(edge_messages)`` must replay that graph and
    return a scalar. Ordinary node caches or correlations do not define edges.

    This kernel uses simultaneous interpolation in *edge activation space* and
    a trapezoidal gradient integral. It does not extract a transformer circuit,
    implement the original repository's input-embedding path, or validate edge
    identities on behalf of the caller. Exact edge knockout remains necessary
    to evaluate the circuit selected from these attribution scores.
    """

    name = "eap_ig"

    def run(
        self,
        receiver: Tensor,
        source: Tensor,
        *,
        edge_names: Sequence[str],
        metric: Runner,
        steps: int = 32,
        mask: Tensor | None = None,
    ) -> ProbeResult:
        validate_pair(receiver, source)
        if receiver.ndim == 0 or receiver.shape[0] == 0:
            raise ValueError("edge activations require a nonempty leading edge axis")
        if isinstance(edge_names, (str, bytes)):
            raise TypeError("edge_names must be a sequence of edge identifiers")
        names = tuple(edge_names)
        if len(names) != receiver.shape[0] or any(not isinstance(n, str) or not n for n in names):
            raise ValueError("provide one nonempty name per computational edge")
        if len(set(names)) != len(names):
            raise ValueError("computational edge names must be unique")
        if not isinstance(steps, int) or isinstance(steps, bool) or steps < 1:
            raise ValueError("steps must be a positive integer")
        path = integrate_gradients(
            (receiver,), (source,), metric=lambda points: metric(points[0]),
            masks=(mask,), steps=steps,
        )
        attribution = path.attributions[0]
        edge_scores = attribution.reshape(receiver.shape[0], -1).sum(dim=-1)
        return ProbeResult(
            method=self.name,
            tensors={"attribution": attribution, "edge_scores": edge_scores,
                     "average_gradient": path.average_gradients[0], "delta": path.deltas[0],
                     "baseline_score": path.baseline_score, "intervention_score": path.intervention_score,
                     "effect": path.effect, "completeness_error": path.completeness_error},
            metadata={"edge_names": list(names), "steps": steps,
                      "path": "simultaneous_linear_edge_activations",
                      "quadrature": "trapezoid", "sign": "source_metric - receiver_metric",
                      "analysis_dtype": str(attribution.dtype),
                      "graph_provider": "caller", "masked_source_endpoint": mask is not None},
        )
