"""Explicit sequence semantics and model capabilities for the public API."""
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor


class CapabilityError(ValueError):
    """The adapter cannot provide the computation requested by a method."""


@dataclass
class TokenLayout:
    """Masks use the model's expanded sequence coordinates, including padding.

    Without ``prompt``, all valid positions are treated as prompt positions.
    Set it explicitly when inputs include a teacher-forced answer. ``token_ids``
    is optional but required by sequence scoring and automatic pair alignment.
    """

    valid: Tensor
    visual: Tensor | None = None
    prompt: Tensor | None = None
    token_ids: Tensor | None = None

    def checked(self, shape, device) -> "TokenLayout":
        values = {}
        for name in ("valid", "visual", "prompt"):
            value = getattr(self, name)
            if value is not None:
                if not isinstance(value, Tensor) or value.dtype != torch.bool or tuple(value.shape) != tuple(shape):
                    raise ValueError(f"layout.{name} must be boolean {tuple(shape)}")
                values[name] = value.to(device)
        if "valid" not in values:
            raise ValueError("layout.valid is required")
        valid = values["valid"]
        if not valid.any(-1).all():
            raise ValueError("each sequence must have at least one valid token")
        for name in ("visual", "prompt"):
            if name in values and (values[name] & ~valid).any():
                raise ValueError(f"layout.{name} selects padding")
        ids = self.token_ids
        if ids is not None:
            if not isinstance(ids, Tensor) or ids.dtype != torch.long or tuple(ids.shape) != tuple(shape):
                raise ValueError("layout.token_ids must be aligned long token IDs")
            ids = ids.to(device)
        return TokenLayout(**values, token_ids=ids)

    def select(self, tokens="all") -> Tensor:
        valid = self.valid
        if isinstance(tokens, str):
            if tokens == "all":
                result = valid.clone()
            elif tokens in {"visual", "text"}:
                if self.visual is None:
                    raise CapabilityError("visual/text selection requires an explicit visual token layout")
                result = self.visual if tokens == "visual" else valid & ~self.visual
            elif tokens in {"last_prompt", "prediction"}:
                prompt = valid if self.prompt is None else self.prompt
                if not prompt.any(-1).all():
                    raise ValueError("each example needs a prompt token")
                index = torch.arange(valid.shape[1], device=valid.device).expand_as(valid)
                last = index.masked_fill(~prompt, -1).max(-1).values
                result = torch.zeros_like(valid).scatter_(1, last[:, None], True)
                if tokens == "prediction":
                    # At generation step t the model predicts from the context's
                    # last token and subsequent generated positions. Replaying
                    # these positions preserves prior causal steering history.
                    result = result | (valid & ~prompt)
            else:
                raise ValueError(f"unknown token selector {tokens!r}")
        elif isinstance(tokens, Tensor) and tokens.dtype == torch.bool:
            if tokens.shape != valid.shape:
                raise ValueError("token mask must match the expanded sequence")
            result = tokens.to(valid.device)
        else:
            positions = [tokens] if isinstance(tokens, int) else list(tokens)
            if not positions or any(type(p) is not int or not 0 <= p < valid.shape[1] for p in positions):
                raise ValueError("token positions must be nonnegative expanded-sequence indices")
            result = torch.zeros_like(valid)
            result[:, positions] = True
        if (result & ~valid).any():
            raise ValueError("token selector includes padding")
        if not result.any():
            raise ValueError("token selection is empty")
        return result


@dataclass
class ProbeInputs:
    """Native model kwargs plus optional explicit expanded-token metadata."""

    kwargs: Mapping[str, Any]
    layout: TokenLayout | None = None


@dataclass(frozen=True)
class HeadSite:
    """An editable head axis, flattened [B,T,H*D] or explicit [B,T,H,D].

    Counts describe the physical tensor: Q uses query heads; K/V use KV heads
    in grouped-query attention. No projection or dimension inference is applied.
    """

    site: str
    heads: int
    head_dim: int

    def __post_init__(self):
        if not isinstance(self.site, str) or not self.site:
            raise ValueError("HeadSite.site must be a nonempty hook name")
        if any(type(n) is not int or n < 1 for n in (self.heads, self.head_dim)):
            raise ValueError("HeadSite heads and head_dim must be positive integers")

    def view(self, value: Tensor) -> Tensor:
        if value.ndim == 3 and value.shape[-1] == self.heads * self.head_dim:
            return value.reshape(*value.shape[:2], self.heads, self.head_dim)
        if value.ndim == 4 and value.shape[-2:] == (self.heads, self.head_dim):
            return value
        raise ValueError(f"{self.site!r} must be [B,T,{self.heads * self.head_dim}] "
                         f"or [B,T,{self.heads},{self.head_dim}], got {tuple(value.shape)}")


@dataclass(frozen=True)
class ResidualInput:
    """One independently replaceable input, possibly read at several sites.

    Layouts are expanded sequence [B,T,D], packed visual [N,D], or K/V
    [B,H,T,D]. Multiple sites share a single replacement and gradient target.
    """

    sites: tuple[str, ...]
    layout: str = "sequence"

    def __post_init__(self):
        if (not isinstance(self.sites, tuple) or not self.sites
                or any(not isinstance(s, str) or not s for s in self.sites)
                or len(set(self.sites)) != len(self.sites)):
            raise ValueError("ResidualInput.sites must be distinct nonempty hook names")
        if self.layout not in ("sequence", "packed_visual", "kv"):
            raise ValueError("ResidualInput.layout must be sequence, packed_visual, or kv")

    def mask(self, selected, layout, value):
        """Map expanded token selection to the declared physical tensor."""
        selected = selected.to(value.device)
        shape = tuple(layout.valid.shape)
        if self.layout == "sequence" and value.ndim == 3 and tuple(value.shape[:2]) == shape:
            return selected[..., None]
        if self.layout == "kv" and value.ndim == 4 and (value.shape[0], value.shape[2]) == shape:
            return selected[:, None, :, None]
        if self.layout == "packed_visual" and layout.visual is not None:
            visual = layout.visual.to(value.device)
            if value.ndim == 2 and value.shape[0] == int(visual.sum()):
                return selected[visual][:, None]
        raise CapabilityError(f"{self.layout} residual input does not match the token layout")

    def token_scores(self, attribution, layout):
        if self.layout == "sequence":
            return attribution.sum(-1)
        if self.layout == "kv":
            return attribution.sum((1, 3))
        scores = attribution.new_zeros(layout.valid.shape)
        scores[layout.visual.to(scores.device)] = attribution.sum(-1)
        return scores


@dataclass
class MJSpec:
    """Audited MJ-Lens transport sites and output dictionaries.

    ``sources[i]`` is the input to decoder block i; ``final`` is the input to
    the model's final RMS normalization. These indices deliberately differ
    from the ordinary, post-block ``ModelSpec.residuals`` convention. Visual
    code IDs belong to ``visual_head``'s codebook, not the text vocabulary.
    """

    sources: dict[int, str]
    final: str
    norm: Callable[[Tensor], Tensor]
    text_unembedding: Tensor
    norm_gain: Tensor
    visual_head: torch.nn.Module | None = None
    decode_visual_codes: Callable[[Tensor], Tensor] | None = None

    def validate(self):
        if (not isinstance(self.sources, dict) or not self.sources
                or any(type(i) is not int or i < 0 for i in self.sources)
                or any(not isinstance(site, str) or not site for site in self.sources.values())):
            raise ValueError("MJSpec.sources requires nonnegative block-input indices and hook names")
        if not isinstance(self.final, str) or not self.final:
            raise ValueError("MJSpec.final must name the final norm input hook")
        if not callable(self.norm):
            raise TypeError("MJSpec.norm must be callable")
        if (not isinstance(self.text_unembedding, Tensor)
                or not self.text_unembedding.is_floating_point()
                or self.text_unembedding.ndim != 2 or not self.text_unembedding.numel()):
            raise ValueError("MJSpec.text_unembedding must be a floating [vocabulary, hidden] tensor")
        if (not isinstance(self.norm_gain, Tensor) or not self.norm_gain.is_floating_point()
                or self.norm_gain.ndim != 1
                or self.norm_gain.shape[0] != self.text_unembedding.shape[1]):
            raise ValueError("MJSpec.norm_gain must be a floating vector matching the readout hidden width")
        if self.visual_head is not None and not isinstance(self.visual_head, torch.nn.Module):
            raise TypeError("MJSpec.visual_head must be a torch.nn.Module or None")
        if self.decode_visual_codes is not None and not callable(self.decode_visual_codes):
            raise TypeError("MJSpec.decode_visual_codes must be callable or None")


@dataclass
class ModelSpec:
    """Site names reference an adapter's hook table; no shape-based inference.

    Head sites must produce [B,T,H,D_residual], or ``project_heads`` must convert
    them to that space. Attention sites are [B,H,Q,K]. Only names explicitly in
    ``editable_attention`` may be used for probability interventions. ``edges``
    declares independently replaceable messages, not arbitrary node caches.
    """

    residuals: dict[int, str]
    attentions: dict[int, str] = field(default_factory=dict)
    attention_scores: dict[int, str] = field(default_factory=dict)
    heads: dict[int, str] = field(default_factory=dict)
    embeddings: str | None = None
    input_embeddings: Tensor | None = None
    layout: Callable[[Mapping[str, Any]], TokenLayout] | None = None
    project_heads: Callable[[int, Tensor], Tensor] | None = None
    linear_readout: Callable[[Tensor], tuple[Tensor, Tensor, bool]] | None = None
    editable_attention: set[int] = field(default_factory=set)
    edges: dict[str, str] = field(default_factory=dict)
    # Metadata compared before automatic aligned patching (e.g. visual grids).
    alignment_keys: tuple[str, ...] = ()
    forward_defaults: dict[str, Any] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    # Explicit IOI path controls. Output sites must cover every decoder layer.
    path_heads: dict[int, HeadSite] = field(default_factory=dict)
    path_qkv: dict[int, dict[str, HeadSite]] = field(default_factory=dict)
    path_final: str | None = None
    # Classification logits and representation vectors have no sequence axis;
    # token masks still describe the captured patch/token sequence.
    output_kind: str = "language"
    # Beyond Intuition's token weights need pre-LN inputs and projected V, not A@V.
    attention_inputs: dict[int, str] = field(default_factory=dict)
    attention_values: dict[int, str] = field(default_factory=dict)
    project_values: Callable[[int, Tensor], Tensor] | None = None
    # Actual allowed attention pairs, independent of numerically zero probabilities.
    # Support sites produce boolean [B or 1,H or 1,Q,K]; True denotes an available edge.
    attention_supports: dict[int, str] = field(default_factory=dict)

    # Explicit architectural fact; None leaves a custom adapter's mask semantics unknown.
    # Append fields to preserve existing positional ModelSpec construction.
    causal_attention: bool | None = None
    mj: MJSpec | None = None
    # Last layer whose attention reads K/V from the residual stream; later layers
    # reuse stored K/V. None means every layer reads its own stream.
    last_stream_kv_layer: int | None = None
    # Later blocks consume state that bypasses the residual stream, such as
    # per-layer inputs or stored K/V, so replacing one residual is not a restoration.
    residual_bypass: bool = False
    # A mixed mask cannot be summarized by the causal_attention boolean. None
    # retains the legacy declaration; e.g. causal text with bidirectional image
    # blocks is explicitly mixed, with causal_attention left as None.
    attention_pattern: str | None = None
    # Specific residual sites with later external inputs, e.g. early DeepStack
    # injections. Add to the global residual_bypass declaration without widening
    # its boolean contract. Keep appended to preserve positional construction.
    residual_bypass_layers: frozenset[int] = field(default_factory=frozenset)
    # A complete declaration of the remaining inputs for each residual cut.
    # An empty mapping explicitly declares that no additional input is needed.
    residual_inputs: dict[int, dict[str, ResidualInput]] = field(default_factory=dict)

    def validate(self, sites):
        if self.causal_attention is not None and type(self.causal_attention) is not bool:
            raise TypeError("spec.causal_attention must be bool or None")
        if self.attention_pattern is not None:
            if not isinstance(self.attention_pattern, str):
                raise TypeError("spec.attention_pattern must be str or None")
            if self.attention_pattern not in {"causal", "bidirectional", "mixed"}:
                raise ValueError("spec.attention_pattern must be causal, bidirectional, mixed or None")
            expected = {"causal": True, "bidirectional": False, "mixed": None}[self.attention_pattern]
            if self.causal_attention is not None and self.causal_attention is not expected:
                raise ValueError(f"spec.attention_pattern={self.attention_pattern!r} contradicts "
                                 f"spec.causal_attention={self.causal_attention!r}")
        if type(self.residual_bypass) is not bool:
            raise TypeError("spec.residual_bypass must be bool")
        if not isinstance(self.residual_bypass_layers, frozenset):
            raise TypeError("spec.residual_bypass_layers must be a frozenset of residual layer indices")
        if any(type(i) is not int or i < 0 or i not in self.residuals
               for i in self.residual_bypass_layers):
            raise ValueError("spec.residual_bypass_layers must contain nonnegative residual layer indices")
        if self.last_stream_kv_layer is not None and (
                type(self.last_stream_kv_layer) is not int or self.last_stream_kv_layer not in self.residuals):
            raise ValueError("spec.last_stream_kv_layer must be a residual layer index or None")
        if not self.residuals or any(type(k) is not int or k < 0 for k in self.residuals):
            raise ValueError("spec.residuals requires nonnegative layer indices")
        if self.output_kind not in {"language", "classification", "representation"}:
            raise ValueError("output_kind must be language, classification or representation")
        mappings = (self.residuals, self.attentions, self.attention_scores, self.heads, self.edges,
                    self.attention_inputs, self.attention_values, self.attention_supports)
        names = {name for mapping in mappings for name in mapping.values()}
        if not isinstance(self.residual_inputs, dict):
            raise TypeError("spec.residual_inputs must be a dictionary")
        for layer, inputs in self.residual_inputs.items():
            if type(layer) is not int or layer not in self.residuals or not isinstance(inputs, dict):
                raise ValueError("residual_inputs must map residual layers to named inputs")
            seen = {self.residuals[layer]}
            for name, point in inputs.items():
                if not isinstance(name, str) or not name or name == "residual" or not isinstance(point, ResidualInput):
                    raise ValueError("residual_inputs requires named ResidualInput declarations")
                if seen.intersection(point.sites):
                    raise ValueError("residual inputs must use disjoint hook sites")
                seen.update(point.sites)
                names.update(point.sites)
        if self.embeddings is not None:
            names.add(self.embeddings)
        for mapping in (self.path_heads, *self.path_qkv.values()):
            if any(not isinstance(value, HeadSite) for value in mapping.values()):
                raise TypeError("path hook declarations must use HeadSite")
            names.update(value.site for value in mapping.values())
        if self.path_final is not None:
            names.add(self.path_final)
        if self.mj is not None:
            if not isinstance(self.mj, MJSpec):
                raise TypeError("spec.mj must be MJSpec or None")
            self.mj.validate()
            names.update(self.mj.sources.values())
            names.add(self.mj.final)
        missing = names - set(sites)
        if missing:
            raise ValueError(f"spec references unknown hook sites: {sorted(missing)}")
        if not self.editable_attention <= self.attentions.keys():
            raise ValueError("editable attention layers must declare probability sites")
        if not self.attention_supports.keys() <= self.attentions.keys():
            raise ValueError("attention support layers must declare probability sites")
        for mapping in (self.attentions, self.attention_scores, self.heads,
                        self.attention_inputs, self.attention_values):
            if not mapping.keys() <= self.residuals.keys():
                raise ValueError("attention/head layer indices must exist in residuals")
        for mapping in (self.path_heads, self.path_qkv):
            if not mapping.keys() <= self.residuals.keys():
                raise ValueError("path layer indices must exist in residuals")
        if any(set(mapping) - {"q", "k", "v"} for mapping in self.path_qkv.values()):
            raise ValueError("path_qkv kinds must be q, k, or v")
        path_outputs = [value.site for value in self.path_heads.values()]
        path_inputs = [value.site for mapping in self.path_qkv.values() for value in mapping.values()]
        path_sites = [*path_outputs, *path_inputs]
        if self.path_final is not None:
            path_sites.append(self.path_final)
        if len(path_sites) != len(set(path_sites)):
            raise ValueError("path output, Q/K/V, and final residual sites must be distinct")
