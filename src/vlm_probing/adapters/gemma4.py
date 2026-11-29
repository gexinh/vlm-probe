"""Native Gemma 4 image/text contracts, audited against Transformers 5.5.4.

Keep this version boundary separate from the existing Transformers 5.3 adapters.
Shared K/V must work without a decode cache; 5.5.0 does not preserve that path.
"""
from importlib.metadata import version

import torch

from .hf_attention import install_eager_taps
from .spec import CapabilityError, ModelSpec, ResidualInput, TokenLayout
from .torch import HookPoint, ModelReadout, TorchModelAdapter


MODEL_CONTRACTS = {
    ("transformers.models.gemma4.modeling_gemma4", "Gemma4ForConditionalGeneration"):
        "model.language_model",
    ("transformers.models.gemma4.modeling_gemma4", "Gemma4ForCausalLM"): "model",
}


class Gemma4Adapter(TorchModelAdapter):
    """Image/text execution only; do not silently classify audio/video as text."""

    def run(self, inputs, **kwargs):
        config = self.model.config
        if any(inputs.get(key) is not None for key in (
            "input_features", "input_features_mask", "pixel_values_videos", "video_position_ids",
        )):
            raise CapabilityError("Gemma 4 adapter supports image/text only; audio/video inputs are not audited")
        ids = inputs.get("input_ids")
        if ids is not None:
            for field in ("audio_token_id", "video_token_id"):
                token = getattr(config, field, None)
                if token is not None and (ids == token).any():
                    raise CapabilityError("Gemma 4 adapter supports image/text only; audio/video tokens are not audited")
        types = inputs.get("mm_token_type_ids")
        if types is not None and ((types != 0) & (types != 1)).any():
            raise CapabilityError("Gemma 4 adapter supports image/text mm_token_type_ids only (0 or 1)")
        # Without types, native eval silently drops the bidirectional vision mask.
        if (types is None and inputs.get("pixel_values") is not None
                and config.get_text_config().use_bidirectional_attention == "vision"):
            raise CapabilityError("Gemma 4 vision-bidirectional checkpoints require mm_token_type_ids with images")
        return super().run(inputs, **kwargs)


def make_adapter(model):
    installed = version("transformers")
    # The optional extra pins this exact patch release. Reject newer runtimes
    # until their native execution paths have been validated independently.
    if installed != "5.5.4":
        raise CapabilityError(
            f"Gemma 4 adapters require transformers 5.5.4, got {installed}; "
            "install vlmprobe[gemma4] in a separate environment"
        )
    prefix = MODEL_CONTRACTS[(type(model).__module__, type(model).__name__)]
    decoder = model.get_submodule(prefix)
    # In 5.5.4 this flag leaves native masks causal, so the contract would be false.
    if decoder.config.use_bidirectional_attention == "all":
        raise CapabilityError("Gemma 4 use_bidirectional_attention='all' is not audited: native masks stay causal")
    multimodal = type(model).__name__ == "Gemma4ForConditionalGeneration"
    sites, residuals, heads = {}, {}, {}
    attentions, scores, supports = {}, {}, {}
    layers = decoder.layers
    for i, layer in enumerate(layers):
        residuals[i] = f"residual.{i}"
        following = f"{prefix}.layers.{i + 1}" if i + 1 < len(layers) else f"{prefix}.norm"
        # Capture after the whole block: post-attention/feed-forward RMSNorm,
        # per-layer input branch and layer_scalar have all been applied.
        sites[residuals[i]] = HookPoint(following, kind="input", selector=0)
        path = f"{prefix}.layers.{i}.self_attn"
        heads[i] = f"heads.{i}"
        sites[heads[i]] = HookPoint(f"{path}.o_proj", kind="input", selector=0)
        if install_eager_taps(layer.self_attn):
            attentions[i], scores[i], supports[i] = f"attention.{i}", f"scores.{i}", f"support.{i}"
            sites[attentions[i]] = HookPoint(f"{path}._probe_probs")
            sites[scores[i]] = HookPoint(f"{path}._probe_scores")
            sites[supports[i]] = HookPoint(f"{path}._probe_support")
    sites["embeddings"] = HookPoint(f"{prefix}.layers.0", kind="input", selector=0)

    def layout(inputs):
        ids = inputs.get("input_ids")
        if ids is None or ids.ndim != 2:
            raise CapabilityError("Gemma 4 auto layout requires input_ids; supply ProbeInputs(layout=...) otherwise")
        mask = inputs.get("attention_mask")
        valid = torch.ones_like(ids, dtype=torch.bool) if mask is None else mask.bool()
        if valid.shape != ids.shape:
            raise CapabilityError("Gemma 4 auto layout requires a 2D attention_mask aligned with input_ids")
        visual = (ids == model.config.image_token_id) if multimodal else torch.zeros_like(valid)
        return TokenLayout(valid, visual & valid, token_ids=ids)

    def project_heads(i, hidden):
        attention = layers[i].self_attn
        count = decoder.config.num_attention_heads
        values = hidden.reshape(*hidden.shape[:2], count, attention.head_dim)
        weight = attention.o_proj.weight.reshape(attention.o_proj.out_features, count, attention.head_dim)
        return torch.einsum("bthd,ohd->btho", values, weight)

    def output_transform(logits):
        cap = decoder.config.final_logit_softcapping
        if cap is not None:
            return torch.tanh(logits / cap) * cap
        return logits

    shared = [i for i, layer in enumerate(layers) if layer.self_attn.is_kv_shared_layer]
    last_stream_kv_layer = shared[0] - 1 if shared else None
    per_layer_inputs = bool(decoder.config.hidden_size_per_layer_input)
    residual_inputs = {}
    ple_sites, kv_sites = {}, {}
    if per_layer_inputs:
        for consumer in range(1, len(layers)):
            site = f"per_layer_input.{consumer}"
            sites[site] = HookPoint(f"{prefix}.layers.{consumer}", kind="input", selector=1)
            ple_sites[consumer] = site
    for consumer in shared:
        producer = layers[consumer].self_attn.kv_shared_layer_index
        for component, offset in (("key", 0), ("value", 1)):
            name = f"shared_kv.{producer}.{component}"
            site = f"{name}.to.{consumer}"
            sites[site] = HookPoint(
                f"{prefix}.layers.{consumer}.self_attn", kind="input",
                selector=("shared_kv_states", producer, offset),
            )
            kv_sites.setdefault((producer, name), []).append((consumer, site))
    for layer in range(len(layers) - 1):
        remaining = {
            f"per_layer_input.{consumer}": ResidualInput((site,))
            for consumer, site in ple_sites.items() if consumer > layer
        }
        for (producer, name), consumers in kv_sites.items():
            # Only state produced before the residual cut bypasses it. Future
            # K/V must be recomputed from the intervened stream, not frozen.
            if producer <= layer:
                reads = tuple(site for consumer, site in consumers if consumer > layer)
                if reads:
                    remaining[name] = ResidualInput(reads, layout="kv")
        # An empty declaration confirms that this cut has no already-produced
        # bypass state; it differs from an unknown or unsupported control.
        if per_layer_inputs or shared:
            residual_inputs[layer] = remaining
    mixed_attention = decoder.config.use_bidirectional_attention == "vision"
    notes = (
        f"Gemma 4 image/text or text-only forwards; Transformers {installed}; uncached full sequence.",
        "Residual i follows the entire decoder block, including per-layer inputs and layer_scalar.",
        "Readout applies the native final RMSNorm, LM head and configured logit soft-capping.",
        "Lens logits at every layer pass through the same soft cap: large raw logits saturate, compressing margins, and low-precision values can tie.",
        "Embedding capture follows scaled text embeddings and image merge; cosine EmbedLens uses the native vocabulary directions.",
        "Eager attention taps expose actual masked scores, structural support and consumed probabilities, including shared-K/V layers.",
        "Projected heads sum to the bias-free o_proj output BEFORE post_attention_layernorm; they are not additive residual writes.",
        "IOI path patching and fixed-scale head logit attribution are not declared: post-attention normalization couples heads, and K/V may be shared.",
        "MJ-Lens, token-weighted Beyond Intuition and edge-level EAP-IG require additional explicit contracts.",
        "Attention propagation describes the native local/global masks; vision blocks may attend bidirectionally. It does not establish spatial faithfulness.",
        "Audio, video, MoE checkpoints, automatic image grids, quantization, sharding and compiled execution are not validated.",
    )
    if per_layer_inputs:
        notes += ("Per-layer inputs derive from merged input embeddings and enter every block outside the residual stream; residual-only replacement leaves those inputs unchanged. Controlled replacement includes their remaining consumers.",)
    if mixed_attention:
        notes += ("Mixed attention: sliding layers allow bidirectional visual blocks while text and global attention remain causal. Ordinary Jacobian Lens is not declared because its causal-continuation estimator does not cover this mask.",)
    if shared:
        notes += (f"Layers from {shared[0]} reuse stored K/V: residual-only edits from layer {last_stream_kv_layer} cannot reach other positions, and propagation methods stop at layer {last_stream_kv_layer}. Controlled replacement also edits previously produced K/V at all remaining shared consumers.",)
    spec = ModelSpec(
        residuals=residuals, heads=heads, embeddings="embeddings",
        input_embeddings=decoder.embed_tokens.weight, layout=layout, project_heads=project_heads,
        attentions=attentions, attention_scores=scores, attention_supports=supports,
        editable_attention=set(attentions),
        alignment_keys=("image_position_ids", "position_ids", "mm_token_type_ids"),
        forward_defaults={"use_cache": False, "return_dict": True}, notes=notes,
        causal_attention=None if mixed_attention else True,
        attention_pattern="mixed" if mixed_attention else "causal",
        last_stream_kv_layer=last_stream_kv_layer,
        residual_bypass=per_layer_inputs or bool(shared),
        residual_inputs=residual_inputs,
    )
    model_id = getattr(model.config, "_name_or_path", "") or type(model).__name__
    return Gemma4Adapter(
        model, sites, model_id=model_id, spec=spec,
        readout=ModelReadout(model.lm_head, norm=decoder.norm, output_transform=output_transform),
    )
