# Causal controls v2: visual inputs, shared gradients, and explicit IG

Date: 2026-11-29. Validated source update; package version unchanged.

## Goal

Provide an explicit choice between ordinary residual replacement and replacement
that also controls a model's declared downstream visual inputs. Support local
token masks as well as whole-sequence controls. Preserve original attribution
patching while removing repeated derivative runs, and expose integrated
gradients as an explicitly selected variant.

## Changes from the preceding local version

The local v1 candidate (`ef6d5b2`) added layer-specific applicability information,
a shared derivative replay, and an experimental `steps`-selected integration
option. This version replaces that experimental interface and adds actual
model-specific input control:

- `control_visual_bypass=False` preserves ordinary residual replacement.
  `True` also replaces declared extra inputs at the same selected positions.
- Qwen3-VL controls later DeepStack inputs. Gemma 4 controls remaining PLE and
  previously produced shared K/V used after the selected residual. Future K/V
  remains live. Layers with no remaining extra input are explicitly supported.
- `ResidualInput` extends the existing `ModelSpec`; nested `HookPoint` selectors
  extend the existing hook adapter. No alternate model runner or copied forward
  implementation is introduced.
- One logical shared state can name several consumption sites. The same selected
  value and gradient target serve all of them. Exact patching, first-order
  estimates, and IG use the same bindings and masks.
- Ordinary first-order attribution now uses **two forwards and one reverse
  pass**, including its receiver/source caches. The receiver gradient pass also
  supplies the detached receiver cache; the old duplicate forward is removed.
- `estimator="integrated_gradients"` explicitly enables IG; `ig_steps` selects
  intervals, defaulting to 32. First-order mode rejects `ig_steps`. The unshipped
  `steps`/`quadrature` attribution interface is removed, keeping one trapezoidal
  integration rule. Existing EAP-IG's public `steps` interface is unchanged.
- Residual IG and activation-space EAP-IG share one numerical integration helper.
  Different-shaped residual, PLE, and K/V inputs move together along one path.
- Controlled estimates return total `token_scores`, `residual_token_scores`, and
  `bypass_token_scores`. Mixed analysis dtypes retain the wider precision.
  IG's returned total and `completeness_error` use the same aggregation.
- `describe()` reports supported control layers and attribution estimators.
  Guides cover both modes, and the Qwen3-VL guide includes a complete local-shirt
  image/question example. Nested-hook tests are included in CI discovery.

Pretrained regression scripts and logs are archived separately; the library
contains the implementation and focused regression tests.

## Expected behavior and acceptance criteria

1. With control disabled, original replacement and first-order scores are
   preserved. No model parameters or existing gradient buffers are modified.
2. Self-replacement is a no-op. Local masks modify only selected entries at each
   declared path; they do not silently become whole-image replacements.
3. Aligned complete-state controls reproduce source outputs on supported model
   configurations. Missing declarations or incompatible tensor layouts fail.
4. Shared K/V is counted once, with gradients accumulated from its consumers.
   The derivatives of joint replacements match independent manual replays.
5. IG's final state and measured effect equal the corresponding exact patch.
   Numerical integration error is reported rather than hidden or automatically
   retried with more intervals.
6. Hooks and training flags are restored after successful and failed calls.

## Validation

- Main Transformers 5.3/PyTorch 2.6 CPU suite: **784 passed, 32 skipped,
  759 subtests passed**. The separate Gemma runtime and optional checks account
  for skips. Existing attention-applicability warnings remain.
- Isolated Transformers 5.5.4 Gemma suite: **30 tests passed**, including six-layer
  shared-K/V controls, an empty early-layer input declaration, local masks,
  multiple consumers, independent derivatives, and IG endpoints.
- Source distribution and wheel build succeeded; `twine check` passed. Packaged
  Python sources match this checkout. Package version metadata was not changed.
- Kernel controls cover coupled inputs, mixed FP32/FP64 accumulation, reduced
  precision replay, exact extreme-valued endpoints, invalid configurations,
  masks, and unchanged parameter gradient buffers.

### Cached pretrained Qwen3-VL-2B regression

One report image, GQA 07302654, with the original question and complete candidate
answer `yellow`; aligned RGB128 gray reference. CPU FP32, frozen parameters,
six threads, 40 visual tokens and 58 sequence positions. This is a correctness
and execution-cost check, not a dataset-wide evaluation.

| Check | Observed result |
| --- | --- |
| Controlled all-token replacement at layers 0, 1, 2 | All-logit source difference exactly 0 |
| Self-replacement | Effect exactly 0 |
| Local four-token mask vs independent native hooks | All-logit difference exactly 0 |
| Optimized vs independent per-layer first-order replay | Warm-up token-score difference 0; both timed comparisons passed |
| Three-layer old replay | 5 forwards / 3 gradient calls; warm times 14.171, 12.994 s |
| Optimized ordinary first-order | 2 forwards / 1 gradient call; warm times 5.010, 4.862 s |
| Ratio of warm medians | 2.752x for this CPU case |
| Controlled IG, four intervals | Measured endpoint -1.191713 nats, exactly matching its actual patch |
| IG estimate and integration difference | -1.016637 nats; +0.175077 nats (four intervals did not establish convergence) |

The four-token regression mask is a structural test region, not an object-box
claim. The documented shirt example separately uses the dataset's bbox.
Pretrained Gemma, quantization, sharding, and cached generation were not tested
in this revision. The Gemma evidence uses native randomly initialized models.

Local reproducibility artifacts:
`/data/gexinh/project/gexin/vlmprobe_causal_control_20261129/`
contains `pretrained_regression.py`, `pretrained_results.json`, its terminal log,
and `PRETRAINED_REGRESSION.md`. The JSON records model/image identity and an
explicit completion flag. Main suite and package logs are in
`/tmp/vlmprobe-causal-control-*.log`.

## Review entry points

- [Activation patching](../methods/activation_patching.md)
- [Attribution patching and IG](../methods/attribution_patching.md)
- [Qwen3-VL local image/question example](../models/qwen3_vl.md#compare-a-local-visual-replacement)
- [Gemma 4](../models/gemma4.md)
- [Adapter input declarations](../ADAPTERS.md#residual-input-controls)

This source update does not create a package release or upload to PyPI.
