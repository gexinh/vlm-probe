# Qwen3-VL

[Home](../../README.md) / [Models](README.md) / Qwen3-VL

Example checkpoint: [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct).
Native class: `Qwen3VLForConditionalGeneration`. Install `python -m pip install "vlmprobe[transformers,visualization]"`. The example uses one GPU; choose float32 for CPU execution.

## Load and probe

```python
from io import BytesIO
from urllib.request import urlopen
import os
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor
from vlmprobe import Prober, visualization as viz

model_id = "Qwen/Qwen3-VL-2B-Instruct"
model_id = os.environ.get("VLM_PROBING_MODEL", model_id)
device = os.environ.get("VLM_PROBING_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
model = AutoModelForImageTextToText.from_pretrained(
    model_id, dtype=dtype, device_map={"": device},
    attn_implementation="eager",
).eval()
processor = AutoProcessor.from_pretrained(model_id)
probe = Prober(model, processor)

# A bundled GQA input photo; replace this URL with your own image.
image_url = "https://raw.githubusercontent.com/gexinh/vlm-probing/main/demos/assets/images/2341576.jpg"
with urlopen(image_url, timeout=30) as response:
    image = Image.open(BytesIO(response.read())).convert("RGB")

messages = [{"role": "user", "content": [
    {"type": "image"},
    {"type": "text", "text": "What is in this image?"},
]}]
prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True,
)
inputs = probe.prepare(
    prompt=prompt, image=image, device=device,
)
# Keep integer token/grid fields intact; match floating image tensors to the model.
for key, value in inputs.kwargs.items():
    if isinstance(value, torch.Tensor) and value.is_floating_point():
        inputs.kwargs[key] = value.to(dtype=dtype)

capabilities = probe.describe()["methods"]
for name, capability in capabilities.items():
    print(name, capability["available"], capability["sites"], capability["missing"])

# This is one method example, not the list of methods supported by this model.
available = capabilities["lens.logit"]["sites"]
layers = list(dict.fromkeys([available[0], available[len(available) // 2], available[-1]]))
result = probe.lens.logit(layers=layers, tokens="last_prompt").run(inputs)
print(result.tensors["positions"], result.tensors["logits"].shape)
# Inspect the final readout's top token across these layers, without assuming a label.
target_id = int(result.tensors["logits"][-1, 0].argmax())
print("Target token:", target_id, repr(processor.tokenizer.decode([target_id])))
ax = viz.plot_lens_heatmap(result, target_token_id=target_id)
ax.figure.savefig("model-lens.png", bbox_inches="tight")
result.save("model-lens-result")
```

The same `probe.lens`, `probe.attention`, and `probe.causal` factories apply to
this model. The single Logit Lens call above only verifies the loaded binding;
it does not limit the model to that method. Follow the [method guides](../methods/README.md)
for complete training, target-score, paired-input and plotting examples, or the
[shared model workflow](README.md#use-any-supported-method) to switch methods.
`describe()` reports supported operations, not the presence of trained lens artifacts.
Pass the complete native processor dictionary to `.run(...)` if inputs are already prepared.
The downloaded photo is an illustrative input, not a benchmark evaluation.

## Compare a local visual replacement

Continue after the loading example above. This uses the same bundled GQA photo
(question 07302654) and its shirt box `[264, 33, 57, 89]` in the original
500-by-333 image. A gray image supplies reference activations; only tokens whose
grid cells overlap the shirt box are selected. Qwen's still-image resize preserves
the normalized box coordinates in this example.

```python
from vlmprobe.geometry import visual_grid

model.requires_grad_(False)
photo = image.copy()
photo.thumbnail((256, 192))
gray = Image.new("RGB", photo.size, (128, 128, 128))
messages = [{"role": "user", "content": [
    {"type": "image"}, {"type": "text", "text": "Is the shirt black or yellow?"},
]}]
prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def prepare_pair_image(picture, suffix=""):
    values = dict(processor(text=[prompt + suffix], images=[picture],
                            return_tensors="pt", min_pixels=128 * 128,
                            max_pixels=256 * 192))
    return {key: value.to(device=device, dtype=dtype) if value.is_floating_point()
            else value.to(device) for key, value in values.items()}


receiver = prepare_pair_image(photo, "yellow")
source = prepare_pair_image(gray, "yellow")
prompt_ids = prepare_pair_image(photo)["input_ids"]
start = prompt_ids.shape[1]
assert torch.equal(receiver["input_ids"][:, :start], prompt_ids)
answer_ids = receiver["input_ids"][0, start:]
assert answer_ids.numel() > 0


def answer_score(logits):
    prediction = logits[0, start - 1:receiver["input_ids"].shape[1] - 1]
    return prediction.log_softmax(-1).gather(-1, answer_ids[:, None]).sum()


grid = visual_grid(probe, receiver)["grids"][0]
rows, columns = grid["grid_shape"]
region = torch.zeros_like(receiver["input_ids"], dtype=torch.bool)
x0, y0, x1, y1 = 264 / 500, 33 / 333, 321 / 500, 122 / 333
for index, (batch, token) in enumerate(grid["positions"]):
    row, column = divmod(index, columns)
    if (column / columns < x1 and (column + 1) / columns > x0
            and row / rows < y1 and (row + 1) / rows > y0):
        region[batch, token] = True
assert region.any()

# Each layer is a separate intervention. Early layers have remaining DeepStack inputs.
selected_layers = [0, 1, 2]
for control in (False, True):
    settings = dict(layers=selected_layers, tokens=region, control_visual_bypass=control)
    exact = probe.causal.patch(**settings).run(receiver, source=source, metric=answer_score)
    first = probe.causal.attribute(**settings).run(receiver, source=source, metric=answer_score)
    print("Control visual bypass:", control)
    print("Measured:", exact.tensors["effect"].tolist())
    print("First order:", first.tensors["estimated_effect"].tolist())

# IG is optional and more expensive; begin with one layer.
settings = dict(layers=[0], tokens=region, control_visual_bypass=True)
ig = probe.causal.attribute(**settings, estimator="integrated_gradients", ig_steps=8).run(
    receiver, source=source, metric=answer_score)
print("IG estimate:", ig.tensors["estimated_effect"].tolist())
print("Measured endpoint:", ig.tensors["effect"].tolist())
print("Integration difference:", ig.tensors["completeness_error"].tolist())
ig.save("qwen3-visual-control-ig")
```

The score is the complete candidate answer's log probability. The selected
replacement uses the same region in both modes; enabling control additionally
changes the corresponding later DeepStack inputs. These values are separate
interventions, so they need not be equal.

## Adapter behavior

Residual layer `i` is captured after its DeepStack visual addition, at the next decoder block's input or the final norm's input. Capturing the decoder block output alone would omit that addition.

When the vision encoder supplies `K` DeepStack features, the decoder adds them
after blocks `0` through `K - 1` (bounded by decoder depth). Their vision-block
indices select the features; they are not decoder injection indices.

`probe.causal.patch` and `probe.causal.attribute` default to
`control_visual_bypass=False`: replacing residual `i < K - 1` keeps later
visual additions from the receiver, even when all tokens are replaced. This
residual-only intervention need not reproduce source logits. These early layers
produce a warning and appear in
`result.metadata["applicability"]["restoration_incomplete_layers"]`.

Set `control_visual_bypass=True` to replace the residual and the remaining
DeepStack features from the same source run:

```python
method = probe.causal.patch(
    layers=[0], tokens="all", control_visual_bypass=True,
)
# Run with aligned prepared inputs: method.run(inputs, source=source, metric=metric).
```

With all valid tokens selected, matching text, positions and image grids, and
uncached evaluation, this covers the inputs needed to restore the source
continuation. A visual-token or bbox mask selects the corresponding positions
in both the residual and later DeepStack features; unselected positions remain
live in the receiver. Such a regional edit does not promise whole-source
restoration. With one injection, or after the last injection, no additional
DeepStack input needs replacement.

Attribution uses the same replacement scope. Its independent
`estimator="integrated_gradients"` option averages gradients along the joint
replacement path; `ig_steps` controls its integration intervals. Keeping
`estimator="first_order"` uses the default local gradient estimate. See the
[attribution guide](../methods/attribution_patching.md) for scores and cost.

Profiles and head lenses inspect language self-attention. Rollout/relevance summarize those attention paths; they do not model the extra DeepStack injection edges. Image grids are included in clean/corrupt alignment checks.

The eager adapter supplies editable pre-softmax scores and consumed attention
probabilities. Knockout, temperature, reweighting, and ATTATTR therefore operate
on actual decoder computation. Original EAP-IG remains scoped to GPT-2; this
adapter does not supply an audited transformer-edge graph.

## Validation

Validated with a tiny randomly initialized instance including the real vision
path, and with the named pretrained checkpoint on eight fixed GQA/MMVP/VSR/
VisOnlyQA report cases. Readouts, attention attribution, real residual edits
and one complete paired-image path sweep are recorded in the
[technical report](https://github.com/gexinh/vlm-probing-report/blob/main/technical-report.pdf).

Native tiny-model controls also check multiple DeepStack injections, complete
source restoration with bypass control, regional masks, and gradients of the
configured joint replacement.

See the [architecture checks](../../examples/hf_model_matrix.py) and the
[official model implementation](https://github.com/huggingface/transformers/blob/v5.3.0/src/transformers/models/qwen3_vl/modeling_qwen3_vl.py).

Next: [method guides](../methods/README.md) and [metrics/calibration](../API.md).
