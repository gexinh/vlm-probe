"""Native Qwen3-VL auxiliary inputs are editable with aligned visual masks."""
from importlib.metadata import version
import importlib.util
import unittest
import warnings

import torch

from vlmprobe import Prober, TokenMargin
from vlm_probing.api.residual_applicability import ResidualInterventionWarning


HAS_V5 = (importlib.util.find_spec("transformers") is not None
          and version("transformers").split(".")[:2] == ["5", "3"])


def make_deepstack_model(indexes=(0, 2, 3)):
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration
    config = Qwen3VLConfig(
        text_config={"vocab_size": 40, "hidden_size": 16, "intermediate_size": 24,
                     "num_hidden_layers": 4, "num_attention_heads": 2,
                     "num_key_value_heads": 1, "head_dim": 8, "pad_token_id": 0,
                     "rope_parameters": {"rope_type": "default", "mrope_section": [1, 1, 2]}},
        vision_config={"depth": 4, "hidden_size": 16, "intermediate_size": 24,
                       "num_heads": 2, "patch_size": 2, "temporal_patch_size": 1,
                       "spatial_merge_size": 2, "out_hidden_size": 16,
                       "num_position_embeddings": 16, "deepstack_visual_indexes": list(indexes)},
        image_token_id=28, video_token_id=30, vision_start_token_id=27, vision_end_token_id=29,
    )
    config._attn_implementation = "eager"
    model = Qwen3VLForConditionalGeneration(config).eval().requires_grad_(False)
    # Mixed image/video order within a sequence exercises native packed ordering.
    inputs = {"input_ids": torch.tensor([[1, 27, 30, 29, 27, 28, 28, 29, 3]]),
              "attention_mask": torch.ones(1, 9, dtype=torch.long),
              "image_grid_thw": torch.tensor([[1, 2, 4]]),
              "video_grid_thw": torch.tensor([[1, 2, 2]]),
              "pixel_values": torch.randn(8, 12),
              "pixel_values_videos": torch.randn(4, 12)}
    return model, inputs


@unittest.skipUnless(HAS_V5, "native DeepStack checks require Transformers 5.3.x")
class QwenVisualInputTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(331)
        torch.set_num_threads(1)

    def test_bindings_capture_later_inputs_and_restore_native_source(self):
        model, receiver = make_deepstack_model()
        source = {**receiver, "pixel_values": -receiver["pixel_values"],
                  "pixel_values_videos": -receiver["pixel_values_videos"]}
        probe = Prober(model)
        self.assertEqual(set(probe.spec.residual_inputs), {0, 1})
        self.assertEqual(set(probe.spec.residual_inputs[0]), {"deepstack.1", "deepstack.2"})
        self.assertEqual(set(probe.spec.residual_inputs[1]), {"deepstack.2"})
        sites = [*probe.spec.residuals.values(), "deepstack.1", "deepstack.2"]
        donor = probe._run(source, capture=sites)
        original = probe._run(receiver)
        self.assertGreater((donor.logits - original.logits).abs().max().item(), 1e-5)
        for layer in range(4):
            site = probe.spec.residuals[layer]
            edits = {site: lambda _, value=donor.activations[site]: value}
            partial = probe._run(receiver, interventions=edits)
            if layer < 2:
                self.assertGreater((partial.logits - donor.logits).abs().max().item(), 1e-5)
            for binding in probe.spec.residual_inputs.get(layer, {}).values():
                self.assertEqual(binding.layout, "packed_visual")
                for name in binding.sites:
                    self.assertEqual(donor.activations[name].shape, (3, 16))
                    edits[name] = lambda _, value=donor.activations[name]: value
            restored = probe._run(receiver, interventions=edits)
            torch.testing.assert_close(restored.logits, donor.logits, atol=0, rtol=0)

    def test_local_visual_mask_preserves_other_injections_and_matches_native_hook(self):
        model, receiver = make_deepstack_model()
        source = {**receiver, "pixel_values": -receiver["pixel_values"],
                  "pixel_values_videos": -receiver["pixel_values_videos"]}
        probe = Prober(model)
        sites = ["residual.0", "deepstack.1", "deepstack.2"]
        original = probe._run(receiver, capture=sites)
        donor = probe._run(source, capture=sites)
        visual = probe.spec.layout(receiver).visual
        selected = torch.zeros_like(visual)
        selected[0, 5] = True  # First image token; video and second image token stay original.
        packed_mask = selected[visual][:, None]
        edits = {"residual.0": lambda value: torch.where(selected[..., None], donor.activations["residual.0"], value)}
        for site in sites[1:]:
            edits[site] = lambda value, site=site: torch.where(packed_mask, donor.activations[site], value)
        result = probe._run(receiver, capture=sites, interventions=edits)
        for site in sites[1:]:
            torch.testing.assert_close(result.activations[site][~packed_mask[:, 0]],
                                       original.activations[site][~packed_mask[:, 0]], atol=0, rtol=0)
            torch.testing.assert_close(result.activations[site][packed_mask[:, 0]],
                                       donor.activations[site][packed_mask[:, 0]], atol=0, rtol=0)

        def native_edit(module, args, kwargs):
            updated = dict(kwargs)
            values = list(kwargs["deepstack_visual_embeds"])
            for j in (1, 2):
                values[j] = torch.where(packed_mask, donor.activations[f"deepstack.{j}"], values[j])
            updated["deepstack_visual_embeds"] = values
            return args, updated

        handle = model.model.language_model.register_forward_pre_hook(native_edit, with_kwargs=True)
        try:
            expected = probe._run(receiver, interventions={"residual.0": edits["residual.0"]})
        finally:
            handle.remove()
        torch.testing.assert_close(result.logits, expected.logits, atol=0, rtol=0)
        torch.testing.assert_close(probe._run(receiver).logits, original.logits, atol=0, rtol=0)

    def test_single_injection_and_text_only_do_not_require_missing_inputs(self):
        for indexes in ((3,), (0, 2, 3)):
            model, _ = make_deepstack_model(indexes)
            probe = Prober(model)
            if len(indexes) == 1:
                self.assertFalse(probe.spec.residual_inputs)
            text = {"input_ids": torch.tensor([[1, 3, 4]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
            trace = probe._run(text, capture=["residual.0"])
            self.assertEqual(trace.logits.shape, (1, 3, 40))
            self.assertFalse(probe.spec.layout(text).visual.any())

    def test_public_full_replacement_restores_source_and_disabled_mode_keeps_residual_only(self):
        model, receiver = make_deepstack_model()
        source = {**receiver, "pixel_values": -receiver["pixel_values"],
                  "pixel_values_videos": -receiver["pixel_values_videos"]}
        probe, metric = Prober(model), TokenMargin(4, 5)
        layout = probe.spec.layout(receiver)
        donor = probe._run(source)
        original = probe._run(receiver)
        expected = metric.score(donor.logits, layout) - metric.score(original.logits, layout)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = probe.causal.patch(layers=[0, 1, 2], tokens="all", control_visual_bypass=True).run(
                receiver, source=source, metric=metric)
        self.assertFalse([w for w in caught if issubclass(w.category, ResidualInterventionWarning)])
        torch.testing.assert_close(result.tensors["effect"], expected.expand(3, 1), atol=0, rtol=0)
        with self.assertWarns(ResidualInterventionWarning):
            plain = probe.causal.patch(layers=[0, 1, 2], tokens="all", control_visual_bypass=False)
        result = plain.run(receiver, source=source, metric=metric)
        self.assertGreater((result.tensors["effect"][:2] - expected).abs().max().item(), 1e-6)
        torch.testing.assert_close(result.tensors["effect"][2], expected, atol=0, rtol=0)

    def test_public_masked_joint_gradient_and_ig_endpoints_match_actual_patch(self):
        model, receiver = make_deepstack_model()
        source = {**receiver, "pixel_values": -receiver["pixel_values"],
                  "pixel_values_videos": -receiver["pixel_values_videos"]}
        probe, metric = Prober(model), TokenMargin(4, 5)
        layout = probe.spec.layout(receiver)
        selected = torch.zeros_like(layout.valid)
        selected[0, 5] = True
        patch = probe.causal.patch(layers=[0], tokens=selected, control_visual_bypass=True).run(
            receiver, source=source, metric=metric)
        for estimator in ("first_order", "integrated_gradients"):
            options = {"ig_steps": 8} if estimator == "integrated_gradients" else {}
            result = probe.causal.attribute(layers=[0], tokens=selected, control_visual_bypass=True,
                                           estimator=estimator, **options).run(
                receiver, source=source, metric=metric)
            torch.testing.assert_close(result.tensors["token_scores"],
                                       result.tensors["residual_token_scores"] + result.tensors["bypass_token_scores"])
            self.assertEqual(result.tensors["token_scores"][0][~selected].abs().max().item(), 0.)
            self.assertGreater(result.tensors["bypass_token_scores"].abs().max().item(), 1e-8)
            if estimator == "integrated_gradients":
                torch.testing.assert_close(result.tensors["effect"], patch.tensors["effect"].sum(-1), atol=0, rtol=0)
            self.assertTrue(all(p.grad is None for p in model.parameters()))

        # Check the first-order result against the derivative of the actual
        # multi-input intervention parameter, not a copy of the API's gradient loop.
        names = ["residual.0", "deepstack.1", "deepstack.2"]
        original = probe._run(receiver, capture=names)
        donor = probe._run(source, capture=names)
        alpha = torch.tensor(0., requires_grad=True)
        masks = {"residual.0": selected[..., None],
                 "deepstack.1": selected[layout.visual][:, None],
                 "deepstack.2": selected[layout.visual][:, None]}
        edits = {name: (lambda value, name=name: value + alpha * torch.where(
            masks[name], donor.activations[name] - value, torch.zeros_like(value))) for name in names}
        output = probe._run(receiver, interventions=edits, grad=True)
        derivative, = torch.autograd.grad(metric.score(output.logits, layout).sum(), alpha)
        estimated = probe.causal.attribute(layers=[0], tokens=selected, control_visual_bypass=True).run(
            receiver, source=source, metric=metric)
        torch.testing.assert_close(estimated.tensors["estimated_effect"][0], derivative, atol=1e-7, rtol=1e-5)

    def test_public_self_patch_and_text_only_skip_absent_visual_inputs(self):
        model, inputs = make_deepstack_model()
        probe, metric = Prober(model), TokenMargin(4, 5)
        text = {"input_ids": torch.tensor([[1, 3, 4]]), "attention_mask": torch.ones(1, 3, dtype=torch.long)}
        for data in (inputs, text):
            with self.subTest(visual=data is inputs):
                patch = probe.causal.patch(layers=[0, 1, 2], tokens="all", control_visual_bypass=True).run(
                    data, source=data, metric=metric)
                self.assertEqual(patch.tensors["effect"].abs().max().item(), 0.)
                result = probe.causal.attribute(layers=[0], tokens="all", control_visual_bypass=True,
                                               estimator="integrated_gradients", ig_steps=2).run(
                    data, source=data, metric=metric)
                self.assertEqual(result.tensors["token_scores"].abs().max().item(), 0.)
                self.assertEqual(result.tensors["effect"].abs().max().item(), 0.)


if __name__ == "__main__":
    unittest.main()
