"""One-pass residual derivatives against independent replacement replays."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from tiny_model import TinyModel
from vlm_probing import HookPoint, ModelSpec, Prober, TokenLayout, TokenMargin, TorchModelAdapter
from vlm_probing.api.common import evaluate
from vlm_probing.api.residual_gradients import residual_gradients
from vlm_probing.core.precision import analysis_dtype

try:
    from transformers import GPT2Config, GPT2LMHeadModel
except ImportError:
    GPT2LMHeadModel = None

try:
    from transformers import Qwen3VLForConditionalGeneration
except ImportError:
    Qwen3VLForConditionalGeneration = None


def replacement_gradients(probe, inputs, sites, metric, layout):
    """Original per-site estimator, with each continuation replayed separately."""
    baseline = probe._run(inputs, capture=sites)
    gradients = {}
    for site in sites:
        with torch.enable_grad():
            point = baseline.activations[site].clone().requires_grad_(True)
            output = probe._run(inputs, interventions={site: lambda _: point}, grad=True)
            scores = evaluate(metric, output.logits, layout)
            score = scores.to(analysis_dtype(scores)).sum()
            gradients[site] = torch.autograd.grad(score, point)[0]
    return gradients


class AliasedResiduals(nn.Module):
    """Both identity sites naturally return the same input object."""

    def __init__(self, *, disconnect=False):
        super().__init__()
        self.first = nn.Identity()
        self.second = nn.Identity()
        self.disconnect = disconnect

    def forward(self, values):
        values = self.first(values)
        if self.disconnect:
            values = values.detach()
        return {"logits": self.second(values).square()}

    def probing_adapter(self):
        return TorchModelAdapter(
            self, {"first": HookPoint("first"), "second": HookPoint("second")},
            spec=ModelSpec({0: "first", 1: "second"}),
        )


class ResidualGradientTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(31)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def assert_gradients_match(self, probe, inputs, metric):
        sites = list(probe.spec.residuals.values())
        layout = probe._layout(inputs, probe._run(inputs).logits)
        for selection in (sites, sites[:1], sites[-1:], list(reversed(sites))):
            with self.subTest(sites=selection):
                expected = replacement_gradients(probe, inputs, selection, metric, layout)
                with torch.no_grad():
                    _, actual = residual_gradients(probe, inputs, selection, metric, layout)
                self.assertEqual(list(actual), selection)
                for site in selection:
                    torch.testing.assert_close(actual[site], expected[site], rtol=2e-5, atol=1e-7)
                    self.assertFalse(actual[site].requires_grad)

    def test_tiny_model_all_and_subset_gradients_for_trainable_and_frozen_parameters(self):
        inputs = {"input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
                  "image_tokens": torch.randn(2, 2, 6)}
        for frozen in (False, True):
            with self.subTest(frozen=frozen):
                model = TinyModel().requires_grad_(not frozen)
                self.assert_gradients_match(Prober(model), inputs, TokenMargin(4, 5))

    def test_one_native_forward_preserves_logits_parameter_gradients_and_hook_state(self):
        model = TinyModel()
        probe = Prober(model)
        inputs = {"input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
                  "image_tokens": torch.randn(2, 2, 6)}
        sites = list(probe.spec.residuals.values())
        model.layers[1].eval()
        for index, parameter in enumerate(model.parameters()):
            parameter.requires_grad_(index % 2 == 0)
            if index % 3 == 0:
                parameter.grad = torch.full_like(parameter, 7)
        flags = [parameter.requires_grad for parameter in model.parameters()]
        buffers = [parameter.grad for parameter in model.parameters()]
        before = [None if value is None else value.clone() for value in buffers]
        modes = [module.training for module in model.modules()]
        expected = probe._run(inputs).logits
        layout = probe._layout(inputs, expected)
        observed = []
        handle = model.register_forward_hook(
            lambda _module, _args, output: observed.append(output["logits"].detach().clone()))
        hooks = [(tuple(module._forward_hooks), tuple(module._forward_pre_hooks))
                 for module in model.modules()]
        try:
            _, result = residual_gradients(probe, inputs, sites, TokenMargin(4, 5), layout)
            self.assertEqual(len(observed), 1)
            self.assertEqual(set(result), set(sites))
            torch.testing.assert_close(observed[0], expected, rtol=0, atol=0)
            self.assertEqual(flags, [parameter.requires_grad for parameter in model.parameters()])
            self.assertEqual(modes, [module.training for module in model.modules()])
            self.assertEqual(hooks, [(tuple(module._forward_hooks), tuple(module._forward_pre_hooks))
                                     for module in model.modules()])
            for parameter, buffer, value in zip(model.parameters(), buffers, before):
                self.assertIs(parameter.grad, buffer)
                if value is not None:
                    torch.testing.assert_close(parameter.grad, value, rtol=0, atol=0)
        finally:
            handle.remove()

    def test_one_gradient_replay_replaces_a_replay_per_selected_site(self):
        model = TinyModel().requires_grad_(False)
        probe = Prober(model)
        inputs = {"input_ids": torch.tensor([[1, 2, 3]]), "image_tokens": torch.randn(1, 2, 6)}
        sites = list(probe.spec.residuals.values())
        layout = probe._layout(inputs, probe._run(inputs).logits)
        modes = []
        handle = model.register_forward_pre_hook(
            lambda _module, _args: modes.append(torch.is_grad_enabled()))
        try:
            expected = replacement_gradients(probe, inputs, sites, TokenMargin(4, 5), layout)
            self.assertEqual(modes, [False] + [True] * len(sites))
            modes.clear()
            with patch("torch.autograd.grad", wraps=torch.autograd.grad) as differentiate:
                _, actual = residual_gradients(probe, inputs, sites, TokenMargin(4, 5), layout)
            self.assertEqual(modes, [True])
            self.assertEqual(differentiate.call_count, 1)
            for site in sites:
                torch.testing.assert_close(actual[site], expected[site])
        finally:
            handle.remove()

    def test_aliasing_identity_sites_and_duplicate_requested_site(self):
        probe = Prober(AliasedResiduals())
        values = torch.tensor([[[1., -2.], [3., -4.]]])
        layout = TokenLayout(torch.ones(values.shape[:2], dtype=torch.bool))
        for sites in (["first", "second"], ["second", "first"], ["first", "first", "second"]):
            with self.subTest(sites=sites):
                _, actual = residual_gradients(probe, {"values": values}, sites, lambda x: x.sum(), layout)
                for gradient in actual.values():
                    torch.testing.assert_close(gradient, 2 * values, rtol=0, atol=0)
        self.assertFalse(values.requires_grad)

    def test_disconnected_selected_site_raises_and_restores_model_state(self):
        model = AliasedResiduals(disconnect=True)
        probe = Prober(model)
        inputs = {"values": torch.ones(1, 2, 3)}
        layout = TokenLayout(torch.ones(1, 2, dtype=torch.bool))
        with self.assertRaisesRegex(RuntimeError, "not have been used"):
            residual_gradients(probe, inputs, ["first", "second"], lambda x: x.sum(), layout)
        self.assertTrue(model.training)
        self.assertFalse(probe.adapter._active)
        self.assertTrue(all(not module._forward_hooks and not module._forward_pre_hooks
                            for module in model.modules()))

    def test_metric_errors_keep_existing_validation(self):
        probe = Prober(AliasedResiduals())
        inputs = {"values": torch.ones(1, 2, 3)}
        layout = TokenLayout(torch.ones(1, 2, dtype=torch.bool))
        cases = ((lambda x: x.detach().sum(), "differentiable with respect to its input"),
                 (lambda x: x.sum() * float("inf"), "finite scalar or \\[batch\\] tensor"),
                 (lambda x: x, "finite scalar or \\[batch\\] tensor"))
        for metric, error in cases:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                residual_gradients(probe, inputs, ["first", "second"], metric, layout)
            self.assertFalse(probe.adapter._active)
            self.assertTrue(all(not module._forward_hooks and not module._forward_pre_hooks
                                for module in probe.model.modules()))

    def test_half_precision_batch_objective_is_summed_after_promotion(self):
        probe = Prober(AliasedResiduals())
        values = torch.full((2, 1, 1), 200., dtype=torch.float16)
        layout = TokenLayout(torch.ones(2, 1, dtype=torch.bool))
        _, gradients = residual_gradients(probe, {"values": values}, ["first", "second"],
                                       lambda logits: logits[:, 0, 0], layout)
        for gradient in gradients.values():
            self.assertEqual(gradient.dtype, torch.float16)
            torch.testing.assert_close(gradient, torch.full_like(values, 400.), rtol=0, atol=0)

    @unittest.skipIf(GPT2LMHeadModel is None, "optional transformers dependency")
    def test_native_gpt2_three_layer_gradients(self):
        config = GPT2Config(n_layer=3, n_head=2, n_embd=8, vocab_size=23,
                            n_positions=12, attn_pdrop=0, resid_pdrop=0, embd_pdrop=0,
                            _attn_implementation="eager")
        model = GPT2LMHeadModel(config).eval().requires_grad_(False)
        inputs = {"input_ids": torch.tensor([[1, 2, 3], [4, 5, 0]]),
                  "attention_mask": torch.tensor([[1, 1, 1], [1, 1, 0]])}
        self.assert_gradients_match(Prober(model), inputs, TokenMargin(4, 5))

    @unittest.skipIf(Qwen3VLForConditionalGeneration is None, "optional Qwen3-VL dependency")
    def test_native_qwen3_vl_three_layers_with_deepstack(self):
        from hf_model_matrix import make_model

        seed_model, inputs = make_model("qwen3_vl")
        config = seed_model.config
        config.text_config.num_hidden_layers = 3
        config.vision_config.deepstack_visual_indexes = [0, 1]
        model = Qwen3VLForConditionalGeneration(config).eval().requires_grad_(False)
        self.assert_gradients_match(Prober(model), inputs, TokenMargin(4, 5))


if __name__ == "__main__":
    unittest.main()
