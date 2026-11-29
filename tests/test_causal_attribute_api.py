"""Public residual attribution controls against actual replacement measurements."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from tiny_model import TinyModel
from vlmprobe import Prober, TokenMargin


class AttributeAPITests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(43)
        self.model = TinyModel().double().requires_grad_(False)
        self.probe = Prober(self.model)
        self.inputs = {"input_ids": torch.tensor([[1, 2, 7], [4, 3, 8]]),
                       "image_tokens": torch.randn(2, 2, 6, dtype=torch.float64)}
        self.source = {**self.inputs, "image_tokens": self.inputs["image_tokens"] * 0.4}
        self.metric = TokenMargin(3, 9)

    def test_default_keeps_first_order_outputs_and_uses_one_gradient_forward(self):
        calls = []
        run = self.probe._run

        def counted(*args, **kwargs):
            calls.append(bool(kwargs.get("grad", False)))
            return run(*args, **kwargs)

        self.probe._run = counted
        result = self.probe.causal.attribute(tokens="visual").run(
            self.inputs, source=self.source, metric=self.metric)
        self.assertEqual(calls, [True, False])
        self.assertEqual(set(result.tensors), {"token_scores", "estimated_effect"})
        self.assertEqual(result.tensors["token_scores"].shape, (2, 2, 5))
        self.assertEqual(result.tensors["estimated_effect"].shape, (2,))
        self.assertEqual(result.metadata["actual_forward_passes"], 2)
        for item in result.metadata["layer_results"]:
            self.assertEqual(item["approximation"], "first_order")
        self.assertFalse(result.tensors["token_scores"][:, :, 2:].any())
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in self.model.parameters()))

    def test_path_endpoint_is_same_intervention_as_measured_patch(self):
        for selector in ("visual", "all", [0, 3]):
            with self.subTest(selector=selector):
                patch = self.probe.causal.patch(tokens=selector).run(
                    self.inputs, source=self.source, metric=self.metric)
                path = self.probe.causal.attribute(tokens=selector, estimator="integrated_gradients", ig_steps=32).run(
                    self.inputs, source=self.source, metric=self.metric)
                torch.testing.assert_close(path.tensors["effect"], patch.tensors["effect"].sum(-1))
                torch.testing.assert_close(
                    path.tensors["baseline_score"], patch.tensors["baseline_score"].sum(-1))
                torch.testing.assert_close(
                    path.tensors["intervention_score"], patch.tensors["intervention_score"].sum(-1))
                torch.testing.assert_close(
                    path.tensors["estimated_effect"],
                    path.tensors["token_scores"].sum(dim=(1, 2)))
                torch.testing.assert_close(
                    path.tensors["completeness_error"],
                    path.tensors["estimated_effect"] - path.tensors["effect"])
                self.assertLess(path.tensors["completeness_error"].abs().max().item(), 2e-4)
                self.assertEqual(path.metadata["actual_forward_passes"], 2 + 2 * 33)
                self.assertEqual(path.metadata["gradient_evaluations"], 2 * 33)

    def test_ig_replay_counts_include_endpoints(self):
        calls = []
        run = self.probe._run
        def counted(*args, **kwargs):
            calls.append(bool(kwargs.get("grad", False)))
            return run(*args, **kwargs)
        self.probe._run = counted
        result = self.probe.causal.attribute(
            layers=[0], tokens="all", estimator="integrated_gradients", ig_steps=3).run(
                self.inputs, source=self.source, metric=self.metric)
        self.assertEqual(len(calls), 6)
        self.assertEqual(sum(calls), 4)
        self.assertEqual(result.metadata["actual_forward_passes"], 6)
        self.assertEqual(result.metadata["gradient_evaluations"], 4)
        self.assertEqual(result.metadata["layer_results"][0]["quadrature"], "trapezoid")

    def test_self_source_has_exact_zero_effect_for_both_modes(self):
        for steps in (None, 4):
            with self.subTest(steps=steps):
                result = self.probe.causal.attribute(tokens="all", **({} if steps is None else {"estimator": "integrated_gradients", "ig_steps": steps})).run(
                    self.inputs, source=self.inputs, metric=self.metric)
                self.assertFalse(result.tensors["estimated_effect"].any())
                self.assertFalse(result.tensors["token_scores"].any())
                if steps is not None:
                    self.assertFalse(result.tensors["effect"].any())
                    self.assertFalse(result.tensors["completeness_error"].any())

    def test_invalid_factory_parameters_fail_without_any_model_execution(self):
        def forbidden(*args, **kwargs):
            raise AssertionError("invalid configuration executed a model")

        self.probe._run = forbidden
        for steps in (True, False, 0, -1, 2.0, "4"):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "ig_steps"):
                self.probe.causal.attribute(estimator="integrated_gradients", ig_steps=steps)
        for estimator in ("endpoints", "unknown", None, [], True):
            with self.subTest(estimator=estimator), self.assertRaisesRegex(ValueError, "estimator"):
                self.probe.causal.attribute(estimator=estimator)
        with self.assertRaisesRegex(ValueError, "requires estimator"):
            self.probe.causal.attribute(ig_steps=4)
        for control in (None, 1, "true"):
            with self.assertRaisesRegex(TypeError, "control_visual_bypass"):
                self.probe.causal.attribute(control_visual_bypass=control)
            with self.assertRaisesRegex(TypeError, "control_visual_bypass"):
                self.probe.causal.patch(control_visual_bypass=control)

    def test_alignment_and_metric_errors_leave_model_usable(self):
        different = {**self.source, "input_ids": self.source["input_ids"] + 1}
        method = self.probe.causal.attribute(estimator="integrated_gradients", ig_steps=2)
        with self.assertRaisesRegex(ValueError, "token IDs"):
            method.run(self.inputs, source=different, metric=self.metric)
        for steps in (None, 2):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "differentiable"):
                self.probe.causal.attribute(**({} if steps is None else {"estimator": "integrated_gradients", "ig_steps": steps})).run(
                    self.inputs, source=self.source, metric=lambda logits: logits.sum().detach())
        result = method.run(self.inputs, source=self.source, metric=self.metric)
        self.assertTrue(torch.isfinite(result.tensors["estimated_effect"]).all())
        self.assertFalse(self.probe.adapter._active)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_controlled_replacement_requires_declared_bypass_inputs_before_forward(self):
        from vlm_probing.adapters import CapabilityError

        def forbidden(*args, **kwargs):
            raise AssertionError("missing declarations executed a model")

        self.probe._run = forbidden
        self.probe.spec.residual_bypass_layers = frozenset({0})
        for factory in (self.probe.causal.patch, self.probe.causal.attribute):
            with self.subTest(factory=factory.__name__):
                with self.assertRaisesRegex(CapabilityError, "no input declarations.*0"):
                    factory(layers=[0], control_visual_bypass=True)
                # The final residual has no later input to declare.
                factory(layers=[1], control_visual_bypass=True)

    def test_invalid_replacement_declarations_are_rejected(self):
        from vlm_probing.adapters import ModelSpec, ResidualInput

        for sites in ((), ["auxiliary"], ("",), ("auxiliary", "auxiliary")):
            with self.subTest(sites=sites), self.assertRaisesRegex(ValueError, "sites"):
                ResidualInput(sites)
        with self.assertRaisesRegex(ValueError, "layout"):
            ResidualInput(("auxiliary",), layout="inferred")
        valid = ResidualInput(("auxiliary",))
        cases = (
            ({2: {"extra": valid}}, "residual layers"),
            ({0: {"residual": valid}}, "named ResidualInput"),
            ({0: {"extra": "auxiliary"}}, "named ResidualInput"),
            ({0: {"extra": ResidualInput(("hidden",))}}, "disjoint"),
            ({0: {"a": valid, "b": valid}}, "disjoint"),
            ({0: {"extra": ResidualInput(("missing",))}}, "unknown hook"),
        )
        for declarations, error in cases:
            with self.subTest(declarations=declarations), self.assertRaisesRegex(ValueError, error):
                ModelSpec({0: "hidden", 1: "final"}, residual_inputs=declarations).validate(
                    {"hidden", "final", "auxiliary"})

    def test_replacement_input_shapes_fail_instead_of_guessing_token_axes(self):
        from vlm_probing.adapters import CapabilityError, ResidualInput, TokenLayout

        layout = TokenLayout(torch.ones(1, 3, dtype=torch.bool),
                             torch.tensor([[True, False, True]]))
        selected = torch.tensor([[False, False, True]])
        cases = (
            ("sequence", torch.zeros(1, 2, 4)),
            ("kv", torch.zeros(1, 3, 2, 4)),
            ("packed_visual", torch.zeros(3, 4)),
        )
        for kind, value in cases:
            with self.subTest(layout=kind), self.assertRaisesRegex(CapabilityError, "token layout"):
                ResidualInput(("auxiliary",), kind).mask(selected, layout, value)

    def test_joint_attribution_keeps_wider_auxiliary_precision_and_consistent_error(self):
        from vlm_probing.adapters import HookPoint, ModelSpec, ResidualInput, TokenLayout, TorchModelAdapter

        class MixedPrecisionModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.hidden = torch.nn.Identity()
                self.auxiliary = torch.nn.Identity()
                self.final = torch.nn.Identity()

            def forward(self, input_ids, hidden, auxiliary):
                return self.final(self.hidden(hidden).double() + self.auxiliary(auxiliary))

        def layout(inputs):
            valid = torch.ones_like(inputs["input_ids"], dtype=torch.bool)
            return TokenLayout(valid, valid, token_ids=inputs["input_ids"])

        model = MixedPrecisionModel()
        spec = ModelSpec(
            {0: "hidden", 1: "final"}, layout=layout,
            residual_bypass_layers=frozenset({0}),
            residual_inputs={0: {"auxiliary": ResidualInput(("auxiliary",))}},
        )
        adapter = TorchModelAdapter(model, {name: HookPoint(name)
                                          for name in ("hidden", "auxiliary", "final")}, spec=spec)
        probe = Prober(model, adapter=adapter)
        receiver = {"input_ids": torch.tensor([[1]]), "hidden": torch.zeros(1, 1, 1),
                    "auxiliary": torch.zeros(1, 1, 1, dtype=torch.float64)}
        source = {**receiver, "hidden": torch.full((1, 1, 1), -2**24, dtype=torch.float32),
                  "auxiliary": torch.full((1, 1, 1), 2**24 + 1, dtype=torch.float64)}
        metric = lambda logits: logits.sum()
        exact = probe.causal.patch(layers=[0], tokens="all", control_visual_bypass=True).run(
            receiver, source=source, metric=metric)
        self.assertEqual(exact.tensors["effect"].item(), 1.)
        for estimator in ("first_order", "integrated_gradients"):
            with self.subTest(estimator=estimator):
                options = {"ig_steps": 2} if estimator == "integrated_gradients" else {}
                result = probe.causal.attribute(layers=[0], tokens="all", control_visual_bypass=True,
                                               estimator=estimator, **options).run(
                    receiver, source=source, metric=metric)
                self.assertEqual(result.tensors["estimated_effect"].item(), 1.)
                self.assertEqual(result.tensors["token_scores"].dtype, torch.float64)
                self.assertEqual(result.tensors["bypass_token_scores"].item(), 2**24 + 1)
                torch.testing.assert_close(result.tensors["token_scores"],
                                           result.tensors["residual_token_scores"]
                                           + result.tensors["bypass_token_scores"], rtol=0, atol=0)
                if estimator == "integrated_gradients":
                    torch.testing.assert_close(result.tensors["completeness_error"],
                                               result.tensors["estimated_effect"]
                                               - result.tensors["effect"], rtol=0, atol=0)
                    self.assertEqual(result.tensors["completeness_error"].item(), 0.)


if __name__ == "__main__":
    unittest.main()
