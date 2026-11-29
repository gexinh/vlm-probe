"""Analytic precision regressions for causal kernels; no model downloads."""
import unittest
from unittest.mock import patch

import torch

from vlm_probing.causal import EAPIG, AttributionPatching
from vlm_probing.causal.integrated_gradients import integrate_gradients


def wide(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


class CausalIntegrationPrecisionTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def test_eap_ig_constant_gradient_completeness_across_dtypes_and_steps(self):
        # A linear metric has a constant gradient, so the exact attribution is
        # delta at every step count; this isolates accumulation from quadrature.
        values = [[1., -2., .5], [3., .25, -1.]]
        for dtype in (torch.bfloat16, torch.float32, torch.float64):
            receiver = torch.zeros(2, 3, dtype=dtype)
            source = torch.tensor(values, dtype=dtype)
            expected = torch.tensor(values, dtype=wide(dtype))
            tolerance = 1e-12 if dtype == torch.float64 else 2e-6
            for steps in (20, 64, 256, 512, 1024):
                with self.subTest(dtype=dtype, steps=steps):
                    seen = set()

                    def metric(edges):
                        seen.add(edges.dtype)
                        return edges.sum()

                    result = EAPIG().run(receiver, source, edge_names=["a->z", "b->z"],
                                         metric=metric, steps=steps)
                    torch.testing.assert_close(result.tensors["attribution"], expected,
                                               rtol=tolerance, atol=tolerance)
                    torch.testing.assert_close(result.tensors["edge_scores"], expected.sum(-1),
                                               rtol=tolerance, atol=tolerance)
                    for key in ("attribution", "edge_scores", "average_gradient", "delta"):
                        self.assertEqual(result.tensors[key].dtype, wide(dtype))
                    self.assertEqual(result.metadata["analysis_dtype"], str(wide(dtype)))
                    # Replayed messages stay in the caller's native dtype.
                    self.assertEqual(seen, {dtype})

    def test_eap_ig_path_endpoints_are_exact_receiver_and_source(self):
        # 1.0078125 - 256 is not representable in BF16; a native-dtype delta
        # would move the alpha=1 endpoint away from the source activation.
        receiver = torch.tensor([[256.]], dtype=torch.bfloat16)
        source = torch.tensor([[1.0078125]], dtype=torch.bfloat16)
        points = []

        def metric(edges):
            points.append(edges.detach().clone())
            return edges.double().sum()

        result = EAPIG().run(receiver, source, edge_names=["a->z"], metric=metric, steps=4)
        torch.testing.assert_close(points[0], receiver, rtol=0, atol=0)
        torch.testing.assert_close(points[-1], source, rtol=0, atol=0)
        self.assertEqual(result.tensors["intervention_score"].item(), 1.0078125)
        self.assertEqual(result.tensors["effect"].item(), 1.0078125 - 256)
        self.assertEqual(result.tensors["completeness_error"].item(), 0.0)

    def test_eap_ig_masked_entries_stay_at_receiver(self):
        receiver = torch.tensor([[256., 3.]], dtype=torch.bfloat16)
        source = torch.tensor([[1.0078125, 5.]], dtype=torch.bfloat16)
        points = []

        def metric(edges):
            points.append(edges.detach().clone())
            return edges.double().sum()

        result = EAPIG().run(receiver, source, edge_names=["a->z"], metric=metric,
                             mask=torch.tensor([[True, False]]), steps=4)
        self.assertTrue(all(point[0, 1].item() == 3. for point in points))
        self.assertEqual(result.tensors["edge_scores"].item(), 1.0078125 - 256)

    def test_attribution_patching_difference_and_sum_avoid_native_rounding(self):
        # BF16 rounds 1.0078125 - 256 to -255 and a 257-term unit sum to 256.
        cases = (
            (torch.tensor([256., 0.]), torch.tensor([1.0078125, 1.]), 1.0078125 - 256 + 1),
            (torch.zeros(257), torch.ones(257), 257.),
        )
        for receiver, source, expected in cases:
            for dtype in (torch.bfloat16, torch.float32, torch.float64):
                with self.subTest(dtype=dtype, size=receiver.numel()):
                    receiver_, source_ = receiver.to(dtype), source.to(dtype)
                    result = AttributionPatching().run(receiver_, source_,
                                                       gradient=torch.ones_like(receiver_))
                    effect = result.tensors["estimated_effect"]
                    self.assertEqual(effect.dtype, wide(dtype))
                    self.assertEqual(effect.item(), expected)
                    self.assertEqual(result.tensors["gradient"].dtype, dtype)
                    self.assertEqual(result.metadata["analysis_dtype"], str(wide(dtype)))

    def test_attribution_patching_metric_gradient_promotes_after_native_backward(self):
        receiver = torch.tensor([256., 0.], dtype=torch.bfloat16)
        source = torch.tensor([1.0078125, 1.], dtype=torch.bfloat16)
        seen = set()

        def metric(value):
            seen.add(value.dtype)
            return value.sum()

        result = AttributionPatching().run(receiver, source, metric=metric)
        self.assertEqual(seen, {torch.bfloat16})
        self.assertEqual(result.tensors["estimated_effect"].item(), 1.0078125 - 256 + 1)

    def test_joint_path_integrates_differently_shaped_inputs_together(self):
        receiver = (torch.tensor([[1., 7.]]), torch.tensor([[1.], [4.]], dtype=torch.float64))
        source = (torch.tensor([[2., 99.]]), torch.tensor([[2.], [88.]], dtype=torch.float64))
        masks = (torch.tensor([[True, False]]), torch.tensor([[True], [False]]))
        parameter = torch.nn.Parameter(torch.tensor(1., dtype=torch.float64))
        parameter.grad = torch.tensor(11., dtype=torch.float64)
        points = []

        def metric(values):
            points.append(tuple(value.detach().clone() for value in values))
            h, auxiliary = values
            # Both independent inputs interact in the same forward. Frozen
            # coordinates stay in the graph but are not replaced.
            return parameter * (h[0, 0] * auxiliary[0, 0] + h[0, 1] + auxiliary[1, 0])

        with patch("torch.autograd.grad", wraps=torch.autograd.grad) as reverse:
            result = integrate_gradients(receiver, source, masks=masks, metric=metric, steps=4)
        self.assertEqual(reverse.call_count, 5)
        self.assertTrue(all(len(call.args[1]) == 2 for call in reverse.call_args_list))
        self.assertEqual(len(points), 5)
        for index, (h, auxiliary) in enumerate(points):
            self.assertEqual(h.shape, receiver[0].shape)
            self.assertEqual(auxiliary.shape, receiver[1].shape)
            self.assertEqual(h.dtype, torch.float32)
            self.assertEqual(auxiliary.dtype, torch.float64)
            self.assertEqual(h[0, 0].item(), 1 + index / 4)
            self.assertEqual(auxiliary[0, 0].item(), 1 + index / 4)
            self.assertEqual(h[0, 1].item(), 7.)
            self.assertEqual(auxiliary[1, 0].item(), 4.)
        torch.testing.assert_close(result.attributions[0], torch.tensor([[1.5, 0.]]))
        torch.testing.assert_close(result.attributions[1], torch.tensor([[1.5], [0.]], dtype=torch.float64))
        self.assertEqual(result.estimated_effect.dtype, torch.float64)
        self.assertEqual(result.estimated_effect.item(), 3.)
        self.assertEqual(result.effect.item(), 3.)
        self.assertEqual(result.completeness_error.item(), 0.)
        self.assertEqual(parameter.grad.item(), 11.)
        self.assertTrue(all(value.grad is None for value in (*receiver, *source)))

    def test_shared_state_gradient_accumulates_all_consumers_once(self):
        receiver, source = (torch.ones(1), torch.ones(2, 1)), (torch.full((1,), 2.), torch.full((2, 1), 2.))

        def metric(values):
            h, shared = values
            # The same auxiliary state is read by two paths; it is one input,
            # not two independently replaced copies in the integration tuple.
            return (h * shared).sum() + (h * shared).sum()

        result = integrate_gradients(receiver, source, metric=metric, steps=3)
        torch.testing.assert_close(result.attributions[0], torch.tensor([6.]))
        torch.testing.assert_close(result.attributions[1], torch.full((2, 1), 3.))
        self.assertAlmostEqual(result.estimated_effect.item(), 12.)
        self.assertEqual(result.effect.item(), 12.)

    def test_joint_integrator_validates_each_input_and_mask_before_replay(self):
        r, s = (torch.zeros(2),), (torch.ones(2),)

        def forbidden(values):
            self.fail("invalid input must fail before replay")

        cases = (
            (([], [], {}), TypeError),
            (((), (), {}), ValueError),
            ((r, s + s, {}), ValueError),
            ((r, s, {"masks": []}), TypeError),
            ((r, s, {"masks": ()}), ValueError),
            ((r, s, {"masks": (torch.ones(2),)}), TypeError),
            ((r, s, {"masks": (torch.ones(3, dtype=torch.bool),)}), ValueError),
            ((r, (torch.ones(3),), {}), ValueError),
            ((r, (torch.ones(2, dtype=torch.float64),), {}), ValueError),
            ((r, (torch.full((2,), float("nan")),), {}), ValueError),
        )
        for (receiver, source, kwargs), error in cases:
            with self.subTest(kwargs=kwargs, error=error), self.assertRaises(error):
                integrate_gradients(receiver, source, metric=forbidden, **kwargs)
        for steps in (True, False, 0, -1, 2.5, "2"):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "steps"):
                integrate_gradients(r, s, metric=forbidden, steps=steps)

    def test_eap_and_explicit_residual_ig_preserve_identical_path_results(self):
        receiver = torch.tensor([[256., 3.], [1., -2.]], dtype=torch.bfloat16)
        source = torch.tensor([[1.0078125, 9.], [-2., 4.]], dtype=torch.bfloat16)
        mask = torch.tensor([[True, False], [True, True]])
        metric = lambda values: (values.double().square() * .5).sum()
        edge = EAPIG().run(receiver, source, edge_names=["a->z", "b->z"],
                           metric=metric, steps=8, mask=mask)
        residual = AttributionPatching().run(receiver, source, metric=metric, mask=mask,
                                             estimator="integrated_gradients", ig_steps=8)
        for name in ("attribution", "average_gradient", "delta", "baseline_score",
                     "intervention_score", "effect", "completeness_error"):
            torch.testing.assert_close(edge.tensors[name], residual.tensors[name], rtol=0, atol=0)
        self.assertEqual(set(edge.tensors), {"attribution", "average_gradient", "delta",
                         "baseline_score", "intervention_score", "effect", "completeness_error", "edge_scores"})
        self.assertEqual(edge.metadata, {
            "edge_names": ["a->z", "b->z"], "steps": 8,
            "path": "simultaneous_linear_edge_activations", "quadrature": "trapezoid",
            "sign": "source_metric - receiver_metric", "analysis_dtype": "torch.float32",
            "graph_provider": "caller", "masked_source_endpoint": True,
        })


if __name__ == "__main__":
    unittest.main()
