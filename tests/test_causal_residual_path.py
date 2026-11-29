"""Analytic residual-replacement paths, with no downloaded models."""

import unittest

import torch

from vlm_probing.causal import AttributionPatching


class ResidualPathTests(unittest.TestCase):
    def test_first_order_sign_can_differ_from_finite_replacement(self):
        receiver, source = torch.tensor([0.]), torch.tensor([3.])
        metric = lambda value: (value - 1).square().sum()
        local = AttributionPatching().run(receiver, source, metric=metric)
        self.assertEqual(local.tensors["estimated_effect"].item(), -6.)
        self.assertEqual(local.metadata, {
            "approximation": "first_order", "gradient_at": "receiver",
            "sign": "source_metric - receiver_metric", "analysis_dtype": "torch.float32",
        })
        self.assertNotIn("effect", local.tensors)
        integrated = AttributionPatching().run(receiver, source, metric=metric, estimator="integrated_gradients", ig_steps=3)
        self.assertEqual(integrated.tensors["estimated_effect"].item(), 3.)
        self.assertEqual(integrated.tensors["effect"].item(), 3.)
        self.assertEqual(integrated.tensors["completeness_error"].item(), 0.)

    def test_quartic_trapezoid_error_has_analytic_second_order_convergence(self):
        receiver = torch.tensor([.2], dtype=torch.float64)
        source = torch.tensor([1.3], dtype=torch.float64)
        errors = []
        for steps in (2, 8, 32):
            result = AttributionPatching().run(
                receiver, source, metric=lambda value: value.pow(4).sum(), estimator="integrated_gradients", ig_steps=steps,
            )
            errors.append(abs(result.tensors["completeness_error"].item()))
            self.assertEqual(result.tensors["attribution"].dtype, torch.float64)
            self.assertEqual(result.metadata["analysis_dtype"], "torch.float64")
        # This cubic derivative has trapezoidal error proportional to 1 / n**2.
        # It does not establish monotone improvement for arbitrary model metrics.
        self.assertAlmostEqual(errors[0] / errors[1], 16., places=9)
        self.assertAlmostEqual(errors[1] / errors[2], 16., places=8)

    def test_trapezoid_nodes_weights_and_endpoint_measurements(self):
        points, backwards = [], []

        def metric(value):
            points.append(value.detach().clone())
            value.register_hook(lambda gradient: backwards.append(gradient.detach().clone()))
            return value.square().sum()

        result = AttributionPatching().run(
            torch.tensor([0.]), torch.tensor([2.]), metric=metric,
            estimator="integrated_gradients", ig_steps=4,
        )
        self.assertEqual(result.tensors["estimated_effect"].item(), 4.)
        self.assertEqual(result.tensors["baseline_score"].item(), 0.)
        self.assertEqual(result.tensors["intervention_score"].item(), 4.)
        self.assertEqual(result.tensors["effect"].item(), 4.)
        self.assertEqual(len(points), 5)
        self.assertEqual(len(backwards), 5)
        self.assertEqual(result.metadata["metric_calls"], len(points))
        self.assertEqual(result.metadata["gradient_passes"], len(backwards))
        self.assertEqual(result.metadata["ig_steps"], 4)
        torch.testing.assert_close(torch.cat(points), torch.linspace(0., 2., 5))

    def test_masked_path_keeps_other_tokens_fixed_and_attributions_zero(self):
        receiver = torch.tensor([[[1., 2.], [3., 4.]]], dtype=torch.float64)
        source = torch.tensor([[[5., 7.], [9., 11.]]], dtype=torch.float64)
        points = []

        def metric(value):
            points.append(value.detach().clone())
            return (value[0, 0, 0] * value[0, 1, 0] + value[0, 0, 1].square()
                    + value[0, 1].pow(3).sum())

        result = AttributionPatching().run(
            receiver, source, metric=metric, estimator="integrated_gradients", ig_steps=4,
            mask=torch.tensor([[[True], [False]]]),
        )
        torch.testing.assert_close(result.tensors["attribution"],
                                   torch.tensor([[[12., 45.], [0., 0.]]], dtype=torch.float64))
        self.assertEqual(result.tensors["effect"].item(), 57.)
        self.assertTrue(all(torch.equal(point[:, 1], receiver[:, 1]) for point in points))
        self.assertTrue(torch.equal(result.tensors["mask"],
                                    torch.tensor([[[True, True], [False, False]]])))
        for mask in (torch.tensor(False), torch.zeros_like(receiver, dtype=torch.bool)):
            empty = AttributionPatching().run(receiver, source, metric=metric, estimator="integrated_gradients", ig_steps=1, mask=mask)
            self.assertEqual(torch.count_nonzero(empty.tensors["attribution"]).item(), 0)
            self.assertEqual(empty.tensors["effect"].item(), 0.)

    def test_completeness_does_not_validate_individual_replacement_effects(self):
        receiver, source = torch.zeros(2), torch.ones(2)
        metric = lambda value: value.prod()
        result = AttributionPatching().run(receiver, source, metric=metric, estimator="integrated_gradients", ig_steps=4)
        torch.testing.assert_close(result.tensors["attribution"], torch.full((2,), .5))
        self.assertEqual(result.tensors["effect"].item(), 1.)
        self.assertEqual(result.tensors["completeness_error"].item(), 0.)
        # Each single-coordinate replacement has effect zero; path attribution
        # distributes their interaction and is not that single-coordinate effect.
        self.assertEqual(metric(torch.tensor([1., 0.])).item(), 0.)
        self.assertEqual(metric(torch.tensor([0., 1.])).item(), 0.)

    def test_native_endpoints_and_analysis_precision_across_dtypes(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32, torch.float64):
            with self.subTest(dtype=dtype):
                small = 1e-4 if dtype == torch.float16 else (1e-30 if dtype == torch.float64 else 1e-10)
                receiver = torch.tensor([[1., 3.]], dtype=dtype)
                source = torch.tensor([[small, 7.]], dtype=dtype)
                points = []

                def metric(value):
                    points.append(value.detach().clone())
                    return value.double().log().sum()

                result = AttributionPatching().run(
                    receiver, source, metric=metric, estimator="integrated_gradients", ig_steps=2,
                    mask=torch.tensor([[True, False]]),
                )
                endpoint = torch.where(torch.tensor([[True, False]]), source, receiver)
                self.assertTrue(torch.equal(points[0], receiver))
                self.assertTrue(torch.equal(points[-1], endpoint))
                self.assertTrue(all(point.dtype == dtype for point in points))
                expected_dtype = torch.float64 if dtype == torch.float64 else torch.float32
                for name in ("attribution", "estimated_effect", "average_gradient", "delta"):
                    self.assertEqual(result.tensors[name].dtype, expected_dtype)
                self.assertEqual(result.tensors["intervention_score"].item(),
                                 endpoint.double().log().sum().item())

    def test_bfloat16_gradient_rounding_can_set_a_nonzero_error_floor(self):
        receiver, source = torch.zeros(1, dtype=torch.bfloat16), torch.ones(1, dtype=torch.bfloat16)
        errors = []
        for steps in (1, 8, 64):
            # Native input gradients round 0.1 to BF16, even when the scalar
            # computation is FP64. A constant gradient has no quadrature error.
            result = AttributionPatching().run(
                receiver, source, metric=lambda value: value.double().sum() * .1, estimator="integrated_gradients", ig_steps=steps,
            )
            self.assertEqual(result.tensors["average_gradient"].item(),
                             torch.tensor(.1, dtype=torch.bfloat16).item())
            errors.append(result.tensors["completeness_error"].item())
        self.assertGreater(errors[0], 9e-5)
        self.assertEqual(errors, [errors[0]] * 3)

    def test_wide_difference_and_reduction_preserve_bfloat16_information(self):
        receiver = torch.zeros(258, dtype=torch.bfloat16)
        source = torch.ones_like(receiver)
        receiver[0], source[0] = 256., 1.0078125
        result = AttributionPatching().run(
            receiver, source, metric=lambda value: value.double().sum(), estimator="integrated_gradients", ig_steps=7,
        )
        expected = 1.0078125 - 256 + 257
        self.assertEqual(result.tensors["estimated_effect"].item(), expected)
        self.assertEqual(result.tensors["effect"].item(), expected)
        self.assertEqual(result.tensors["completeness_error"].item(), 0.)

    def test_path_works_inside_no_grad_without_changing_gradient_buffers(self):
        receiver = torch.tensor([.5, 1.], requires_grad=True)
        source = torch.tensor([1., 2.], requires_grad=True)
        parameter = torch.nn.Parameter(torch.tensor(2.))
        receiver.grad = torch.tensor([3., 4.])
        source.grad = torch.tensor([5., 6.])
        parameter.grad = torch.tensor(7.)
        originals = [tensor.detach().clone() for tensor in (receiver, source, parameter)]
        gradients = [tensor.grad.clone() for tensor in (receiver, source, parameter)]
        with torch.no_grad():
            result = AttributionPatching().run(
                receiver, source, metric=lambda value: parameter * value.square().sum(), estimator="integrated_gradients", ig_steps=4,
            )
        self.assertEqual(result.tensors["effect"].item(), 7.5)
        for tensor, original, gradient in zip((receiver, source, parameter), originals, gradients):
            self.assertTrue(torch.equal(tensor.detach(), original))
            self.assertTrue(torch.equal(tensor.grad, gradient))
        self.assertFalse(result.tensors["attribution"].requires_grad)

    def test_invalid_path_controls_fail_before_metric_replay(self):
        receiver, source = torch.zeros(2), torch.ones(2)

        def forbidden_metric(value):
            self.fail("invalid controls must fail before metric replay")

        for steps in (True, False, 0, -1, 1.5, "4"):
            with self.subTest(steps=steps), self.assertRaisesRegex(ValueError, "ig_steps"):
                AttributionPatching().run(receiver, source, metric=forbidden_metric,
                                         estimator="integrated_gradients", ig_steps=steps)
        for estimator in ("ig", "", None, ["first_order"]):
            with self.subTest(estimator=estimator), self.assertRaisesRegex(ValueError, "estimator"):
                AttributionPatching().run(receiver, source, metric=forbidden_metric,
                                         estimator=estimator)
        with self.assertRaisesRegex(ValueError, "ig_steps requires estimator"):
            AttributionPatching().run(receiver, source, metric=forbidden_metric, ig_steps=4)
        for kwargs in ({"steps": 4}, {"quadrature": "trapezoid"}):
            with self.subTest(legacy=kwargs), self.assertRaises(TypeError):
                AttributionPatching().run(receiver, source, metric=forbidden_metric, **kwargs)
        with self.assertRaisesRegex(ValueError, "does not accept gradient"):
            AttributionPatching().run(receiver, source, gradient=torch.ones(2),
                                     estimator="integrated_gradients")
        with self.assertRaisesRegex(ValueError, "does not accept gradient"):
            AttributionPatching().run(receiver, source, metric=forbidden_metric,
                                     gradient=torch.ones(2), estimator="integrated_gradients")
        with self.assertRaisesRegex(ValueError, "requires metric"):
            AttributionPatching().run(receiver, source, estimator="integrated_gradients")

    def test_ig_is_explicit_and_uses_default_32_intervals(self):
        calls = []

        def metric(value):
            calls.append(value.detach().clone())
            return value.square().sum()

        result = AttributionPatching().run(torch.zeros(1), torch.ones(1), metric=metric,
                                           estimator="integrated_gradients")
        self.assertEqual(len(calls), 33)
        self.assertEqual(result.metadata["ig_steps"], 32)
        self.assertEqual(result.tensors["effect"].item(), 1.)

    def test_pair_and_mask_contract_rejects_invalid_inputs(self):
        receiver, source = torch.zeros(1, 2, 3), torch.ones(1, 2, 3)
        metric = lambda value: value.sum()
        for mask, error in ((torch.ones(1, 2, 3), TypeError),
                            (torch.ones(1, 2, dtype=torch.bool), ValueError),
                            (torch.ones(2, 2, 3, dtype=torch.bool), ValueError)):
            with self.subTest(shape=mask.shape), self.assertRaises(error):
                AttributionPatching().run(receiver, source, metric=metric, mask=mask, estimator="integrated_gradients", ig_steps=2)
        with self.assertRaises(ValueError):
            AttributionPatching().run(receiver, source.double(), metric=metric, estimator="integrated_gradients", ig_steps=2)
        with self.assertRaises(ValueError):
            AttributionPatching().run(receiver, source[:, :, :1], metric=metric, estimator="integrated_gradients", ig_steps=2)

    def test_nonfinite_gradients_are_rejected_in_both_modes(self):
        receiver, source = torch.zeros(1), torch.ones(1)
        with self.assertRaisesRegex(ValueError, "gradient must contain finite"):
            AttributionPatching().run(receiver, source, gradient=torch.tensor([float("nan")]))
        with self.assertRaisesRegex(ValueError, "gradient must contain finite"):
            AttributionPatching().run(receiver, source, metric=lambda value: value.sqrt().sum())
        with self.assertRaisesRegex(ValueError, "nonfinite gradients on the path"):
            AttributionPatching().run(receiver, source, metric=lambda value: value.sqrt().sum(), estimator="integrated_gradients", ig_steps=2)
        with self.assertRaisesRegex(ValueError, "metric must return a finite scalar"):
            AttributionPatching().run(receiver, source, metric=lambda value: value.log().sum(), estimator="integrated_gradients", ig_steps=2)


if __name__ == "__main__":
    unittest.main()
