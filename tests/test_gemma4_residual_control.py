"""Native Gemma 4 residual cuts include PLE and previously produced shared K/V."""
from copy import deepcopy
import importlib.util
from importlib.metadata import version
from pathlib import Path
import sys
import unittest
import warnings

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from gemma4_smoke import make_gemma4
from vlmprobe import Prober, TokenMargin

HAS_GEMMA4 = (importlib.util.find_spec("transformers") is not None
              and version("transformers") == "5.5.4")


def single_example(inputs):
    """Use the unpadded first native example to compare entire logits tensors."""
    length = inputs["attention_mask"][0].sum().item()
    return {name: value[:1, :length] if name in {
        "input_ids", "attention_mask", "mm_token_type_ids"
    } else value[:1] for name, value in inputs.items()}


def declared_sites(probe, layer):
    groups = probe.spec.residual_inputs.get(layer, {})
    return list(dict.fromkeys([probe.spec.residuals[layer],
                              *(site for item in groups.values() for site in item.sites)]))


@unittest.skipUnless(HAS_GEMMA4, "Gemma 4 residual controls require Transformers 5.5.4")
class Gemma4ResidualControlTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        torch.manual_seed(83)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def test_native_source_restoration_includes_remaining_inputs(self):
        for ple, shared in ((0, 0), (4, 0), (0, 2), (4, 2)):
            with self.subTest(ple=ple, shared=shared):
                model, inputs = make_gemma4(per_layer_width=ple, shared_layers=shared, softcap=None)
                inputs = single_example(inputs)
                source = {**inputs, "pixel_values": 1 - inputs["pixel_values"]}
                probe = Prober(model.eval().requires_grad_(False))
                all_sites = list(dict.fromkeys(site for i in probe.spec.residuals
                                              for site in declared_sites(probe, i)))
                donor = probe._run(source, capture=all_sites)
                receiver = probe._run(inputs, capture=all_sites)
                self.assertGreater((receiver.logits - donor.logits).abs().max().item(), 1e-6)
                for layer, residual in probe.spec.residuals.items():
                    edits = {site: lambda _, value=donor.activations[site]: value
                             for site in declared_sites(probe, layer)}
                    complete = probe._run(inputs, interventions=edits)
                    torch.testing.assert_close(complete.logits, donor.logits, atol=0, rtol=0)
                    self_patch = probe._run(inputs, interventions={
                        site: lambda _, value=receiver.activations[site]: value for site in edits})
                    torch.testing.assert_close(self_patch.logits, receiver.logits, atol=0, rtol=0)
                    partial = probe._run(inputs, interventions={residual: edits[residual]})
                    gap = (partial.logits - donor.logits).abs().max().item()
                    if (ple or shared) and layer < 3:
                        self.assertGreater(gap, 0)
                    else:
                        self.assertEqual(gap, 0)
                self.assertEqual(bool(probe.spec.residual_inputs), bool(ple or shared))
                self.assertNotIn(3, probe.spec.residual_inputs)
                self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))
                metric = TokenMargin(4, 5)
                expected_effect = metric.score(donor.logits, probe.spec.layout(source)) - metric.score(
                    receiver.logits, probe.spec.layout(inputs))
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    actual = probe.causal.patch(layers=[0, 1, 2, 3], tokens="all",
                                               control_visual_bypass=True).run(
                        inputs, source=source, metric=metric)
                self.assertFalse(any("does not restore" in str(item.message) for item in caught))
                torch.testing.assert_close(actual.tensors["effect"], expected_effect.expand(4, -1),
                                           atol=0, rtol=0)

    def test_shared_consumers_are_one_variable_and_future_producers_stay_live(self):
        model, inputs = make_gemma4(per_layer_width=0, shared_layers=2, softcap=None)
        config = deepcopy(model.config)
        config.text_config.num_hidden_layers = 6
        config.text_config.num_kv_shared_layers = 4
        config.text_config.layer_types = ["sliding_attention", "full_attention"] * 3
        model = type(model)(config).eval().requires_grad_(False)
        probe = Prober(model)
        source = {**single_example(inputs), "pixel_values": 1 - inputs["pixel_values"][:1]}
        groups0 = probe.spec.residual_inputs[0]
        groups2 = probe.spec.residual_inputs[2]
        self.assertEqual(set(groups0), {"shared_kv.0.key", "shared_kv.0.value"})
        self.assertEqual(set(groups2), {f"shared_kv.{i}.{kind}"
                                       for i in (0, 1) for kind in ("key", "value")})
        for kind in ("key", "value"):
            self.assertEqual(len(groups0[f"shared_kv.0.{kind}"].sites), 2)
            self.assertEqual(len(groups2[f"shared_kv.0.{kind}"].sites), 1)
            self.assertEqual(len(groups2[f"shared_kv.1.{kind}"].sites), 2)
        # A producer after the cut must be recomputed. Prematurely freezing its
        # cached source K/V would change the defined partial intervention.
        self.assertNotIn("shared_kv.1.key", groups0)
        trace = probe._run(source, capture=declared_sites(probe, 0))
        for item in groups0.values():
            values = [trace.activations[site] for site in item.sites]
            for value in values[1:]:
                torch.testing.assert_close(value, values[0], atol=0, rtol=0)
            self.assertEqual(item.layout, "kv")

    def test_sequence_and_kv_masks_preserve_unselected_positions(self):
        model, inputs = make_gemma4(softcap=None)
        inputs = single_example(inputs)
        source = {**inputs, "pixel_values": 1 - inputs["pixel_values"]}
        probe = Prober(model.eval().requires_grad_(False))
        sites = declared_sites(probe, 1)
        receiver, donor = (probe._run(pair, capture=sites) for pair in (inputs, source))
        selected = torch.zeros_like(inputs["input_ids"], dtype=torch.bool)
        selected[:, 2] = True
        layouts = {probe.spec.residuals[1]: "sequence"}
        layouts.update({site: item.layout for item in probe.spec.residual_inputs[1].values()
                        for site in item.sites})
        edits = {}
        for site in sites:
            shape = selected[:, None, :, None] if layouts[site] == "kv" else selected[..., None]
            value = torch.where(shape, donor.activations[site], receiver.activations[site])
            edits[site] = lambda _, value=value: value
        replay = probe._run(inputs, capture=sites, interventions=edits)
        for site in sites:
            mask = selected[:, None, :, None] if layouts[site] == "kv" else selected[..., None]
            untouched = ~mask.expand_as(replay.activations[site])
            torch.testing.assert_close(replay.activations[site][untouched],
                                       receiver.activations[site][untouched], atol=0, rtol=0)
        self.assertGreater((replay.logits - receiver.logits).abs().max().item(), 0)
        self.assertGreater((replay.logits - donor.logits).abs().max().item(), 0)
        metric = TokenMargin(4, 5)
        layout = probe.spec.layout(inputs)
        expected = metric.score(replay.logits, layout) - metric.score(receiver.logits, layout)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            actual = probe.causal.patch(layers=[1], tokens=selected, control_visual_bypass=True).run(
                inputs, source=source, metric=metric)
        torch.testing.assert_close(actual.tensors["effect"][0], expected, atol=0, rtol=0)

    def test_early_cuts_before_shared_producers_have_explicit_empty_controls(self):
        model, inputs = make_gemma4(per_layer_width=0, shared_layers=2, softcap=None)
        config = deepcopy(model.config)
        config.text_config.num_hidden_layers = 6
        config.text_config.layer_types = ["sliding_attention", "full_attention"] * 3
        model = type(model)(config).eval().requires_grad_(False)
        inputs = single_example(inputs)
        source = {**inputs, "pixel_values": 1 - inputs["pixel_values"]}
        probe, metric = Prober(model), TokenMargin(4, 5)
        self.assertTrue(probe.spec.residual_bypass)
        self.assertEqual(probe.spec.residual_inputs[0], {})
        self.assertEqual(probe.spec.residual_inputs[1], {})
        self.assertTrue(all(probe.spec.residual_inputs[i] for i in (2, 3, 4)))
        self.assertNotIn(5, probe.spec.residual_inputs)
        native_source, native_receiver = probe._run(source), probe._run(inputs)
        layout = probe.spec.layout(inputs)
        expected = metric.score(native_source.logits, layout) - metric.score(native_receiver.logits, layout)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            actual = probe.causal.patch(
                layers=list(range(6)), tokens="all", control_visual_bypass=True,
            ).run(inputs, source=source, metric=metric)
        torch.testing.assert_close(actual.tensors["effect"], expected.expand(6, -1), atol=0, rtol=0)

    def test_joint_gradient_binds_repeated_kv_consumers_once(self):
        model, inputs = make_gemma4(per_layer_width=4, shared_layers=2, softcap=None)
        config = deepcopy(model.config)
        config.text_config.num_hidden_layers = 6
        config.text_config.num_kv_shared_layers = 4
        config.text_config.layer_types = ["sliding_attention", "full_attention"] * 3
        model = type(model)(config).eval().requires_grad_(False)
        inputs = single_example(inputs)
        source = {**inputs, "pixel_values": inputs["pixel_values"] * 0.98 + 0.01}
        probe = Prober(model)
        layer, metric = 0, TokenMargin(4, 5)
        layout = probe.spec.layout(inputs)
        groups = [(probe.spec.residuals[layer],)] + [
            item.sites for item in probe.spec.residual_inputs[layer].values()]
        sites = list(dict.fromkeys(site for group in groups for site in group))
        baseline, donor = (probe._run(pair, capture=sites) for pair in (inputs, source))
        original = tuple(baseline.activations[group[0]] for group in groups)
        deltas = tuple(donor.activations[group[0]] - value for group, value in zip(groups, original))

        def score(values, *, grad):
            # A shared K/V tensor is ONE variable read by several consumers.
            edits = {site: lambda _, value=value: value
                     for group, value in zip(groups, values) for site in group}
            logits = probe._run(inputs, interventions=edits, grad=grad).logits
            return metric.score(logits, layout).sum()

        points = tuple(value.clone().requires_grad_(True) for value in original)
        derivatives = torch.autograd.grad(score(points, grad=True), points)
        contributions = torch.stack([(delta * gradient).sum()
                                     for delta, gradient in zip(deltas, derivatives)])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            actual = probe.causal.attribute(layers=[layer], tokens="all", control_visual_bypass=True).run(
                inputs, source=source, metric=metric)
        torch.testing.assert_close(actual.tensors["estimated_effect"][0], contributions.sum(),
                                   atol=2e-7, rtol=2e-5)
        torch.testing.assert_close(actual.tensors["residual_token_scores"].sum(), contributions[0],
                                   atol=2e-7, rtol=2e-5)
        torch.testing.assert_close(actual.tensors["bypass_token_scores"].sum(), contributions[1:].sum(),
                                   atol=2e-7, rtol=2e-5)
        self.assertGreater(contributions[1:].abs().max().item(), 1e-7)
        torch.testing.assert_close(actual.tensors["token_scores"],
                                   actual.tensors["residual_token_scores"] + actual.tensors["bypass_token_scores"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            integrated = probe.causal.attribute(
                layers=[layer], tokens="all", control_visual_bypass=True,
                estimator="integrated_gradients", ig_steps=32,
            ).run(inputs, source=source, metric=metric)
            exact = probe.causal.patch(layers=[layer], tokens="all", control_visual_bypass=True).run(
                inputs, source=source, metric=metric)
        torch.testing.assert_close(integrated.tensors["effect"], exact.tensors["effect"].sum(-1),
                                   atol=0, rtol=0)
        torch.testing.assert_close(integrated.tensors["estimated_effect"], integrated.tensors["effect"],
                                   atol=1e-5, rtol=3e-3)
        self.assertTrue(all(parameter.grad is None for parameter in model.parameters()))


if __name__ == "__main__":
    unittest.main()
