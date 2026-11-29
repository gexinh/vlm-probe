"""Residual replacement cannot replace later native DeepStack visual inputs."""
import importlib.util
from importlib.metadata import version
import unittest
import warnings

import torch

from vlmprobe import ModelSpec, Prober, TokenMargin
from vlm_probing.api.residual_applicability import (
    ResidualInterventionWarning, residual_applicability,
)


HAS_V5 = (importlib.util.find_spec("transformers") is not None
          and version("transformers").split(".")[:2] == ["5", "3"])


class ResidualBypassContractTests(unittest.TestCase):
    def test_explicit_layers_are_validated_independently_of_the_global_flag(self):
        sites = {"residual.0": None, "residual.1": None, "residual.2": None}
        residuals = {i: name for i, name in enumerate(sites)}
        spec = ModelSpec(residuals, residual_bypass_layers=frozenset({0}))
        spec.validate(sites)
        self.assertIs(spec.residual_bypass, False)
        with self.assertWarns(ResidualInterventionWarning):
            result = residual_applicability(spec, "patch", [0, 1, 2])
        self.assertEqual(result["restoration_incomplete_layers"], [0])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertIsNone(residual_applicability(spec, "patch", [1, 2]))
            self.assertIsNone(residual_applicability(spec, "steer", [0]))
        self.assertFalse(caught)

        for invalid in (None, True, [0], {0}, frozenset({True}), frozenset({-1}),
                        frozenset({0.0}), frozenset({"0"}), frozenset({3})):
            with self.subTest(value=invalid), self.assertRaises((TypeError, ValueError)):
                ModelSpec(residuals, residual_bypass_layers=invalid).validate(sites)
        for invalid in (0, 1, {0}, frozenset({0})):
            with self.subTest(global_flag=invalid), self.assertRaisesRegex(TypeError, "residual_bypass"):
                ModelSpec(residuals, residual_bypass=invalid).validate(sites)

    def test_global_bypass_remains_a_union_of_all_nonfinal_layers(self):
        spec = ModelSpec({0: "r0", 1: "r1", 2: "r2"}, residual_bypass=True,
                         residual_bypass_layers=frozenset({0}))
        with self.assertWarns(ResidualInterventionWarning):
            result = residual_applicability(spec, "attribute", [0, 1, 2])
        self.assertEqual(result["restoration_incomplete_layers"], [0, 1])
        self.assertFalse(result["intervention_formula_modified"])
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            self.assertIsNone(residual_applicability(spec, "patch", [2]))
        self.assertFalse(caught)


@unittest.skipUnless(HAS_V5, "native DeepStack checks require Transformers 5.3.x")
class DeepStackRestorationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(103)
        torch.set_num_threads(1)

    @staticmethod
    def make_model(vision_indexes, *, decoder_layers=4):
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        config = Qwen3VLConfig(
            text_config={"vocab_size": 40, "hidden_size": 16, "intermediate_size": 24,
                         "num_hidden_layers": decoder_layers, "num_attention_heads": 2,
                         "num_key_value_heads": 1, "head_dim": 8, "pad_token_id": 0,
                         "rope_parameters": {"rope_type": "default", "mrope_section": [1, 1, 2]}},
            vision_config={"depth": 4, "hidden_size": 16, "intermediate_size": 24,
                           "num_heads": 2, "patch_size": 2, "temporal_patch_size": 1,
                           "spatial_merge_size": 2, "out_hidden_size": 16,
                           "num_position_embeddings": 16,
                           "deepstack_visual_indexes": vision_indexes},
            image_token_id=28, video_token_id=30, vision_start_token_id=27,
            vision_end_token_id=29,
        )
        config._attn_implementation = "eager"
        model = Qwen3VLForConditionalGeneration(config).eval().requires_grad_(False)
        inputs = {"input_ids": torch.tensor([[1, 27, 28, 29, 3]]),
                  "attention_mask": torch.ones(1, 5, dtype=torch.long),
                  "image_grid_thw": torch.tensor([[1, 2, 2]]),
                  "pixel_values": torch.randn(4, 12)}
        return model, inputs

    def test_native_k1_k2_k3_restoration_and_layer_specific_metadata(self):
        # These vision block numbers are deliberately different from decoder
        # injection positions: emitted feature j is added after decoder block j.
        for indexes in ([3], [1, 3], [0, 2, 3]):
            k = len(indexes)
            with self.subTest(injections=k):
                model, source = self.make_model(indexes)
                receiver = {**source, "pixel_values": -source["pixel_values"]}
                probe = Prober(model)
                layers = sorted(probe.spec.residuals)
                sites = [probe.spec.residuals[i] for i in layers]
                donor = probe._run(source, capture=sites)
                original = probe._run(receiver)
                self.assertGreater((original.logits - donor.logits).abs().max().item(), 1e-5)
                expected = list(range(k - 1))

                # An all-token replacement restores every future decoder input
                # only once all later DeepStack additions have been consumed.
                for i, site in zip(layers, sites):
                    patched = probe._run(receiver, interventions={site: lambda _, site=site: donor.activations[site]})
                    if i in expected:
                        self.assertGreater((patched.logits - donor.logits).abs().max().item(), 1e-5)
                    else:
                        torch.testing.assert_close(patched.logits, donor.logits, atol=1e-7, rtol=1e-5)

                metric = TokenMargin(4, 5)
                for name in ("patch", "attribute"):
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        method = getattr(probe.causal, name)(layers=layers)
                        result = method.run(receiver, source=source, metric=metric)
                    matching = [w for w in caught if issubclass(w.category, ResidualInterventionWarning)]
                    self.assertEqual(len(matching), int(k > 1))
                    if expected:
                        self.assertEqual(result.metadata["applicability"]["restoration_incomplete_layers"], expected)
                        self.assertFalse(result.metadata["applicability"]["intervention_formula_modified"])
                    else:
                        self.assertIsNone(result.metadata["applicability"])
                    with warnings.catch_warnings(record=True) as caught:
                        warnings.simplefilter("always")
                        getattr(probe.causal, name)(layers=[k - 1])
                    self.assertFalse(caught)
                self.assertEqual(probe.spec.residual_bypass_layers, frozenset(expected))
                self.assertIs(probe.spec.residual_bypass, False)

    def test_effective_injections_are_bounded_by_native_vision_and_decoder_depth(self):
        cases = (([], 4, frozenset()), ([1, 3], 1, frozenset()),
                 ([0, 1, 2, 3], 2, frozenset({0})), ([3, 99], 4, frozenset()))
        for indexes, decoder_layers, expected in cases:
            with self.subTest(indexes=indexes, decoder_layers=decoder_layers):
                model, inputs = self.make_model(indexes, decoder_layers=decoder_layers)
                probe = Prober(model)
                self.assertEqual(probe.spec.residual_bypass_layers, expected)
                # The bound describes the same configuration the native model runs.
                probe._run(inputs)


if __name__ == "__main__":
    unittest.main()
