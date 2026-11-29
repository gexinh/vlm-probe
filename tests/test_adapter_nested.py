"""Nested hooks preserve their callers' containers and actual gradient paths."""
from collections import namedtuple
import unittest

import torch
from torch import nn

from vlm_probing.adapters import HookPoint, TorchModelAdapter


Pair = namedtuple("Pair", "first second")


class NestedBlock(nn.Module):
    def forward(self, packed, *, extras):
        return {"states": Pair(packed[0]["value"] * 2,
                               {"value": extras[0] * 3 + extras[1] * 5})}


class NestedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = NestedBlock()

    def forward(self, packed, extras):
        result = self.block(packed, extras=extras)
        return result["states"].first + result["states"].second["value"]


class NestedAdapterTests(unittest.TestCase):
    def setUp(self):
        self.model = NestedModel()
        self.inputs = {"packed": [{"value": torch.ones(1, 2)}],
                       "extras": [torch.full((1, 2), 2.), torch.full((1, 2), 4.)]}

    def test_nested_keyword_siblings_preserve_input_container_and_gradients(self):
        adapter = TorchModelAdapter(self.model, {
            "first": HookPoint("block", "input", ("extras", 0)),
            "second": HookPoint("block", "input", ("extras", 1)),
        })
        leaves = [torch.full((1, 2), 7., requires_grad=True),
                  torch.full((1, 2), 11., requires_grad=True)]
        originals = list(self.inputs["extras"])
        trace = adapter.run(self.inputs, capture=["first", "second"], interventions={
            "first": lambda _: leaves[0], "second": lambda _: leaves[1],
        }, grad=True)
        torch.testing.assert_close(trace.logits, torch.full((1, 2), 78.))
        grads = torch.autograd.grad(trace.logits.sum(), tuple(trace.activations.values()))
        for value, factor in zip(grads, (3., 5.)):
            torch.testing.assert_close(value, torch.full_like(value, factor))
        for value, original in zip(self.inputs["extras"], originals):
            self.assertIs(value, original)
        torch.testing.assert_close(self.inputs["extras"][0], torch.full((1, 2), 2.))
        torch.testing.assert_close(self.inputs["extras"][1], torch.full((1, 2), 4.))
        self.assertFalse(self.model.block._forward_pre_hooks)

    def test_nested_positional_and_namedtuple_output_edits(self):
        for point, expected in (
            (HookPoint("block", "input", (0, 0, "value")), 26.),
            (HookPoint("block", "output", ("states", 1, "value")), 2.),
        ):
            with self.subTest(point=point):
                adapter = TorchModelAdapter(self.model, {"nested": point})
                result = adapter.run(self.inputs, interventions={"nested": torch.zeros_like})
                torch.testing.assert_close(result.logits, torch.full((1, 2), expected))
        torch.testing.assert_close(self.inputs["packed"][0]["value"], torch.ones(1, 2))
        torch.testing.assert_close(self.model(**self.inputs), torch.full((1, 2), 28.))

    def test_output_tensor_index_replacement_does_not_mutate_original_tensor(self):
        original = torch.arange(6.).reshape(2, 3)
        changed = TorchModelAdapter._replace({"x": original}, ("x", 0), torch.zeros(3))
        torch.testing.assert_close(original, torch.arange(6.).reshape(2, 3))
        torch.testing.assert_close(changed["x"], torch.tensor([[0., 0., 0.], [3., 4., 5.]]))

    def test_nested_aliases_reject_ancestors_and_equivalent_single_key_paths(self):
        for left, right in (
            (HookPoint("block", "input", "extras"), HookPoint("block", "input", ("extras",))),
            (HookPoint("block", "input", "extras"), HookPoint("block", "input", ("extras", 0))),
            (HookPoint("block"), HookPoint("block", selector=("states", 0))),
            (HookPoint("block", selector=("states", 0)),
             HookPoint("block", selector=("states", 0), tensor_slice=(0, 1))),
        ):
            with self.subTest(left=left, right=right), self.assertRaisesRegex(ValueError, "Overlapping"):
                TorchModelAdapter(self.model, {"left": left, "right": right})
        adapter = TorchModelAdapter(self.model, {
            "a": HookPoint("block", "input", ("extras", 0), tensor_slice=(0, 1)),
            "b": HookPoint("block", "input", ("extras", 0), tensor_slice=(1, 2)),
        })
        trace = adapter.run(self.inputs, interventions={"a": torch.zeros_like, "b": lambda x: x * 2})
        torch.testing.assert_close(trace.logits, torch.tensor([[22., 34.]]))

    def test_selector_type_and_path_failures_are_explicit_and_leave_no_hooks(self):
        for selector in (True, 1.5, [0], (), ("extras", False), ("extras", 0.0), ((0,),)):
            with self.subTest(selector=selector), self.assertRaises(TypeError):
                HookPoint("block", "input", selector)
        for selector, error in ((("extras", 10), IndexError), (("missing", 0), KeyError),
                                (("extras",), TypeError)):
            adapter = TorchModelAdapter(self.model, {"bad": HookPoint("block", "input", selector)})
            with self.assertRaises(error):
                adapter.run(self.inputs, capture=["bad"])
            self.assertFalse(self.model.block._forward_pre_hooks)
            self.assertFalse(adapter._active)


if __name__ == "__main__":
    unittest.main()
