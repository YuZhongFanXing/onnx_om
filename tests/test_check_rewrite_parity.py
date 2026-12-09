"""Fixed-shape candidates preserve the selected original ONNX interface."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper

from scripts.check_rewrite_parity import compare


def model(batch):
    graph = helper.make_graph(
        [helper.make_node("Relu", ["x"], ["y"])], "shape-specialization",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [batch, 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [batch, 3])],
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


class RewriteParityInputsTest(unittest.TestCase):
    def test_random_comparison_uses_seeded_copies_and_valid_input_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, candidate = root / "source.onnx", root / "candidate.onnx"
            graph = helper.make_graph([
                helper.make_node("RandomNormalLike", ["x"], ["noise"]),
                helper.make_node("Add", ["x", "noise"], ["y"]),
            ], "sampled", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])])
            onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                      source)
            candidate.write_bytes(source.read_bytes())
            before = source.read_bytes()
            inputs = []
            for index in (1, 2):
                path = root / f"probe-{index}.npz"
                np.savez(path, x=np.full((1, 3), index, np.float32))
                inputs.append(path)
            with self.assertRaisesRegex(ValueError, "two valid"):
                compare(source, candidate, "x:1,3")
            result = compare(source, candidate, "x:1,3", inputs)
            self.assertEqual(result["status"], "passed")
            self.assertTrue(result["stochastic_probe_seeded"])
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(candidate.read_bytes(), before)

    def test_accepts_compatible_fixed_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            source, candidate = Path(directory) / "source.onnx", Path(directory) / "fixed.onnx"
            onnx.save(model("batch"), source)
            onnx.save(model(1), candidate)
            result = compare(source, candidate, "x:1,3")
            self.assertEqual(result["status"], "passed")
            self.assertEqual(len(result["checks"]), 2)

    def test_rejects_candidate_with_different_fixed_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            source, candidate = Path(directory) / "source.onnx", Path(directory) / "fixed.onnx"
            onnx.save(model("batch"), source)
            onnx.save(model(2), candidate)
            with self.assertRaisesRegex(ValueError, "input interface"):
                compare(source, candidate, "x:1,3")


if __name__ == "__main__":
    unittest.main()
