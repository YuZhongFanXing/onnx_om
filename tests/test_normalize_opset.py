"""Check guarded normalization of newer standard ONNX operators."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from scripts.normalize_opset import normalize


class NormalizeOpsetTest(unittest.TestCase):
    def test_official_gelu_function_matches_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "source.onnx", root / "candidate.onnx"
            graph = helper.make_graph([
                helper.make_node("Gelu", ["x"], ["y"], approximate="none"),
            ], "gelu", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3])])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
            model.ir_version = 10
            onnx.save_model(model, source)
            report = normalize(source, destination)
            self.assertEqual(report["expanded_gelu"], 1)
            self.assertEqual(report["binary_sums"], 1)
            self.assertEqual(onnx.load(str(destination)).opset_import[0].version, 17)
            original = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
            lowered = ort.InferenceSession(str(destination), providers=["CPUExecutionProvider"])
            for values in ([-2.0, 0.0, 2.0], [0.125, -0.75, 3.5]):
                feed = {"x": np.asarray([values], np.float32)}
                np.testing.assert_allclose(original.run(None, feed)[0],
                                           lowered.run(None, feed)[0], rtol=1e-6, atol=1e-6)

    def test_rejects_operator_without_target_schema(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.onnx"
            graph = helper.make_graph([
                helper.make_node("BitwiseAnd", ["x", "x"], ["y"]),
            ], "new operator",
                [helper.make_tensor_value_info("x", TensorProto.INT32, [2])],
                [helper.make_tensor_value_info("y", TensorProto.INT32, [2])])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
            model.ir_version = 10
            onnx.save_model(model, source)
            with self.assertRaisesRegex(ValueError, "No target opset schema"):
                normalize(source, root / "candidate.onnx")


if __name__ == "__main__":
    unittest.main()
