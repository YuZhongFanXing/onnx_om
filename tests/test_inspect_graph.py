"""Read-only graph boundary lookup for unfamiliar ONNX exports."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from scripts.inspect_graph import inspect


class InspectGraphTest(unittest.TestCase):
    def test_reports_exact_boundary_and_neighbors_without_external_weights(self):
        graph = helper.make_graph(
            [helper.make_node("Add", ["tokens", "weight"], ["hidden"], name="expand"),
             helper.make_node("Relu", ["hidden"], ["mel"], name="decoder")],
            "complete", [helper.make_tensor_value_info("tokens", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, 2])],
            [numpy_helper.from_array(np.array([[1, 2]], dtype=np.float32), "weight")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.onnx"
            onnx.save_model(model, str(source), save_as_external_data=True,
                            all_tensors_to_one_file=True, location="missing.weights",
                            size_threshold=0)
            (source.parent / "missing.weights").unlink()
            report = inspect(source, tensors=["hidden"], infer_shapes=True)
            self.assertEqual(report["node_count"], 2)
            self.assertEqual(report["match_count"], 1)
            boundary = report["matches"][0]
            self.assertEqual(boundary["type"], {"dtype": "FLOAT", "shape": [1, 2]})
            self.assertEqual(boundary["producer"]["name"], "expand")
            self.assertEqual(boundary["producer_inputs"], ["tokens", "weight"])
            self.assertEqual(boundary["consumers"][0]["name"], "decoder")
            self.assertEqual(report["outputs"][0]["name"], "mel")

    def test_search_is_bounded_and_unknown_exact_tensor_is_rejected(self):
        nodes = [helper.make_node("Identity", ["input" if i == 0 else f"step_{i - 1}"],
                                  [f"step_{i}"]) for i in range(100)]
        nodes.extend(helper.make_node("Identity", ["input"], [f"unused_{i}"])
                     for i in range(3))
        graph = helper.make_graph(
            nodes, "sequence", [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("step_99", TensorProto.FLOAT, [1])],
        )
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.onnx"
            onnx.save_model(helper.make_model(graph), str(source))
            report = inspect(source, searches=["STEP_"], limit=3)
            self.assertEqual(report["match_count"], 100)
            self.assertEqual(len(report["matches"]), 3)
            self.assertTrue(report["truncated"])
            entry = inspect(source, tensors=["input"], limit=2)["matches"][0]
            self.assertEqual(entry["consumer_count"], 4)
            self.assertEqual(len(entry["consumers"]), 2)
            with self.assertRaisesRegex(ValueError, "absent from the graph"):
                inspect(source, tensors=["missing"])


if __name__ == "__main__":
    unittest.main()
