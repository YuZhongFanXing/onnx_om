"""Constant strided Slice can be lowered only with proven fixed dimensions."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from scripts.lower_static_strided_slice import lower, lower_all


def fixture(shape):
    indices = [
        numpy_helper.from_array(np.array([-5, 1], np.int64), "starts"),
        numpy_helper.from_array(np.array([99, 99], np.int64), "ends"),
        numpy_helper.from_array(np.array([1, 2], np.int64), "axes"),
        numpy_helper.from_array(np.array([2, 2], np.int64), "steps"),
    ]
    graph = helper.make_graph(
        [helper.make_node("Slice", ["x", "starts", "ends", "axes", "steps"],
                          ["y"], name="strided")],
        "slice-fixture",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, shape)],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 3])],
        indices,
    )
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])


class StaticStridedSliceTest(unittest.TestCase):
    def test_multi_axis_slice_matches_original(self):
        with tempfile.TemporaryDirectory() as directory:
            source, candidate = Path(directory) / "source.onnx", Path(directory) / "candidate.onnx"
            onnx.save(fixture([1, 6, 6]), source)
            report = lower(source, candidate, "strided")
            self.assertEqual([row["indices"] for row in report["slices"]], [3, 3])
            self.assertFalse(any(node.op_type == "Slice" for node in onnx.load(candidate).graph.node))
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            original = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
            rewritten = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
            for seed in (7, 19):
                x = np.random.default_rng(seed).normal(size=(1, 6, 6)).astype(np.float32)
                np.testing.assert_array_equal(original.run(None, {"x": x})[0],
                                              rewritten.run(None, {"x": x})[0])

    def test_dynamic_slice_axis_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            source, candidate = Path(directory) / "source.onnx", Path(directory) / "candidate.onnx"
            onnx.save(fixture([1, "time", 6]), source)
            with self.assertRaisesRegex(ValueError, "fixed and positive"):
                lower(source, candidate, "strided")
            self.assertFalse(candidate.exists())

    def test_all_rewrites_unnamed_constant_strided_slices(self):
        with tempfile.TemporaryDirectory() as directory:
            source, candidate = Path(directory) / "source.onnx", Path(directory) / "candidate.onnx"
            model = fixture([1, 6, 6])
            model.graph.node[0].name = ""
            model.graph.node.append(helper.make_node("Slice", ["y", "starts", "ends", "axes", "steps"],
                                                     ["z"], name="second"))
            model.graph.output[0].name = "z"
            model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 2
            model.graph.output[0].type.tensor_type.shape.dim[2].dim_value = 1
            onnx.save(model, source)
            report = lower_all(source, candidate)
            self.assertEqual(len(report["rewritten"]), 2)
            self.assertFalse(any(node.op_type == "Slice" for node in onnx.load(candidate).graph.node))


if __name__ == "__main__":
    unittest.main()
