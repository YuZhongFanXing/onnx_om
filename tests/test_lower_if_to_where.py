"""Check deterministic If expansion on both branch outcomes."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from scripts.lower_if_to_where import lower


class LowerIfTest(unittest.TestCase):
    def test_both_branches_preserve_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, candidate = root / "source.onnx", root / "candidate.onnx"
            then_branch = helper.make_graph(
                [helper.make_node("Add", ["x", "offset"], ["then_result"])], "then", [],
                [helper.make_tensor_value_info("then_result", TensorProto.FLOAT, [1, 2])],
                [numpy_helper.from_array(np.array([1, 2], np.float32), "offset")])
            else_branch = helper.make_graph(
                [helper.make_node("Sub", ["x", "offset"], ["else_result"])], "else", [],
                [helper.make_tensor_value_info("else_result", TensorProto.FLOAT, [1, 2])],
                [numpy_helper.from_array(np.array([3, 4], np.float32), "offset")])
            graph = helper.make_graph([
                helper.make_node("If", ["condition"], ["y"], then_branch=then_branch,
                                 else_branch=else_branch),
            ], "conditional", [
                helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
                helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2]),
            ], [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
            model.ir_version = 10
            onnx.save_model(model, source)
            self.assertEqual(lower(source, candidate)["expanded_if"], 1)
            self.assertTrue((root / "candidate.onnx.data").is_file())
            original = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
            expanded = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"])
            for condition in (True, False):
                feed = {"condition": np.asarray(condition),
                        "x": np.asarray([[5, 6]], np.float32)}
                np.testing.assert_array_equal(original.run(None, feed)[0],
                                              expanded.run(None, feed)[0])

    def test_scalar_branch_result_stays_scalar(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, candidate = root / "scalar.onnx", root / "scalar-lowered.onnx"
            then_branch = helper.make_graph(
                [helper.make_node("ReduceMax", ["values"], ["a"], keepdims=0)],
                "then", [], [helper.make_tensor_value_info("a", TensorProto.INT64, [])])
            else_branch = helper.make_graph(
                [helper.make_node("ReduceMin", ["values"], ["b"], keepdims=0)],
                "else", [], [helper.make_tensor_value_info("b", TensorProto.INT64, [])])
            graph = helper.make_graph([
                helper.make_node("If", ["condition"], ["selected"],
                                 then_branch=then_branch, else_branch=else_branch),
            ], "scalar conditional", [
                helper.make_tensor_value_info("condition", TensorProto.BOOL, []),
                helper.make_tensor_value_info("values", TensorProto.INT64, [2]),
            ], [helper.make_tensor_value_info("selected", TensorProto.INT64, [])])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
            model.ir_version = 10
            onnx.save_model(model, source)
            lower(source, candidate)
            self.assertTrue(any(node.op_type == "Reshape" for node in
                                onnx.load(str(candidate)).graph.node))
            original = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
            expanded = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"])
            for condition in (True, False):
                feed = {"condition": np.asarray(condition),
                        "values": np.asarray([3, 7], np.int64)}
                np.testing.assert_array_equal(original.run(None, feed)[0],
                                              expanded.run(None, feed)[0])


if __name__ == "__main__":
    unittest.main()
