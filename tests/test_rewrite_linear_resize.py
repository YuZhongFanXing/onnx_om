"""Verify the bounded 1D-to-2D Resize rewrite against ONNX Runtime."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnxruntime import InferenceSession, SessionOptions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rewrite_linear_resize import rewrite, sha256


def model_with_linear_resize():
    starts = helper.make_tensor("starts", TensorProto.INT64, [1], [0])
    ends = helper.make_tensor("ends", TensorProto.INT64, [1], [2])
    axes = helper.make_tensor("axes", TensorProto.INT64, [1], [0])
    nodes = [
        helper.make_node("Shape", ["x"], ["shape"]),
        helper.make_node("Constant", [], ["starts"], value=starts),
        helper.make_node("Constant", [], ["ends"], value=ends),
        helper.make_node("Constant", [], ["axes"], value=axes),
        helper.make_node("Slice", ["shape", "starts", "ends", "axes"], ["prefix"]),
        helper.make_node("Concat", ["prefix", "length"], ["sizes"], axis=0),
        helper.make_node("Resize", ["x", "", "", "sizes"], ["y"],
                         mode="linear", coordinate_transformation_mode="half_pixel"),
    ]
    graph = helper.make_graph(
        nodes, "one-dimensional linear resize",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 8]),
         helper.make_tensor_value_info("length", TensorProto.INT64, [1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, "L"])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


class RewriteLinearResizeTest(unittest.TestCase):
    def test_rewrite_preserves_outputs_for_multiple_lengths(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "original.onnx", root / "rewritten.onnx"
            onnx.save(model_with_linear_resize(), source)
            before = sha256(source)
            report = rewrite(source, destination)
            self.assertEqual(report["rewritten_resize_nodes"], 1)
            self.assertEqual(sha256(source), before)
            onnx.checker.check_model(str(destination))
            options = SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            original = InferenceSession(str(source), sess_options=options,
                                        providers=["CPUExecutionProvider"])
            rewritten = InferenceSession(str(destination), sess_options=options,
                                         providers=["CPUExecutionProvider"])
            data = np.random.default_rng(13).standard_normal((1, 2, 8)).astype(np.float32)
            for length in (4, 8, 13):
                with self.subTest(length=length):
                    feed = {"x": data, "length": np.array([length], dtype=np.int64)}
                    reference = original.run(None, feed)[0]
                    actual = rewritten.run(None, feed)[0]
                    self.assertEqual(actual.shape, (1, 2, length))
                    np.testing.assert_allclose(actual, reference, rtol=1e-6, atol=1e-6)

    def test_rejects_other_modes_and_size_sources_without_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "original.onnx", root / "rewritten.onnx"
            model = model_with_linear_resize()
            resize = model.graph.node[-1]
            resize.attribute[0].s = b"asymmetric"
            onnx.save(model, source)
            with self.assertRaisesRegex(ValueError, "linear/half_pixel"):
                rewrite(source, destination)
            self.assertFalse(destination.exists())

            model = model_with_linear_resize()
            model.graph.input.append(
                helper.make_tensor_value_info("other", TensorProto.FLOAT, [1, 2, 8])
            )
            model.graph.node[0].input[0] = "other"
            onnx.save(model, source)
            with self.assertRaisesRegex(ValueError, "must come from this Resize input"):
                rewrite(source, destination)
            self.assertFalse(destination.exists())

    def test_does_not_overwrite_existing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, destination = root / "original.onnx", root / "rewritten.onnx"
            onnx.save(model_with_linear_resize(), source)
            destination.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                rewrite(source, destination)
            self.assertEqual(destination.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
