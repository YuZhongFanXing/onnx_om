"""Check phase decomposition against ONNX Runtime for several 1D kernels."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rewrite_strided_convtranspose import rewrite, rewrite_all


class StridedConvTransposeTests(unittest.TestCase):
    def test_constant_node_weight_matches_original(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            weight = np.arange(16, dtype=np.float32).reshape(2, 2, 4) / 16
            graph = helper.make_graph([
                helper.make_node("Constant", [], ["w"], value=numpy_helper.from_array(weight)),
                helper.make_node("ConvTranspose", ["x", "w"], ["y"],
                                 strides=[2], kernel_shape=[4]),
            ], "constant weight",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 5])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2, 12])])
            source, output = root / "source.onnx", root / "output.onnx"
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            source)
            rewrite(source, output)
            feed = {"x": np.arange(10, dtype=np.float32).reshape(1, 2, 5)}
            expected = ort.InferenceSession(str(source)).run(None, feed)[0]
            actual = ort.InferenceSession(str(output)).run(None, feed)[0]
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    def test_rewrite_all_handles_two_serial_operators(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph = helper.make_graph([
                helper.make_node("ConvTranspose", ["x", "first"], ["middle"],
                                 strides=[2], kernel_shape=[4]),
                helper.make_node("ConvTranspose", ["middle", "second"], ["y"],
                                 strides=[2], kernel_shape=[4]),
            ], "two stages", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 5])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 26])],
                [numpy_helper.from_array(np.ones((2, 3, 4), np.float32), "first"),
                 numpy_helper.from_array(np.ones((3, 1, 4), np.float32), "second")])
            source, output = root / "source.onnx", root / "output.onnx"
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            source)
            report = rewrite_all(source, output)
            self.assertEqual(len(report["rewrites"]), 2)
            feed = {"x": np.arange(10, dtype=np.float32).reshape(1, 2, 5)}
            expected = ort.InferenceSession(str(source)).run(None, feed)[0]
            actual = ort.InferenceSession(str(output)).run(None, feed)[0]
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    def test_bias_channels_and_overlap(self):
        rng = np.random.default_rng(42)
        for channels_out, stride, phases, bias in ((1, 2, 2, False),
                                                    (3, 3, 3, True),
                                                    (2, 1, 4, True)):
            with self.subTest(channels_out=channels_out, stride=stride, phases=phases):
                with tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    weight = rng.normal(size=(4, channels_out, stride * phases)).astype(np.float32)
                    inputs = ["x", "w"] + (["b"] if bias else [])
                    initializers = [numpy_helper.from_array(weight, "w")]
                    if bias:
                        initializers.append(numpy_helper.from_array(
                            rng.normal(size=(channels_out,)).astype(np.float32), "b"))
                    graph = helper.make_graph(
                        [helper.make_node("ConvTranspose", inputs, ["y"],
                                          strides=[stride], kernel_shape=[stride * phases])],
                        "sample", [helper.make_tensor_value_info("x", TensorProto.FLOAT,
                                                                 [1, 4, 5])],
                        [helper.make_tensor_value_info("y", TensorProto.FLOAT,
                                                       [1, channels_out,
                                                        (5 + phases - 1) * stride])],
                        initializers)
                    source, result = root / "source.onnx", root / "rewritten.onnx"
                    onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), source)
                    rewrite(source, result)
                    options = ort.SessionOptions()
                    options.intra_op_num_threads = 2
                    options.inter_op_num_threads = 2
                    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
                    feed = {"x": rng.normal(size=(1, 4, 5)).astype(np.float32)}
                    expected = ort.InferenceSession(str(source), options).run(None, feed)[0]
                    actual = ort.InferenceSession(str(result), options).run(None, feed)[0]
                    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)

    def test_rejects_padded_convolution(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph = helper.make_graph(
                [helper.make_node("ConvTranspose", ["x", "w"], ["y"],
                                  strides=[2], pads=[1, 0])],
                "padded", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 5])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 10])],
                [numpy_helper.from_array(np.ones((2, 1, 4), np.float32), "w")])
            source = root / "source.onnx"
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), source)
            with self.assertRaisesRegex(ValueError, "unpadded"):
                rewrite(source, root / "result.onnx")

    def test_rejects_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "same.onnx"
            path.touch()
            with self.assertRaises(FileExistsError):
                rewrite(path, path)

    def test_rejects_overrideable_weight(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            graph = helper.make_graph(
                [helper.make_node("ConvTranspose", ["x", "w"], ["y"], strides=[2])],
                "overrideable",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 5]),
                 helper.make_tensor_value_info("w", TensorProto.FLOAT, [2, 1, 4])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 12])],
                [numpy_helper.from_array(np.ones((2, 1, 4), np.float32), "w")])
            source = root / "source.onnx"
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]), source)
            with self.assertRaisesRegex(ValueError, "can be overridden"):
                rewrite(source, root / "result.onnx")


if __name__ == "__main__":
    unittest.main()
