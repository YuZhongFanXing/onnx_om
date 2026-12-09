"""Verify static CastLike lowering and external-weight preservation."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnxruntime import InferenceSession, SessionOptions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rewrite_static_castlike import rewrite, sha256


def make_model(with_external=False):
    nodes = [
        helper.make_node("Mul", ["float_input", "float_input"], ["squared"]),
        helper.make_node("Softplus", ["squared"], ["target"]),
        helper.make_node("CastLike", ["tokens", "target"], ["float_tokens"]),
        helper.make_node("CastLike", ["float_tokens", "int_target"], ["result"]),
    ]
    graph = helper.make_graph(
        nodes, "castlike types",
        [helper.make_tensor_value_info("tokens", TensorProto.INT64, [2]),
         helper.make_tensor_value_info("float_input", TensorProto.FLOAT, [2])],
        [helper.make_tensor_value_info("result", TensorProto.INT64, [2])],
        initializer=[numpy_helper.from_array(
            np.arange(1024, dtype=np.int64) if with_external else np.array(0, dtype=np.int64),
            name="int_target")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    return model


class RewriteStaticCastLikeTest(unittest.TestCase):
    def test_rewrite_matches_onnxruntime(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source.onnx", root / "output.onnx"
            onnx.save_model(make_model(), str(source))
            before = sha256(source)
            report = rewrite(source, output)
            self.assertEqual(report["rewritten_castlike_nodes"], 2)
            self.assertEqual(report["target_types"], {"FLOAT": 1, "INT64": 1})
            self.assertEqual(sha256(source), before)
            self.assertFalse(any(node.op_type == "CastLike" for node in onnx.load(output).graph.node))
            options = SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            feed = {"tokens": np.array([3, -5], dtype=np.int64),
                    "float_input": np.array([0.5, -1.25], dtype=np.float32)}
            original = InferenceSession(str(source), sess_options=options,
                                        providers=["CPUExecutionProvider"]).run(None, feed)
            rewritten = InferenceSession(str(output), sess_options=options,
                                         providers=["CPUExecutionProvider"]).run(None, feed)
            np.testing.assert_array_equal(rewritten[0], original[0])

    def test_external_weights_keep_the_same_location_and_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source.onnx", root / "output.onnx"
            weights = root / "source.onnx.data"
            onnx.save_model(make_model(with_external=True), str(source),
                            save_as_external_data=True, all_tensors_to_one_file=True,
                            location=weights.name, size_threshold=0)
            before = sha256(weights)
            report = rewrite(source, output)
            self.assertEqual(report["external_data"], [str(weights)])
            self.assertEqual(sha256(weights), before)
            self.assertEqual(len(onnx.load(output, load_external_data=False).graph.initializer), 1)
            onnx.checker.check_model(str(output))
            with self.assertRaisesRegex(ValueError, "beside its external weight"):
                rewrite(source, root / "elsewhere" / "output.onnx")

    def test_unknown_target_type_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source.onnx", root / "output.onnx"
            graph = helper.make_graph(
                [helper.make_node("Opaque", ["x"], ["unknown"], domain="example"),
                 helper.make_node("CastLike", ["x", "unknown"], ["y"])],
                "unknown target type",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [2])],
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18),
                                                            helper.make_opsetid("example", 1)])
            model.ir_version = 10
            onnx.save_model(model, str(source))
            with self.assertRaisesRegex(ValueError, "cannot be proven"):
                rewrite(source, output)
            self.assertFalse(output.exists())

    def test_existing_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source.onnx", root / "output.onnx"
            onnx.save_model(make_model(), str(source))
            output.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                rewrite(source, output)
            self.assertEqual(output.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
