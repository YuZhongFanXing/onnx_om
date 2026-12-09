"""Check static ONNX rewrites against the original CPU graph."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnxruntime import InferenceSession, SessionOptions

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rewrite_static_sequences import rewrite, sha256


def constant(name, value):
    return helper.make_node(
        "Constant", [], [name],
        value=onnx.numpy_helper.from_array(np.asarray(value, dtype=np.int64)),
        name=f"make_{name}",
    )


def sequence_model(split):
    nodes = [
        constant("sizes", split), constant("first", 0), constant("last", 2),
        helper.make_node("SplitToSequence", ["x", "sizes"], ["pieces"],
                         axis=-1, keepdims=1, name="split_sequence"),
        helper.make_node("SequenceAt", ["pieces", "first"], ["left"], name="take_first"),
        helper.make_node("SequenceAt", ["pieces", "last"], ["right"], name="take_last"),
        helper.make_node("Concat", ["left", "right"], ["y"], axis=1),
    ]
    graph = helper.make_graph(
        nodes, "static sequence",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 6])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    return model


def trilu_model(dynamic_shape=False):
    nodes = [
        constant("positive_k", 1), constant("negative_k", -1),
        helper.make_node("Trilu", ["flags", "positive_k"], ["upper"],
                         upper=1, name="upper_triangle"),
        helper.make_node("Trilu", ["values", "negative_k"], ["lower"],
                         upper=0, name="lower_triangle"),
    ]
    graph = helper.make_graph(
        nodes, "static triangular masks",
        [helper.make_tensor_value_info("flags", TensorProto.BOOL, [3, 3]),
         helper.make_tensor_value_info("values", TensorProto.FLOAT,
                                       [1, 1, "rows" if dynamic_shape else 3, 3])],
        [helper.make_tensor_value_info("upper", TensorProto.BOOL, [3, 3]),
         helper.make_tensor_value_info("lower", TensorProto.FLOAT,
                                       [1, 1, "rows" if dynamic_shape else 3, 3])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    return model


def session(path):
    options = SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    return InferenceSession(str(path), sess_options=options,
                            providers=["CPUExecutionProvider"])


class RewriteStaticSequencesTest(unittest.TestCase):
    def test_vector_and_scalar_splits_match_cpu(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for split in (np.array([2, 2, 2]), np.array(2)):
                with self.subTest(split=split):
                    source, output = directory / "source.onnx", directory / "rewritten.onnx"
                    onnx.save(sequence_model(split), source)
                    before = sha256(source)
                    report = rewrite(source, output)
                    self.assertEqual(report["rewritten_sequences"], 1)
                    self.assertEqual(report["rewritten_trilu"], 0)
                    self.assertEqual(sha256(source), before)
                    data = np.arange(6, dtype=np.float32).reshape(1, 6)
                    expected = session(source).run(None, {"x": data})[0]
                    actual = session(output).run(None, {"x": data})[0]
                    np.testing.assert_array_equal(actual, expected)
                    output.unlink()

    def test_trilu_bool_and_float_preserve_nonfinite_values(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, output = directory / "source.onnx", directory / "rewritten.onnx"
            onnx.save(trilu_model(), source)
            report = rewrite(source, output)
            self.assertEqual(report["rewritten_sequences"], 0)
            self.assertEqual(report["rewritten_trilu"], 2)
            feed = {
                "flags": np.array([[True, False, True], [False, True, True],
                                   [True, False, True]], dtype=np.bool_),
                "values": np.array([[[[np.nan, 2, 3], [np.inf, 5, 6],
                                       [7, -np.inf, 9]]]], dtype=np.float32),
            }
            expected = session(source).run(None, feed)
            actual = session(output).run(None, feed)
            for left, right in zip(actual, expected):
                np.testing.assert_array_equal(left, right)

    def test_rejects_dynamic_sequence_index_without_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, output = directory / "source.onnx", directory / "rewritten.onnx"
            model = sequence_model(np.array([2, 2, 2]))
            model.graph.input.append(helper.make_tensor_value_info("index", TensorProto.INT64, []))
            model.graph.node[5].input[1] = "index"
            onnx.save(model, source)
            with self.assertRaisesRegex(ValueError, "static integer constant"):
                rewrite(source, output)
            self.assertFalse(output.exists())

    def test_rejects_dynamic_trilu_dimensions_without_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, output = directory / "source.onnx", directory / "rewritten.onnx"
            onnx.save(trilu_model(dynamic_shape=True), source)
            with self.assertRaisesRegex(ValueError, "fixed positive last two dimensions"):
                rewrite(source, output)
            self.assertFalse(output.exists())

    def test_external_weights_stay_in_place(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            source, output = directory / "source.onnx", directory / "rewritten.onnx"
            model = trilu_model()
            del model.graph.node[0]
            model.graph.initializer.append(
                onnx.numpy_helper.from_array(np.array(1, dtype=np.int64), name="positive_k")
            )
            onnx.save_model(model, source, save_as_external_data=True,
                            all_tensors_to_one_file=True, location="weights.bin",
                            size_threshold=0)
            weights = directory / "weights.bin"
            before = sha256(weights)
            rewrite(source, output)
            self.assertEqual(sha256(weights), before)
            self.assertEqual(session(source).run(None, {
                "flags": np.ones((3, 3), dtype=np.bool_),
                "values": np.ones((1, 1, 3, 3), dtype=np.float32),
            })[0].tolist(), session(output).run(None, {
                "flags": np.ones((3, 3), dtype=np.bool_),
                "values": np.ones((1, 1, 3, 3), dtype=np.float32),
            })[0].tolist())
            moved = directory / "other" / "rewritten.onnx"
            with self.assertRaisesRegex(ValueError, "beside its external weight file"):
                rewrite(source, moved)
            self.assertFalse(moved.exists())


if __name__ == "__main__":
    unittest.main()
