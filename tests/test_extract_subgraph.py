"""Check that a complete graph can yield a numerically identical component."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from scripts.extract_subgraph import extract, parse_shape


class ExtractSubgraphTest(unittest.TestCase):
    def test_required_source_input_is_added_to_component_interface(self):
        graph = helper.make_graph(
            [helper.make_node("Add", ["state", "speaker"], ["result"])],
            "component with shared input",
            [helper.make_tensor_value_info("state", TensorProto.FLOAT, [1, 2]),
             helper.make_tensor_value_info("speaker", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 2])],
        )
        with tempfile.TemporaryDirectory() as temporary:
            source, target = Path(temporary) / "source.onnx", Path(temporary) / "part.onnx"
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            source)
            report = extract(source, target, ["state"], ["result"])
            self.assertEqual(report["auto_source_inputs"], ["speaker"])
            self.assertEqual(report["inputs"], ["state", "speaker"])
            onnx.checker.check_model(str(target))
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            actual = ort.InferenceSession(str(target), options,
                                          providers=["CPUExecutionProvider"]).run(None, {
                                              "state": np.array([[2, 3]], np.float32),
                                              "speaker": np.array([[4, 5]], np.float32),
                                          })[0]
            np.testing.assert_array_equal(actual, [[6, 8]])

    def test_bool_boundary_shape(self):
        self.assertEqual(parse_shape("mask:bool:1,128"),
                         ("mask", TensorProto.BOOL, [1, 128]))
        self.assertEqual(parse_shape("step:int64:"),
                         ("step", TensorProto.INT64, []))

    def test_deep_graph_uses_iterative_reachability(self):
        nodes = [helper.make_node("Identity", ["state" if i == 0 else f"step_{i - 1}"],
                                  [f"step_{i}"]) for i in range(1200)]
        nodes.append(helper.make_node("Identity", ["state"], ["unused"]))
        graph = helper.make_graph(
            nodes, "deep",
            [helper.make_tensor_value_info("state", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("step_1199", TensorProto.FLOAT, [1])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10
        with tempfile.TemporaryDirectory() as temporary:
            source, target = Path(temporary) / "source.onnx", Path(temporary) / "part.onnx"
            onnx.save_model(model, str(source))
            report = extract(source, target, ["state"], ["step_1199"])
            self.assertEqual(report["nodes"], 1200)
            self.assertEqual(onnx.load(target).graph.node[-1].output[0], "step_1199")

    def test_extracts_middle_component_without_source_mutation(self):
        graph = helper.make_graph(
            [helper.make_node("Add", ["tokens", "bias"], ["state"]),
             helper.make_node("Mul", ["state", "gain"], ["velocity"]),
             helper.make_node("Relu", ["velocity"], ["mel"])],
            "complete", [helper.make_tensor_value_info("tokens", TensorProto.FLOAT, [1, 2]),
                         helper.make_tensor_value_info("gain", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor("bias", TensorProto.FLOAT, [1, 2], [1, 2])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10
        with tempfile.TemporaryDirectory() as temporary:
            source, target = Path(temporary) / "complete.onnx", Path(temporary) / "part.onnx"
            onnx.save(model, source)
            before = source.read_bytes()
            report = extract(source, target, ["state", "gain"], ["velocity"])
            self.assertEqual(source.read_bytes(), before)
            self.assertEqual(report["nodes"], 1)
            candidate = onnx.load(target)
            onnx.checker.check_model(candidate)
            self.assertEqual([v.name for v in candidate.graph.input], ["state", "gain"])
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            session = ort.InferenceSession(str(target), sess_options=options,
                                           providers=["CPUExecutionProvider"])
            actual = session.run(None, {"state": np.array([[2, 3]], dtype=np.float32),
                                        "gain": np.array([[4, 5]], dtype=np.float32)})[0]
            np.testing.assert_array_equal(actual, [[8, 15]])
            with self.assertRaises(FileExistsError):
                extract(source, target, ["state", "gain"], ["velocity"])
            with self.assertRaisesRegex(ValueError, "absent from the graph"):
                extract(source, Path(temporary) / "missing.onnx", ["unknown"], ["velocity"])

    def test_explicit_output_axis_uses_inferred_fixed_shape(self):
        graph = helper.make_graph(
            [helper.make_node("Mul", ["state", "gain"], ["mel"])],
            "decoder", [helper.make_tensor_value_info("state", TensorProto.FLOAT, [1, 2]),
                        helper.make_tensor_value_info("gain", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("mel", TensorProto.FLOAT, ["batch", 2])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10
        with tempfile.TemporaryDirectory() as temporary:
            source, target = Path(temporary) / "source.onnx", Path(temporary) / "part.onnx"
            onnx.save_model(model, str(source))
            report = extract(source, target, ["state", "gain"], ["mel"],
                             output_unsqueeze=[("mel", 0)])
            self.assertEqual(report["unsqueezed_outputs"],
                             [{"name": "mel", "axis": 0, "shape": [1, 1, 2]}])
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            feed = {"state": np.array([[2, 3]], dtype=np.float32),
                    "gain": np.array([[4, 5]], dtype=np.float32)}
            result = ort.InferenceSession(str(target), sess_options=options,
                                          providers=["CPUExecutionProvider"]).run(None, feed)[0]
            np.testing.assert_array_equal(result, [[[8, 15]]])

    def test_external_source_weights_are_published_with_candidate(self):
        weight = numpy_helper.from_array(np.arange(1024, dtype=np.float32), "weight")
        graph = helper.make_graph(
            [helper.make_node("Add", ["state", "weight"], ["out"])],
            "external", [helper.make_tensor_value_info("state", TensorProto.FLOAT, [1024])],
            [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1024])],
            [weight],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "source.onnx", root / "part.onnx"
            source_weights = root / "source.weights"
            onnx.save_model(model, str(source), save_as_external_data=True,
                            all_tensors_to_one_file=True, location=source_weights.name,
                            size_threshold=0)
            before = source_weights.read_bytes()
            report = extract(source, target, ["state"], ["out"])
            self.assertEqual(source_weights.read_bytes(), before)
            self.assertEqual(report["external_weights"], str(root / "part.onnx.weights"))
            onnx.checker.check_model(str(target))
            self.assertEqual(len(list(root.glob(".extract-*"))), 0)
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            actual = ort.InferenceSession(str(target), sess_options=options,
                                          providers=["CPUExecutionProvider"]).run(
                                              None, {"state": np.zeros(1024, dtype=np.float32)})[0]
            np.testing.assert_array_equal(actual, np.arange(1024, dtype=np.float32))

    def test_unknown_output_size_rejects_wrapper_without_artifacts(self):
        graph = helper.make_graph(
            [helper.make_node("Identity", ["state"], ["mel"])], "dynamic",
            [helper.make_tensor_value_info("state", TensorProto.FLOAT, ["frames", 2])],
            [helper.make_tensor_value_info("mel", TensorProto.FLOAT, ["frames", 2])],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "source.onnx", root / "part.onnx"
            onnx.save_model(model, str(source))
            with self.assertRaisesRegex(ValueError, "inferred and fixed"):
                extract(source, target, ["state"], ["mel"],
                        output_unsqueeze=[("mel", 0)])
            self.assertFalse(target.exists())
            self.assertFalse((root / "part.onnx.weights").exists())


if __name__ == "__main__":
    unittest.main()
