"""Check guarded lowering of scalar dynamic quantization patterns."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from model_groups import adaptive_plan, execute
from scripts.lower_integer_matmul import lower


class LowerIntegerMatMulTest(unittest.TestCase):
    def test_quantized_matmul_preserves_float_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, candidate = root / "source.onnx", root / "candidate.onnx"
            graph = helper.make_graph([
                helper.make_node("QuantizeLinear", ["x", "scale", "zero"], ["qx"]),
                helper.make_node("MatMulInteger", ["qx", "weight", "zero", "weight_zero"],
                                 ["integer_result"]),
                helper.make_node("Cast", ["integer_result"], ["y"], to=TensorProto.FLOAT),
            ], "quantized matmul",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3])],
                [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
                [numpy_helper.from_array(np.array(0.125, np.float32), "scale"),
                 numpy_helper.from_array(np.array(128, np.uint8), "zero"),
                 numpy_helper.from_array(np.array([[129, 126], [140, 130], [120, 150]],
                                                   np.uint8), "weight"),
                 numpy_helper.from_array(np.array(128, np.uint8), "weight_zero")])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
            model.ir_version = 10
            onnx.save_model(model, source)

            report = lower(source, candidate)
            self.assertEqual(report["lowered"], {"QuantizeLinear": 1, "MatMulInteger": 1})
            rewritten = onnx.load(str(candidate))
            self.assertTrue((root / "candidate.onnx.data").is_file())
            self.assertFalse(any(node.op_type in ("QuantizeLinear", "MatMulInteger")
                                 for node in rewritten.graph.node))
            self.assertFalse(any(item.data_type == TensorProto.UINT8
                                 for item in rewritten.graph.initializer))
            original_session = ort.InferenceSession(str(source), providers=["CPUExecutionProvider"])
            candidate_session = ort.InferenceSession(str(candidate), providers=["CPUExecutionProvider"])
            for values in ([-2.5, 0, 1.5], [15.9, -14.1, 0.0625]):
                feed = {"x": np.asarray([values], np.float32)}
                np.testing.assert_array_equal(original_session.run(None, feed)[0],
                                              candidate_session.run(None, feed)[0])

    def test_rejects_quantized_public_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            graph = helper.make_graph([
                helper.make_node("QuantizeLinear", ["x", "scale", "zero"], ["qx"]),
            ], "quantized output",
                [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
                [helper.make_tensor_value_info("qx", TensorProto.UINT8, [1])],
                [numpy_helper.from_array(np.array(1, np.float32), "scale"),
                 numpy_helper.from_array(np.array(0, np.uint8), "zero")])
            source = root / "source.onnx"
            onnx.save_model(helper.make_model(graph,
                                              opset_imports=[helper.make_opsetid("", 18)]), source)
            with self.assertRaisesRegex(ValueError, "outputs cannot change type"):
                lower(source, root / "candidate.onnx")

    def test_group_adapter_prepares_without_changing_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "source.onnx", root / "prepared"
            graph = helper.make_graph([
                helper.make_node("Gather", ["embeddings", "input_ids"], ["tokens"]),
                helper.make_node("QuantizeLinear", ["tokens", "scale", "zero"], ["qtokens"]),
                helper.make_node("MatMulInteger", ["qtokens", "weight", "zero", "zero"],
                                 ["integer_result"]),
                helper.make_node("Cast", ["integer_result"], ["hidden"],
                                 to=TensorProto.FLOAT),
            ], "quantized encoder",
                [helper.make_tensor_value_info("input_ids", TensorProto.INT64, [1, 4])],
                [helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, 4, 2])],
                [numpy_helper.from_array(np.arange(48, dtype=np.float32).reshape(16, 3) / 8,
                                         "embeddings"),
                 numpy_helper.from_array(np.array(0.125, np.float32), "scale"),
                 numpy_helper.from_array(np.array(128, np.uint8), "zero"),
                 numpy_helper.from_array(np.array([[129, 126], [140, 130], [120, 150]],
                                                   np.uint8), "weight")])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
            model.ir_version = 10
            onnx.save_model(model, source)
            original = source.read_bytes()
            report = adaptive_plan(source, group="text-encoder", output=output,
                                   shape="input_ids:1,4")
            self.assertEqual(report["selection"], "quantization-adapter")
            self.assertEqual(execute(report, output, compile_model=False), 0)
            self.assertEqual(source.read_bytes(), original)
            self.assertFalse(Path(str(output) + ".om").exists())
            self.assertTrue((root / "prepared.group/quantization-lowered.onnx").is_file())


if __name__ == "__main__":
    unittest.main()
