"""Validate generic fixed-shape selection and non-cherry-picked result counts."""

import tempfile
import unittest
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from scripts.run_experiment import concrete_shape, execution_group
from group_policies import select_tensor


class ExperimentShapeTest(unittest.TestCase):
    def test_conventional_token_input_is_unambiguous(self):
        values = [helper.make_tensor_value_info(name, TensorProto.INT64, [1, 128])
                  for name in ("input_ids", "attention_mask", "token_type_ids")]
        self.assertEqual(select_tensor(values, None, {TensorProto.INT64}, (2,),
                                       "--token-input").name, "input_ids")

    def test_ctc_feature_shape(self):
        model = helper.make_model(helper.make_graph(
            [helper.make_node("Identity", ["features"], ["logits"])], "ctc",
            [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, "time", 80])],
            [helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, "time", 80])]),
            opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "source.onnx"
            onnx.save_model(model, path)
            self.assertEqual(concrete_shape(path, "ctc"), "features:1,256,80")

    def test_raw_audio_ctc_shape(self):
        model = helper.make_model(helper.make_graph(
            [helper.make_node("Identity", ["audio"], ["output"])], "ctc",
            [helper.make_tensor_value_info("audio", TensorProto.FLOAT, ["batch", "samples"])],
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["batch", "samples"])]),
            opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "source.onnx"
            onnx.save_model(model, path)
            self.assertEqual(concrete_shape(path, "ctc"), "audio:1,16000")
            self.assertEqual(execution_group(path, "ctc", "initial"), "ctc")
            self.assertEqual(execution_group(path, "ctc", "final"), "ctc-waveform")

    def test_waveform_export_uses_waveform_group(self):
        model = helper.make_model(helper.make_graph(
            [helper.make_node("ReduceMean", ["mel"], ["wave"], axes=[1], keepdims=0)],
            "waveform", [helper.make_tensor_value_info("mel", TensorProto.FLOAT,
                                                       [1, 80, 128])],
            [helper.make_tensor_value_info("wave", TensorProto.FLOAT, [1, 128])]),
            opset_imports=[helper.make_opsetid("", 12)])
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "source.onnx"
            onnx.save_model(model, path)
            self.assertEqual(execution_group(path, "vocos", "initial"), "vocos")
            self.assertEqual(execution_group(path, "vocos", "final"), "hifigan")


if __name__ == "__main__":
    unittest.main()
