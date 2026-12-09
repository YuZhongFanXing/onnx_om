"""Exercise generic terminal PCM extraction and host reconstruction."""

import tempfile
import unittest
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from model_groups import plan
from model_recognition import recognize
from scripts.check_pcm_parity import compare
from scripts.pcm_output import analyze, split


def fixture():
    nodes = [
        helper.make_node("Identity", ["denoised"], ["normalized"]),
        helper.make_node("Constant", [], ["scale"], value=helper.make_tensor(
            "scale_value", TensorProto.FLOAT, [], [32767.0])),
        helper.make_node("Mul", ["normalized", "scale"], ["scaled"]),
        helper.make_node("Cast", ["scaled"], ["output_audio"], to=TensorProto.INT16),
    ]
    model = helper.make_model(helper.make_graph(
        nodes, "pcm", [helper.make_tensor_value_info("denoised", TensorProto.FLOAT,
                                                      [1, 1, 4])],
        [helper.make_tensor_value_info("output_audio", TensorProto.INT16, [1, 1, 4])]),
        opset_imports=[helper.make_opsetid("", 17)])
    return model


class PcmOutputTest(unittest.TestCase):
    def test_auto_plan_and_exact_cpu_reconstruction(self):
        model = fixture()
        self.assertEqual(recognize(model)["auto_group"], "hifigan")
        self.assertEqual(analyze(model)["float_output"], "normalized")
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.onnx"
            candidate = Path(directory) / "candidate.onnx"
            onnx.save(model, source)
            report = plan(source, profiles=[])
            self.assertEqual(report["selection"], "pcm_output_adapter")
            adapter = split(source, candidate)
            self.assertEqual(adapter["scale"], 32767.0)
            self.assertEqual(compare(source, candidate, adapter, "denoised:1,1,4")
                             ["status"], "passed")

    def test_unrelated_integer_output_is_not_pcm(self):
        model = fixture()
        model.graph.output[0].name = "labels"
        self.assertIsNone(analyze(model))
        model = fixture()
        model.graph.output.add().CopyFrom(helper.make_tensor_value_info(
            "other", TensorProto.FLOAT, [1, 1, 4]))
        self.assertIsNone(analyze(model))


if __name__ == "__main__":
    unittest.main()
