"""Test conservative graph-boundary recognition without invoking ATC."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import onnx
from export_contract import ContractViolation
from model_groups import plan
from model_recognition import recognize
from onnx import helper as h


def fixture():
    """Describe a complete Matcha interface independently of real weights."""
    model = h.make_model(
        h.make_graph(
            [],
            "fixture",
            [
                h.make_tensor_value_info("x", onnx.TensorProto.INT64, [1, 4]),
                h.make_tensor_value_info("x_length", onnx.TensorProto.INT64, [1]),
                h.make_tensor_value_info("noise_scale", onnx.TensorProto.FLOAT, [1]),
                h.make_tensor_value_info("length_scale", onnx.TensorProto.FLOAT, [1]),
            ],
            [h.make_tensor_value_info("mel", onnx.TensorProto.FLOAT, [1, 80, 4])],
        )
    )
    h.set_model_props(model, {"model_type": "matcha-tts"})
    return model


class RecognitionTest(unittest.TestCase):
    """Keep recognition evidence distinct from verified adapter eligibility."""

    def test_complete_interface_requires_metadata(self):
        """Do not classify arbitrary token graphs as complete Matcha."""
        model = fixture()
        self.assertEqual(recognize(model)["graph_kind"], "complete-model")
        model.ClearField("metadata_props")
        result = recognize(model)
        self.assertEqual(result["graph_kind"], "unknown")
        self.assertIsNone(result["auto_group"])
        self.assertEqual(result["candidates"], ["text-encoder", "parallel-acoustic"])

    def test_unseen_ctc_metadata_uses_shared_contract(self):
        """Route a new CTC export without registering its graph fingerprint."""
        from test_export_contract import build

        model, _, _ = build("ctc", 0, 4, 8, 3, 13)
        h.set_model_props(model, {"model_type": "example_ctc"})
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "new.onnx"
            onnx.save(model, source)
            with patch("subprocess.Popen", side_effect=AssertionError("No process")):
                report = plan(source, profiles=[])
            self.assertEqual(report["group"], "ctc")
            self.assertEqual(report["recognition"]["graph_kind"], "component")
            self.assertFalse(report["compiled"])
            self.assertEqual(list(Path(directory).iterdir()), [source])

    def test_full_matcha_route_requires_recorded_source(self):
        """Recognized family metadata cannot bypass the source fingerprint gate."""
        model = fixture()
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "full.onnx"
            onnx.save(model, source)
            with (
                patch("model_groups.onnx.checker.check_model"),
                patch("model_groups.matcha_history", return_value="wrong"),
            ):
                with self.assertRaises(ContractViolation) as error:
                    plan(source)
                self.assertEqual(error.exception.code, "ADAPTER_SOURCE")
            with (
                patch("model_groups.onnx.checker.check_model"),
                patch("model_groups.matcha_history"),
                patch("model_groups.sha256") as digest,
            ):
                from model_groups import matcha_history

                matcha_history.return_value = digest.return_value
                report = plan(source)
            self.assertEqual(report["group"], "matcha-full")
            self.assertEqual(report["selection"], "adapter")
            self.assertFalse(report["compiled"])
            self.assertIn("--matcha-optimization-python", report["conversion_command"])

    def test_vocos_interface_does_not_require_registered_fingerprint(self):
        """Require both semantic metadata and the spectral interface."""
        model = fixture()
        del model.graph.input[:]
        model.graph.input.append(
            h.make_tensor_value_info("mels", onnx.TensorProto.FLOAT, [1, 80, 256])
        )
        del model.graph.output[:]
        model.graph.output.extend(
            h.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [1, 513, 256])
            for name in ("mag", "x", "y")
        )
        h.set_model_props(model, {"model_type": "matcha-tts vocos"})
        self.assertEqual(recognize(model)["auto_group"], "vocos")
        model.graph.output.pop()
        self.assertIsNone(recognize(model)["auto_group"])

    def test_unseen_waveform_interface_is_only_a_candidate(self):
        model = h.make_model(h.make_graph(
            [], "waveform candidate",
            [h.make_tensor_value_info("features", onnx.TensorProto.FLOAT,
                                      [1, 80, 128]),
             h.make_tensor_value_info("denoise", onnx.TensorProto.FLOAT, [1])],
            [h.make_tensor_value_info("signal", onnx.TensorProto.FLOAT,
                                      [1, 33024])],
        ))
        result = recognize(model)
        self.assertEqual(result["graph_kind"], "unknown")
        self.assertEqual(result["candidates"], ["hifigan"])
        self.assertIsNone(result["auto_group"])
        self.assertFalse(result["architecture_verified"])
        model.graph.output[0].type.tensor_type.shape.dim.add().dim_value = 1
        self.assertEqual(recognize(model)["candidates"], [])

    def test_named_waveform_interface_routes_without_model_fingerprint(self):
        model = h.make_model(h.make_graph(
            [], "waveform component",
            [h.make_tensor_value_info("mel", onnx.TensorProto.FLOAT, [1, 100, 128])],
            [h.make_tensor_value_info("audio", onnx.TensorProto.FLOAT, [1, 32768])],
        ))
        result = recognize(model)
        self.assertEqual(result["auto_group"], "hifigan")
        self.assertFalse(result["architecture_verified"])

    def test_waveform_with_rank_three_mono_output_and_auxiliary_features(self):
        model = h.make_model(h.make_graph(
            [], "waveform component",
            [h.make_tensor_value_info("denoised", onnx.TensorProto.FLOAT,
                                      [1, "time", 100]),
             h.make_tensor_value_info("reference", onnx.TensorProto.FLOAT,
                                      [1, 1, 100]),
             h.make_tensor_value_info("gain", onnx.TensorProto.FLOAT, [1])],
            [h.make_tensor_value_info("output_audio", onnx.TensorProto.FLOAT,
                                      [1, 1, "samples"])],
        ))
        result = recognize(model)
        self.assertEqual(result["auto_group"], "hifigan")
        self.assertEqual(result["feature_input"], "denoised")
        model.graph.input[1].type.tensor_type.shape.dim[1].dim_value = 8
        self.assertIsNone(recognize(model)["auto_group"])
