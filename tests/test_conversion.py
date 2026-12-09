import os
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]


class ConversionTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.model = self.root / "sample.onnx"
        inputs = [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", "T", 80]),
            helper.make_tensor_value_info("x_lens", TensorProto.INT64, ["N"]),
        ]
        graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["output"])],
            "test",
            inputs,
            [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["N", "T", 80])],
        )
        onnx.save(helper.make_model(graph), str(self.model))

        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        atc = bin_dir / "atc"
        atc.write_text(
            "#!/bin/sh\n"
            ": > \"$FAKE_ATC_MARKER\"\n"
            "printf '%s\\n' \"$@\"\n"
            "[ \"${FAKE_ATC_FAIL:-0}\" = 1 ] && exit 17\n"
            "for arg in \"$@\"; do\n"
            "  case $arg in --output=*) output=${arg#--output=} ;; esac\n"
            "done\n"
            "[ \"${FAKE_ATC_NO_OUTPUT:-0}\" = 1 ] && exit 0\n"
            "[ \"${FAKE_ATC_HOST_SUFFIX:-0}\" = 1 ] && output=${output}_linux_aarch64\n"
            "printf 'OM' > \"${output}.om\"\n"
        )
        atc.chmod(0o755)
        install_info = self.root / f"{os.uname().machine}-linux" / "ascend_toolkit_install.info"
        install_info.parent.mkdir()
        install_info.write_text("version=8.0.0\n")
        self.env = dict(os.environ)
        self.env["PATH"] = f"{bin_dir}:{self.env['PATH']}"
        self.env["ONNX_PYTHON"] = sys.executable
        self.marker = self.root / "atc_called"
        self.env["FAKE_ATC_MARKER"] = str(self.marker)

    def run_convert(self, output, shape="x:1,256,80;x_lens:1", **extra_env):
        args = ["bash", str(ROOT / "onnx_to_om.sh"), str(self.model), str(output)]
        if shape is not None:
            args.append(shape)
        return subprocess.run(
            args,
            text=True,
            capture_output=True,
            env={**self.env, **extra_env},
        )

    def test_inspection_lists_actual_inputs(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "inspect_onnx.py"), str(self.model)],
            text=True,
            capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("x: FLOAT [N,T,80]", result.stdout)
        self.assertIn("x_lens: INT64 [N]", result.stdout)
        self.assertIn("x:<N>,<T>,80;x_lens:<N>", result.stdout)

    def test_invalid_onnx_is_reported_before_atc(self):
        self.model.write_bytes(b"not an ONNX model")
        output = self.root / "invalid"
        result = self.run_convert(output)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Cannot read ONNX model", result.stdout)
        self.assertFalse(output.with_suffix(".om").exists())
        self.assertFalse(self.marker.exists())
        self.assertIn("Cannot read ONNX model", output.with_suffix(".atc.log").read_text())

    def test_dynamic_model_without_shape_stops_before_atc(self):
        output = self.root / "no_shape"
        result = self.run_convert(output, shape=None)
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(self.marker.exists())
        log = output.with_suffix(".atc.log").read_text()
        self.assertIn("INPUT_SHAPE is required", log)
        self.assertIn("x:<N>,<T>,80;x_lens:<N>", log)
        self.assertIn("Preflight failed", log)
        self.assertNotIn("<ONNX static shape>", log)

    def test_static_model_without_shape_compiles(self):
        model = onnx.load(str(self.model))
        for item, shape in zip(model.graph.input, [[1, 256, 80], [1]]):
            for dimension, size in zip(item.type.tensor_type.shape.dim, shape):
                dimension.dim_value = size
        onnx.save(model, str(self.model))
        output = self.root / "static"
        result = self.run_convert(output, shape=None)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertTrue(self.marker.exists())
        log = output.with_suffix(".atc.log").read_text()
        self.assertIn("<ONNX static shape>", log)
        self.assertNotIn("--input_shape=", log)

    def test_dynamic_input_ids_uses_default_token_length(self):
        graph = helper.make_graph(
            [helper.make_node("Identity", ["input_ids"], ["output"])],
            "text-encoder", [helper.make_tensor_value_info("input_ids", TensorProto.INT64, ["batch", "tokens"])],
            [helper.make_tensor_value_info("output", TensorProto.INT64, ["batch", "tokens"])],
        )
        onnx.save(helper.make_model(graph), str(self.model))
        output = self.root / "text_default"
        result = self.run_convert(output, shape=None)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        log = output.with_suffix(".atc.log").read_text()
        self.assertIn("Selected input shape: input_ids:1,128", log)
        self.assertIn("--input_shape=input_ids:1,128", log)

        explicit = self.root / "text_explicit"
        result = self.run_convert(explicit, shape="input_ids:1,256")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("--input_shape=input_ids:1,256", explicit.with_suffix(".atc.log").read_text())

    def test_invalid_shapes_stop_before_atc(self):
        cases = [
            ("speech:1,256,80;x_lens:1", "Unknown input"),
            ("x:1,256,80", "Missing input"),
            ("x:1,256;x_lens:1", "expected 3 dimensions"),
            ("x:1,256,560;x_lens:1", "expected 80"),
            ("x:1,-1,80;x_lens:1", "positive integers"),
            ("x:1,<T>,80;x_lens:1", "positive integers"),
            ("x:1,256,80;x_lens:2", "inconsistent sizes"),
            ("x:1,256,80;x_lens:1;x_lens:1", "Duplicate input"),
        ]
        for index, (shape, message) in enumerate(cases):
            with self.subTest(shape=shape):
                output = self.root / f"bad_shape_{index}"
                result = self.run_convert(output, shape=shape)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(self.marker.exists())
                self.assertIn(message, output.with_suffix(".atc.log").read_text())

    def test_conversion_records_configuration_and_checks_output(self):
        output = self.root / "out" / "sample_256"
        result = self.run_convert(output)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(output.with_suffix(".om").read_bytes(), b"OM")
        log = output.with_suffix(".atc.log").read_text()
        self.assertIn("CANN version: 8.0.0", log)
        self.assertIn("SoC version: Ascend310B1", log)
        self.assertIn("Selected input shape: x:1,256,80;x_lens:1", log)
        self.assertIn("--input_shape=x:1,256,80;x_lens:1", log)
        self.assertIn("Model SHA256:", log)
        report = json.loads(output.with_suffix(".report.json").read_text())
        self.assertEqual(report["source_assets"][0]["path"], str(self.model))
        self.assertEqual(len(report["output_sha256"]), 64)
        self.assertNotEqual(self.run_convert(output).returncode, 0)

    def test_cross_architecture_target_is_passed_to_atc(self):
        output = self.root / "cross_arch"
        result = self.run_convert(output, ATC_HOST_ENV_OS="linux", ATC_HOST_ENV_CPU="aarch64")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        log = output.with_suffix(".atc.log").read_text()
        self.assertIn("--host_env_os=linux", log)
        self.assertIn("--host_env_cpu=aarch64", log)

    def test_cross_architecture_artifact_is_published(self):
        output = self.root / "cross_arch_suffix"
        result = self.run_convert(output, ATC_HOST_ENV_OS="linux", ATC_HOST_ENV_CPU="aarch64",
                                  FAKE_ATC_HOST_SUFFIX="1")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(output.with_suffix(".om").read_bytes(), b"OM")

    def test_missing_target_libraries_stop_before_atc(self):
        output = self.root / "missing_target_libraries"
        result = self.run_convert(output, ATC_HOST_ENV_OS="linux", ATC_HOST_ENV_CPU="aarch64",
                                  ASCEND_OPP_PATH=str(self.root / "missing_opp"))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Missing ATC target host libraries", result.stdout)
        self.assertFalse(self.marker.exists())

    def test_atc_failure_and_missing_output_are_not_success(self):
        failed = self.root / "failed"
        result = self.run_convert(failed, FAKE_ATC_FAIL="1")
        self.assertEqual(result.returncode, 17)
        self.assertTrue(failed.with_suffix(".atc.log").exists())
        self.assertIn("ATC failed (exit 17)", failed.with_suffix(".atc.log").read_text())
        missing = self.root / "missing"
        result = self.run_convert(missing, FAKE_ATC_NO_OUTPUT="1")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("missing or empty", result.stdout)


if __name__ == "__main__":
    unittest.main()
