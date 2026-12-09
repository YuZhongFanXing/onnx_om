"""Unified planning selects usable routes and preserves failed-attempt evidence."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto, helper

from scripts.auto_compile import _run, compile_all, plan
from scripts.generate_valid_inputs import generate
from tests.test_auto_parallel_boundaries import fixture


ROOT = Path(__file__).resolve().parents[1]


def simple_model(path, dynamic=False):
    dims = ["batch", 2] if dynamic else [1, 2]
    graph = helper.make_graph(
        [helper.make_node("Identity", ["features"], ["prediction"])], "simple",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, dims)],
        [helper.make_tensor_value_info("prediction", TensorProto.FLOAT, dims)])
    onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                    path)


class AutoCompileTest(unittest.TestCase):
    def test_generated_flow_inputs_are_distinct_and_executable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "flow.onnx"
            graph = helper.make_graph([
                helper.make_node("RandomNormalLike", ["mean"], ["noise"]),
                helper.make_node("Mul", ["noise", "sigma"], ["state"]),
                helper.make_node("Sub", ["state", "mean"], ["estimate"]),
                helper.make_node("Mul", ["estimate", "dt"], ["scaled"]),
                helper.make_node("Add", ["state", "scaled"], ["result"]),
            ], "flow", [helper.make_tensor_value_info("mean", TensorProto.FLOAT,
                                                       [1, 1, 2])],
                [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 1, 2])],
                [helper.make_tensor("sigma", TensorProto.FLOAT, [], [0.5]),
                 helper.make_tensor("dt", TensorProto.FLOAT, [], [0.25])])
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            source)
            planned = plan(source, generate_inputs=True)
            self.assertEqual(planned["strategies"][0]["name"], "flow_sampler")
            self.assertTrue(planned["strategies"][0]["generated_inputs_required"])
            report = generate(source, "mean:1,1,2", root / "probes")
            self.assertEqual(report["status"], "validated")
            with np.load(report["inputs"][0]) as first, np.load(report["inputs"][1]) as second:
                self.assertFalse(np.array_equal(first["mean"], second["mean"]))
            self.assertEqual(plan(source, report["inputs"])["strategies"][0]["name"],
                             "flow_sampler")

    def test_symbolic_flow_profile_is_selected_from_declared_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "flow.onnx"
            graph = helper.make_graph([
                helper.make_node("RandomNormalLike", ["mean"], ["noise"]),
                helper.make_node("Mul", ["noise", "sigma"], ["state"]),
                helper.make_node("Sub", ["state", "mean"], ["estimate"]),
                helper.make_node("Mul", ["estimate", "dt"], ["scaled"]),
                helper.make_node("Add", ["state", "scaled"], ["result"]),
            ], "symbolic flow",
                [helper.make_tensor_value_info("mean", TensorProto.FLOAT,
                                               ["batch_size", 1, "time"])],
                [helper.make_tensor_value_info("result", TensorProto.FLOAT,
                                               ["batch_size", 1, "time"])],
                [helper.make_tensor("sigma", TensorProto.FLOAT, [], [0.5]),
                 helper.make_tensor("dt", TensorProto.FLOAT, [], [0.25])])
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            source)
            report = plan(source, generate_inputs=True, frames=24)
            self.assertEqual(report["input_shape"], "mean:1,1,24")
            self.assertEqual(report["profile_source"], "symbolic_defaults")
            self.assertEqual(report["strategies"][0]["name"], "flow_sampler")

    def test_generated_inputs_group_by_output_shape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "variable.onnx"
            simple_model(source)

            class VariableSession:
                def run(self, _names, feed):
                    value = round(float(feed["features"][0, 0]), 2)
                    size = 5 if value >= 1.03 else int(value * 100) - 98
                    return [np.ones((1, size), np.float32)]

            with patch("scripts.generate_valid_inputs.ort.InferenceSession",
                       return_value=VariableSession()):
                report = generate(source, "features:1,2", root / "probes")
            self.assertEqual(report["candidates_tried"], 5)
            self.assertEqual(report["output_signature"], [("float32", (1, 5))])
            self.assertEqual(len(report["inputs"]), 2)

    def test_symbolic_profiles_cover_text_and_image_without_guessing_unknown_axes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            text_model = root / "text.onnx"
            graph = helper.make_graph([
                helper.make_node("Identity", ["input_ids"], ["output"]),
            ], "text", [helper.make_tensor_value_info("input_ids", TensorProto.INT64,
                                                        ["batch_size", "sequence_length"])],
                [helper.make_tensor_value_info("output", TensorProto.INT64,
                                               ["batch_size", "sequence_length"])])
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            text_model)
            report = plan(text_model, tokens=64)
            self.assertEqual(report["input_shape"], "input_ids:1,64")
            self.assertEqual(report["profile_assumptions"],
                             {"batch_size": 1, "sequence_length": 64})

            image_model = root / "image.onnx"
            graph = helper.make_graph([
                helper.make_node("Identity", ["image"], ["output"]),
            ], "image", [helper.make_tensor_value_info("image", TensorProto.FLOAT,
                                                         ["N", 3, "H", "W"])],
                [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                               ["N", 3, "H", "W"])])
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            image_model)
            self.assertEqual(plan(image_model, image_size=192)["input_shape"],
                             "image:1,3,192,192")

            unknown_model = root / "unknown.onnx"
            graph = helper.make_graph([
                helper.make_node("Identity", ["features"], ["output"]),
            ], "unknown", [helper.make_tensor_value_info("features", TensorProto.FLOAT,
                                                           ["batch", "mystery"])],
                [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                               ["batch", "mystery"])])
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            unknown_model)
            self.assertEqual(plan(unknown_model)["status"], "unavailable")

    def test_uninformative_symbols_use_unambiguous_input_roles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = (
                ("input_ids", TensorProto.INT64, ["dim_0", "dim_1"],
                 "input_ids:1,64"),
                ("wav", TensorProto.FLOAT, ["dim_0", "dim_1"],
                 "wav:1,8000"),
                ("features", TensorProto.FLOAT, ["dim_0", "dim_1", 80],
                 "features:1,48,80"),
                ("mel", TensorProto.FLOAT, ["dim_0", 100, "dim_2"],
                 "mel:1,100,48"),
                ("image", TensorProto.FLOAT, ["dim_0", 3, "dim_2", "dim_3"],
                 "image:1,3,192,192"),
                ("image", TensorProto.FLOAT, [None, 3, None, None],
                 "image:1,3,192,192"),
            )
            for index, (name, dtype, dims, expected) in enumerate(cases):
                source = root / f"anonymous-{index}.onnx"
                graph = helper.make_graph(
                    [helper.make_node("Identity", [name], ["output"])], "anonymous",
                    [helper.make_tensor_value_info(name, dtype, dims)],
                    [helper.make_tensor_value_info("output", dtype, dims)])
                onnx.save_model(helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 17)]), source)
                report = plan(source, tokens=64, frames=48, image_size=192,
                              audio_samples=8000)
                self.assertEqual(report["input_shape"], expected)
                self.assertEqual(report["profile_source"], "symbolic_defaults")
                if index == len(cases) - 1:
                    self.assertEqual(report["profile_assumptions"],
                                     {"image[0]": 1, "image[2]": 192,
                                      "image[3]": 192})

    def test_waveform_and_mel_symbols_select_distinct_time_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = (
                ("wav", [1, "samples"], "wav:1,16000"),
                ("input_values", ["batch", "length"], "input_values:1,16000"),
                ("mel", ["batch_size", 80, "mel_length"], "mel:1,80,128"),
                ("mel", [1, 100, "F"], "mel:1,100,128"),
                ("denoised", [1, "max_duration", 100], "denoised:1,128,100"),
            )
            for index, (name, dims, expected) in enumerate(cases):
                source = root / f"profile-{index}.onnx"
                graph = helper.make_graph([
                    helper.make_node("Identity", [name], ["output"]),
                ], "profile", [helper.make_tensor_value_info(name, TensorProto.FLOAT,
                                                               dims)],
                    [helper.make_tensor_value_info("output", TensorProto.FLOAT, dims)])
                onnx.save_model(helper.make_model(
                    graph, opset_imports=[helper.make_opsetid("", 17)]), source)
                self.assertEqual(plan(source)["input_shape"], expected)
            self.assertEqual(plan(root / "profile-0.onnx", audio_samples=8000)[
                "input_shape"], "wav:1,8000")

    def test_strategy_timeout_terminates_process_group(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "timeout.log"
            code, timed_out = _run(
                [sys.executable, "-c", "import time; time.sleep(30)"],
                log, dict(os.environ), timeout=1)
            self.assertEqual(code, 124)
            self.assertTrue(timed_out)

    def test_plan_is_read_only_and_static_graph_uses_direct_route(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "simple.onnx"
            simple_model(source)
            result = subprocess.run(
                ["bash", str(ROOT / "onnx_to_om.sh"), "--auto-plan", str(source)],
                env={**os.environ, "ONNX_RUNTIME_PYTHON": sys.executable},
                capture_output=True, text=True, check=True)
            report = json.loads(result.stdout)
            self.assertEqual(report["input_shape"], "features:1,2")
            self.assertEqual([item["name"] for item in report["strategies"]], ["direct"])
            self.assertEqual(sorted(path.name for path in Path(directory).iterdir()),
                             ["simple.onnx"])

    def test_samples_fix_dynamic_inputs_and_must_agree(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "dynamic.onnx"
            simple_model(source, dynamic=True)
            first, second = root / "first.npz", root / "second.npz"
            np.savez(first, features=np.zeros((3, 2), np.float32))
            np.savez(second, features=np.ones((3, 2), np.float32))
            self.assertEqual(plan(source, [first, second])["input_shape"], "features:3,2")
            np.savez(second, features=np.ones((4, 2), np.float32))
            with self.assertRaisesRegex(ValueError, "shapes differ"):
                plan(source, [first, second])
            np.savez(second, features=np.ones((3, 2), np.float64))
            with self.assertRaisesRegex(ValueError, "dtype"):
                plan(source, [first, second])

    def test_failed_component_route_can_fall_back_to_direct(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "parallel.onnx"
            onnx.save(fixture(), source)
            binary = root / "bin"
            binary.mkdir()
            atc = binary / "atc"
            atc.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                "from pathlib import Path\n"
                "prefix = next(arg.split('=', 1)[1] for arg in sys.argv[1:] "
                "if arg.startswith('--output='))\n"
                "Path(prefix + '.om').write_bytes(b'compiled')\n"
            )
            atc.chmod(0o755)
            environment = dict(os.environ)
            environment.update(PATH=f"{binary}:{environment.get('PATH', '')}",
                               ONNX_PYTHON=sys.executable,
                               ONNX_RUNTIME_PYTHON=sys.executable)
            environment.pop("ATC_HOST_ENV_OS", None)
            environment.pop("ATC_HOST_ENV_CPU", None)
            with patch.dict(os.environ, environment, clear=True):
                report = compile_all(source, root / "result", tokens=4, frames=4,
                                     timeout=30)
            self.assertEqual(report["status"], "compiled")
            self.assertEqual(report["selected_strategy"], "direct")
            self.assertEqual(report["attempts"][0]["strategy"], "parallel_components")
            self.assertEqual(report["attempts"][0]["status"], "failed")
            self.assertEqual(report["attempts"][-1]["status"], "compiled")
            self.assertEqual(len(report["oms"]), 1)
            self.assertEqual(report["scope"], "full_onnx_graph")
            self.assertTrue((root / "result/auto-report.json").is_file())

    def test_missing_compiler_library_stops_other_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            planned = {"status": "planned", "source": str(root / "source.onnx"),
                       "input_shape": "features:1,2", "sample_inputs": [],
                       "strategies": [{"name": "group_auto", "scope": "group_contract"},
                                      {"name": "direct", "scope": "full_onnx_graph"}],
                       "rejected": [], "board_status": "not_run"}

            def missing_library(_command, log, _environment, _timeout):
                log.write_text("atc.bin: error while loading shared libraries: "
                               "libascend_hal.so\n")
                return 127, False

            with patch("scripts.auto_compile.plan", return_value=planned), \
                    patch("scripts.auto_compile._run", side_effect=missing_library) as execute:
                report = compile_all(root / "source.onnx", root / "output")
            self.assertEqual(execute.call_count, 1)
            self.assertEqual(report["status"], "environment_failed")
            self.assertEqual(report["attempts"][0]["status"], "environment_failed")
            self.assertFalse(report["compiled"])

    def test_invalid_compiler_python_stops_other_routes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            planned = {"status": "planned", "source": str(root / "source.onnx"),
                       "input_shape": "features:1,2", "sample_inputs": [],
                       "strategies": [{"name": "group_auto", "scope": "group_contract"},
                                      {"name": "direct", "scope": "full_onnx_graph"}],
                       "rejected": [], "board_status": "not_run"}

            def invalid_python(_command, log, _environment, _timeout):
                log.write_text("PATH is invalid when executing the cmd "
                               "python3-config --prefix.\n")
                return 255, False

            with patch("scripts.auto_compile.plan", return_value=planned), \
                    patch("scripts.auto_compile._run", side_effect=invalid_python) as execute:
                report = compile_all(root / "source.onnx", root / "output")
            self.assertEqual(execute.call_count, 1)
            self.assertEqual(report["status"], "environment_failed")
            self.assertIn("ONNX_PYTHON", report["next_step"])

    def test_block_limit_retries_only_automatic_temporal_profiles(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "temporal.onnx"
            graph = helper.make_graph([
                helper.make_node("Identity", ["features"], ["prediction"]),
            ], "temporal", [helper.make_tensor_value_info("features", TensorProto.FLOAT,
                                                            [1, "frames"])],
                [helper.make_tensor_value_info("prediction", TensorProto.FLOAT,
                                               [1, "frames"])])
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            source)

            def block_until_short(command, log, _environment, _timeout):
                if command[-1] != "features:1,16":
                    log.write_text("Set2d current block_numer 32768 exceeds 32767\n")
                    return 255, False
                artifact = Path(command[-2] + ".om")
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_bytes(b"compiled")
                log.write_text("compiled\n")
                return 0, False

            with patch("scripts.auto_compile._run", side_effect=block_until_short):
                result = compile_all(source, root / "automatic")
            self.assertEqual(result["status"], "compiled")
            self.assertEqual(result["input_shape"], "features:1,16")
            self.assertEqual(result["initial_input_shape"], "features:1,128")
            self.assertEqual([item["input_shape"] for item in result["attempts"]],
                             [f"features:1,{size}" for size in (128, 64, 32, 16)])

            with patch("scripts.auto_compile._run", side_effect=block_until_short):
                result = compile_all(source, root / "explicit",
                                     explicit_shape="features:1,128")
            self.assertEqual(result["status"], "failed")
            self.assertEqual(len(result["attempts"]), 1)


if __name__ == "__main__":
    unittest.main()
