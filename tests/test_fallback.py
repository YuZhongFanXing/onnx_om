import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]


class FallbackTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.model = self.root / "source model.onnx"
        graph = helper.make_graph(
            [helper.make_node("Add", ["a", "b"], ["constant"]),
             helper.make_node("Add", ["x", "constant"], ["y"])],
            "fold-constants",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 2])],
            [numpy_helper.from_array(np.array([1, 2], dtype=np.float32), "a"),
             numpy_helper.from_array(np.array([3, 4], dtype=np.float32), "b")],
        )
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=8), self.model)
        self.source_bytes = self.model.read_bytes()
        self.output = self.root / "output model"
        binary = self.root / "bin"
        binary.mkdir()
        atc = binary / "atc"
        atc.write_text(f"#!{sys.executable}\n" + '''import json, os, sys
from pathlib import Path
options = dict(arg[2:].split("=", 1) for arg in sys.argv[1:])
stage = Path(options["output"]).parent.name
with open(os.environ["CALLS"], "a") as stream:
    stream.write(json.dumps({"stage": stage, "options": options}) + "\\n")
artifact = Path(options["output"] + ".om")
if os.environ.get("MOCK_MODE") == "missing":
    sys.exit(0)
if stage == os.environ.get("SUCCEED_STAGE"):
    artifact.write_bytes(b"SUCCESS")
    sys.exit(0)
artifact.write_bytes(b"PARTIAL-FAILED-OUTPUT")
print(os.environ.get("MOCK_ATC_ERROR", "Mock compiler failure"), file=sys.stderr)
exit_code = (os.environ.get("MOCK_ATC_EXIT", "17")
             if stage == os.environ.get("MOCK_ATC_EXIT_STAGE", stage) else "17")
sys.exit(int(exit_code))
''')
        atc.chmod(0o755)
        self.env = {**os.environ, "PATH": f"{binary}:{os.environ['PATH']}",
                    "ONNX_PYTHON": sys.executable, "CALLS": str(self.root / "calls.jsonl"),
                    "AUTO_FALLBACK": "1", "FALLBACK_OPSET": "0",
                    "FALLBACK_MSIT_EMPTY_SLICE": "0",
                    "FALLBACK_FUSION_SWITCH_FILE": ""}

    def run_workflow(self, stage="never", shape="x:1,2", **env):
        result = subprocess.run(
            ["bash", str(ROOT / "onnx_to_om.sh"), str(self.model), str(self.output), shape],
            env={**self.env, "SUCCEED_STAGE": stage, **env}, capture_output=True, text=True,
        )
        self.assertEqual(self.model.read_bytes(), self.source_bytes)
        self.report = json.loads(Path(str(self.output) + ".report.json").read_text())
        self.calls = [json.loads(line) for line in (self.root / "calls.jsonl").read_text().splitlines()]
        return result

    def assert_stages(self, stages):
        self.assertEqual([call["stage"] for call in self.calls], stages)

    def test_original_success_never_imports_simplifier(self):
        poison = self.root / "poison"
        poison.mkdir()
        (poison / "onnxsim.py").write_text("raise RuntimeError('simplifier must not be imported')\n")
        result = self.run_workflow("00-original", PYTHONPATH=str(poison), FALLBACK_OPSET="13")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original"])
        self.assertEqual(len(self.report["attempts"]), 1)
        self.assertEqual(self.report["successful_stage"], "00-original")

    def test_missing_atc_library_stops_graph_retries(self):
        result = self.run_workflow(
            MOCK_ATC_EXIT="127",
            MOCK_ATC_ERROR="atc.bin: error while loading shared libraries: "
                           "libascend_hal.so: cannot open shared object file")
        self.assertEqual(result.returncode, 127)
        self.assert_stages(["00-original"])
        self.assertEqual(self.report["status"], "environment_failed")
        self.assertIn("LD_LIBRARY_PATH", self.report["next_step"])

    def test_missing_atc_library_during_retry_stops_later_retries(self):
        result = self.run_workflow(
            MOCK_ATC_EXIT_STAGE="01-simplified", MOCK_ATC_EXIT="127",
            MOCK_ATC_ERROR="atc.bin: error while loading shared libraries: "
                           "libascend_hal.so: cannot open shared object file")
        self.assertEqual(result.returncode, 127)
        self.assert_stages(["00-original", "01-simplified"])
        self.assertEqual(self.report["status"], "environment_failed")

    def test_real_simplifier_then_success_stops_later_retries(self):
        result = self.run_workflow("01-simplified", FALLBACK_OPSET="13")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "01-simplified"])
        candidate = self.calls[1]["options"]["model"]
        self.assertLess(len(onnx.load(candidate).graph.node), len(onnx.load(self.model).graph.node))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        data = {"x": np.array([[7, 8]], dtype=np.float32)}
        expected = ort.InferenceSession(str(self.model), options, providers=["CPUExecutionProvider"]).run(None, data)
        actual = ort.InferenceSession(candidate, options, providers=["CPUExecutionProvider"]).run(None, data)
        np.testing.assert_allclose(actual[0], expected[0])
        self.assertEqual(Path(str(self.output) + ".om").read_bytes(), b"SUCCESS")

    def test_control_flow_is_simplified_and_compared_before_atc(self):
        then_branch = helper.make_graph(
            [helper.make_node("Add", ["x", "one"], ["then_y"])], "then", [],
            [helper.make_tensor_value_info("then_y", TensorProto.FLOAT, [1, 2])],
            [numpy_helper.from_array(np.ones((1, 2), np.float32), "one")],
        )
        else_branch = helper.make_graph(
            [helper.make_node("Sub", ["x", "one"], ["else_y"])], "else", [],
            [helper.make_tensor_value_info("else_y", TensorProto.FLOAT, [1, 2])],
            [numpy_helper.from_array(np.ones((1, 2), np.float32), "one")],
        )
        graph = helper.make_graph([
            helper.make_node("ReduceSum", ["x"], ["sum"], keepdims=0),
            helper.make_node("Greater", ["sum", "zero"], ["condition"]),
            helper.make_node("If", ["condition"], ["y"],
                             then_branch=then_branch, else_branch=else_branch),
        ], "conditional", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            [numpy_helper.from_array(np.asarray(0, np.float32), "zero")])
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)],
                                    ir_version=8), self.model)
        self.source_bytes = self.model.read_bytes()
        result = self.run_workflow("00-prepared-if", ONNX_RUNTIME_PYTHON=sys.executable)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-prepared-if"])
        self.assertEqual(self.report["preferred_control_flow"]["status"], "passed")
        self.assertTrue(self.report["numerical_equivalence_checked"])
        self.assertEqual(self.report["successful_stage"], "00-prepared-if")

    def test_real_opset_converter_runs_only_after_failed_compile(self):
        graph = helper.make_graph(
            [helper.make_node("Relu", ["x"], ["y"])], "supported-downgrade",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["N", 2])],
        )
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=8), self.model)
        self.source_bytes = self.model.read_bytes()
        result = self.run_workflow("03-opset", FALLBACK_OPSET="11")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "01-simplified", "03-opset"])
        candidate = onnx.load(self.calls[2]["options"]["model"])
        self.assertEqual(candidate.opset_import[0].version, 11)

    def test_official_shape_inference_retry(self):
        result = self.run_workflow("02-inferred")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "01-simplified", "02-inferred"])
        inlining = next(item for item in self.report["attempts"]
                        if item["stage"] == "prepare-inline-functions")
        self.assertEqual(inlining["status"], "skipped")
        candidate = onnx.load(self.calls[2]["options"]["model"])
        self.assertTrue(candidate.graph.value_info)
        self.assertEqual(self.report["successful_stage"], "02-inferred")

    def test_direct_compile_retries_checked_convtranspose_rewrite(self):
        graph = helper.make_graph(
            [helper.make_node("ConvTranspose", ["x", "weight"], ["y"], strides=[2])],
            "direct-convtranspose",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 6])],
            [numpy_helper.from_array(np.array([[[1, 2, 3, 4]]], dtype=np.float32), "weight")],
        )
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                  self.model)
        self.source_bytes = self.model.read_bytes()
        error = "EZ3002 Conv2DTranspose data type DT_INT64 of input [input_size] is not supported"
        result = self.run_workflow("00b-convtranspose", shape="x:1,1,2",
                                   MOCK_ATC_ERROR=error, ONNX_RUNTIME_PYTHON=sys.executable)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "00b-convtranspose"])
        self.assertTrue(self.report["numerical_equivalence_checked"])
        self.assertEqual(self.report["successful_stage"], "00b-convtranspose")
        self.assertEqual(self.report["attempts"][1]["cpu_parity"]["status"], "passed")

        self.output = self.root / "alternate output"
        (self.root / "calls.jsonl").unlink()
        result = self.run_workflow("01-simplified", shape="x:1,1,2",
                                   MOCK_ATC_ERROR=error, ONNX_RUNTIME_PYTHON=sys.executable)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "00b-convtranspose", "01-simplified"])
        self.assertFalse(self.report["numerical_equivalence_checked"])

    def test_random_convtranspose_uses_two_seeded_cpu_probes(self):
        graph = helper.make_graph([
            helper.make_node("RandomNormalLike", ["x"], ["noise"]),
            helper.make_node("Add", ["x", "noise"], ["mixed"]),
            helper.make_node("ConvTranspose", ["mixed", "weight"], ["y"], strides=[2]),
        ], "sampled-convtranspose",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1, 6])],
            [numpy_helper.from_array(np.array([[[1, 2, 3, 4]]], np.float32), "weight")])
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)],
                                    ir_version=8), self.model)
        self.source_bytes = self.model.read_bytes()
        inputs = []
        for index in (1, 2):
            path = self.root / f"sample-{index}.npz"
            np.savez(path, x=np.full((1, 1, 2), index, np.float32))
            inputs.append(path)
        result = self.run_workflow(
            "00b-convtranspose", shape="x:1,1,2",
            MOCK_ATC_ERROR="EZ3002 Conv2DTranspose data type DT_INT64 of input [input_size] is not supported",
            ONNX_RUNTIME_PYTHON=sys.executable,
            ONNX_PARITY_INPUTS=";".join(str(path) for path in inputs),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "00b-convtranspose"])
        parity = self.report["attempts"][1]["cpu_parity"]
        self.assertEqual(parity["status"], "passed")
        self.assertTrue(parity["stochastic_probe_seeded"])
        self.assertTrue(self.report["numerical_equivalence_checked"])

    def test_official_function_inliner_retries_unsupported_local_operator(self):
        function = helper.make_function(
            "example", "Double", ["a"], ["b"],
            [helper.make_node("Add", ["a", "a"], ["b"])],
            opset_imports=[helper.make_opsetid("", 14)],
        )
        graph = helper.make_graph(
            [helper.make_node("Double", ["x"], ["y"], domain="example")],
            "function-graph",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        )
        onnx.save(helper.make_model(
            graph, opset_imports=[helper.make_opsetid("", 14), helper.make_opsetid("example", 1)],
            functions=[function], ir_version=8,
        ), self.model)
        self.source_bytes = self.model.read_bytes()
        result = self.run_workflow("00a-inlined")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "00a-inlined"])
        candidate = onnx.load(self.calls[1]["options"]["model"])
        self.assertFalse(candidate.functions)
        self.assertEqual([node.op_type for node in candidate.graph.node], ["Add"])
        self.assertEqual(self.report["successful_stage"], "00a-inlined")

    def test_missing_opset_adapter_is_recorded_without_compiling_invalid_candidate(self):
        result = self.run_workflow(FALLBACK_OPSET="13")
        self.assertEqual(result.returncode, 17)
        self.assert_stages(["00-original", "01-simplified", "02-inferred"])
        self.assertIn("No Adapter", result.stdout)
        self.assertFalse(Path(str(self.output) + ".om").exists())

    def test_fusion_config_applied_only_on_last_retry(self):
        config = self.root / "fusion config.cfg"
        config.write_text('{"Switch": {}}')
        result = self.run_workflow("04-fusion", FALLBACK_FUSION_SWITCH_FILE=str(config))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "01-simplified", "02-inferred", "04-fusion"])
        self.assertNotIn("fusion_switch_file", self.calls[0]["options"])
        self.assertNotIn("fusion_switch_file", self.calls[1]["options"])
        self.assertEqual(self.calls[3]["options"]["fusion_switch_file"], str(config))

    def test_initial_fusion_is_preserved_on_original_and_graph_retries(self):
        """Keep the initial compiler fusion recipe across graph transformations."""
        config = self.root / "initial fusion.json"
        config.write_text('{"Switch":{"GraphFusion":{"SoftplusTanhMulPass":"off"}}}')
        content = config.read_bytes()
        result = self.run_workflow("02-inferred", ATC_FUSION_SWITCH_FILE=str(config))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "01-simplified", "02-inferred"])
        for call in self.calls:
            path = Path(call["options"]["fusion_switch_file"])
            self.assertNotEqual(path, config)
            self.assertEqual(path.read_bytes(), content)
        self.assertEqual(config.read_bytes(), content)
        self.assertEqual(self.report["initial_fusion_config"]["source"], str(config))

    def test_explicit_retry_fusion_replaces_initial_only_on_last_retry(self):
        """Apply a separately requested fusion recipe only to the final retry."""
        initial, retry = self.root / "initial.json", self.root / "retry.json"
        initial.write_text('{"Switch":{"GraphFusion":{"SoftplusTanhMulPass":"off"}}}')
        retry.write_text('{"Switch":{}}')
        result = self.run_workflow(
            "04-fusion",
            ATC_FUSION_SWITCH_FILE=str(initial),
            FALLBACK_FUSION_SWITCH_FILE=str(retry),
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "01-simplified", "02-inferred", "04-fusion"])
        for call in self.calls[:-1]:
            self.assertEqual(
                Path(call["options"]["fusion_switch_file"]).read_bytes(), initial.read_bytes()
            )
        self.assertEqual(self.calls[-1]["options"]["fusion_switch_file"], str(retry))

    def test_missing_initial_fusion_stops_before_compiler(self):
        """Reject a missing initial recipe before invoking a compiler."""
        result = subprocess.run(
            ["bash", str(ROOT / "onnx_to_om.sh"), str(self.model), str(self.output), "x:1,2"],
            env={**self.env, "ATC_FUSION_SWITCH_FILE": str(self.root / "missing.json")},
            capture_output=True,
            text=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("ATC_FUSION_SWITCH_FILE", result.stdout + result.stderr)
        self.assertFalse((self.root / "calls.jsonl").exists())


    def test_all_fail_preserves_errors_and_never_publishes_partial_om(self):
        result = self.run_workflow()
        self.assertEqual(result.returncode, 17)
        self.assert_stages(["00-original", "01-simplified", "02-inferred"])
        self.assertFalse(Path(str(self.output) + ".om").exists())
        self.assertEqual(self.report["status"], "failed")
        for call in self.calls:
            log = Path(call["options"]["output"]).parent / "atc.log"
            self.assertIn("Mock compiler failure", log.read_text())

    def test_unsupported_operator_is_reported_after_retries(self):
        result = self.run_workflow(
            MOCK_ATC_ERROR="Check op[/encoder/Gelu]'s type[Gelu] failed, it is not supported."
        )
        self.assertEqual(result.returncode, 17)
        self.assertEqual(self.report["unsupported_operators"],
                         [{"name": "/encoder/Gelu", "type": "Gelu"}])
        self.assertIn("CANN 8.0.0", self.report["next_step"])

    def test_msit_empty_slice_knowledge_retries_concat_failure(self):
        graph = helper.make_graph(
            [helper.make_node("Slice", ["x", "start", "empty_end", "axis"], ["empty"]),
             helper.make_node("Concat", ["empty", "x"], ["y"], axis=1)],
            "empty-slice-concat",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
            [numpy_helper.from_array(np.array([0], np.int64), "start"),
             numpy_helper.from_array(np.array([0], np.int64), "empty_end"),
             numpy_helper.from_array(np.array([1], np.int64), "axis")],
        )
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)],
                                    ir_version=8), self.model)
        self.source_bytes = self.model.read_bytes()
        msit = self.root / "bin" / "msit"
        msit.write_text(f"#!{sys.executable}\n" + '''import sys
import onnx
from onnx import helper
args = sys.argv
assert args[1:4] == ["debug", "surgeon", "optimize"]
assert args[args.index("--knowledges") + 1] == "KnowledgeEmptySliceFix"
model = onnx.load(args[args.index("--input") + 1])
model.graph.ClearField("node")
model.graph.node.extend([helper.make_node("Identity", ["x"], ["y"])])
onnx.save(model, args[args.index("--output-file") + 1])
''')
        msit.chmod(0o755)
        result = self.run_workflow(
            "01a-msit-empty-slice",
            FALLBACK_MSIT_EMPTY_SLICE="1",
            MOCK_ATC_ERROR="Check op[/concat]'s type[Concat] failed, it is not supported.",
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "01-simplified", "01a-msit-empty-slice"])
        candidate = onnx.load(self.calls[-1]["options"]["model"])
        self.assertEqual([node.op_type for node in candidate.graph.node], ["Identity"])

    def test_unsupported_concat_does_not_enable_model_specific_rewrite(self):
        result = self.run_workflow(
            MOCK_ATC_ERROR="Check op[/concat]'s type[Concat] failed, it is not supported."
        )
        self.assertEqual(result.returncode, 17)
        self.assert_stages(["00-original", "01-simplified", "02-inferred"])
        self.assertFalse(self.report["msit_empty_slice_requested"])

    def test_disabled_fallback_does_not_transform(self):
        result = self.run_workflow(AUTO_FALLBACK="0")
        self.assertEqual(result.returncode, 17)
        self.assert_stages(["00-original"])
        self.assertEqual(len(self.report["attempts"]), 1)

    def test_missing_output_is_failure_even_with_zero_exit(self):
        result = self.run_workflow(MOCK_MODE="missing")
        self.assertNotEqual(result.returncode, 0)
        self.assert_stages(["00-original", "01-simplified", "02-inferred"])
        self.assertFalse(Path(str(self.output) + ".om").exists())

    def test_transform_failure_can_continue_to_configured_fusion_retry(self):
        poison = self.root / "poison"
        poison.mkdir()
        (poison / "onnxsim.py").write_text("raise ImportError('unavailable simplifier')\n")
        config = self.root / "fusion.cfg"
        config.write_text('{"Switch": {}}')
        result = self.run_workflow("04-fusion", PYTHONPATH=str(poison), FALLBACK_FUSION_SWITCH_FILE=str(config))
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assert_stages(["00-original", "02-inferred", "04-fusion"])
        self.assertEqual(self.calls[2]["options"]["model"], self.calls[1]["options"]["model"])
        self.assertIn("unavailable simplifier", result.stdout)


if __name__ == "__main__":
    unittest.main()
