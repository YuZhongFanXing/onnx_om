"""Specify text-backbone preparation independently of a model publisher or ATC."""

import json
import os
import shlex
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx.reference import ReferenceEvaluator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_contract import ContractViolation
from group_policies import describe_contract
from model_groups import execute, plan

ROOT = Path(__file__).resolve().parents[1]


def fixture(dtype=T.INT64, dynamic=False):
    """Build a masked embedding graph with several inputs and retained outputs."""
    frames = "tokens" if dynamic else 4
    return h.make_model(
        h.make_graph(
            [
                h.make_node("Gather", ["embedding", "ids"], ["hidden"]),
                h.make_node("Cast", ["mask"], ["mask_float"], to=T.FLOAT),
                h.make_node("Unsqueeze", ["mask_float", "axes"], ["mask_3d"]),
                h.make_node("Mul", ["hidden", "mask_3d"], ["states"]),
                h.make_node("Identity", ["positions"], ["position_copy"]),
            ],
            "synthetic text backbone",
            [
                h.make_tensor_value_info("ids", dtype, [1, frames]),
                h.make_tensor_value_info("mask", T.BOOL, [1, frames]),
                h.make_tensor_value_info("positions", T.INT64, [1, frames]),
            ],
            [
                h.make_tensor_value_info("states", T.FLOAT, [1, frames, 3]),
                h.make_tensor_value_info("position_copy", T.INT64, [1, frames]),
            ],
            [
                nh.from_array(np.arange(24, dtype=np.float32).reshape(8, 3), "embedding"),
                nh.from_array(np.array([2], dtype=np.int64), "axes"),
            ],
        ),
        opset_imports=[h.make_opsetid("", 13)],
        ir_version=8,
    )


class TextEncoderTest(unittest.TestCase):
    """Cover token roles, immutable weights, interface preservation and CLI routing."""

    def test_prepare_preserves_all_inputs_outputs_types_and_external_weights(self):
        """Prepare INT32/INT64 tokens without losing masks, positions or outputs."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for dtype, numpy_type in ((T.INT32, np.int32), (T.INT64, np.int64)):
                with self.subTest(dtype=dtype):
                    case = root / str(dtype)
                    case.mkdir()
                    source = case / "model.onnx"
                    graph = fixture(dtype)
                    onnx.save_model(
                        graph,
                        source,
                        save_as_external_data=True,
                        all_tensors_to_one_file=True,
                        location="weights.bin",
                        size_threshold=0,
                    )
                    originals = {p.name: p.read_bytes() for p in case.iterdir()}
                    with patch("subprocess.Popen", side_effect=AssertionError("No compiler")):
                        report = plan(source, group="text-encoder", token_input="ids")
                        self.assertEqual(execute(report, case / "out", compile_model=False), 0)
                    prepared = onnx.load(case / "out.group/model.onnx")
                    self.assertEqual(
                        [v.name for v in prepared.graph.input], ["ids", "mask", "positions"]
                    )
                    self.assertEqual(
                        [v.name for v in prepared.graph.output], ["states", "position_copy"]
                    )
                    self.assertEqual(prepared.graph.input[0].type.tensor_type.elem_type, dtype)
                    self.assertEqual(len(report["source_assets"]), 2)
                    feeds = {
                        "ids": np.array([[1, 2, 0, 3]], dtype=numpy_type),
                        "mask": np.array([[True, True, False, True]]),
                        "positions": np.arange(4, dtype=np.int64).reshape(1, 4),
                    }
                    before = ReferenceEvaluator(onnx.load(source)).run(None, feeds)
                    after = ReferenceEvaluator(prepared).run(None, feeds)
                    for left, right in zip(before, after):
                        np.testing.assert_array_equal(left, right)
                    for name, content in originals.items():
                        self.assertEqual((case / name).read_bytes(), content)
                    result = json.loads((case / "out.group/result.json").read_text())
                    self.assertEqual(result["status"], "prepared")
                    self.assertEqual(result["token_input"], "ids")
                    self.assertFalse(result["compiled"])
                    self.assertFalse(result["numerical_equivalence_checked"])
                    self.assertFalse(list(case.rglob("*.om")))

    def test_token_role_and_complete_shapes_are_explicit(self):
        """Do not guess between IDs and positions or default dynamic token lengths."""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            onnx.save(fixture(dynamic=True), source)
            for kwargs, code in (
                ({"token_input": "ids"}, "INPUT_SHAPE"),
                ({"token_input": "ids", "shape": "ids:1,4"}, "INPUT_SHAPE"),
                ({"shape": "ids:1,4;mask:1,4;positions:1,4"}, "INTERFACE_ROLE"),
                ({"feature_input": "ids"}, "INTERFACE_ROLE"),
                ({"feature_input": "ids", "token_input": "ids"}, "INTERFACE_ROLE"),
            ):
                with self.subTest(kwargs=kwargs), self.assertRaises(ContractViolation) as error:
                    plan(source, group="text-encoder", **kwargs)
                self.assertEqual(error.exception.code, code)
            with patch("subprocess.Popen", side_effect=AssertionError("Read-only")):
                report = plan(
                    source,
                    group="text-encoder",
                    token_input="ids",
                    shape="ids:1,4;mask:1,4;positions:1,4",
                )
            command = shlex.split(report["conversion_command"])
            self.assertIn("--token-input", command)
            self.assertNotIn("--feature-input", command)
            self.assertEqual(report["contract"]["definition"]["graph"]["id"], "text-components/1")
            self.assertEqual(
                describe_contract("ctc")["definition"]["graph"]["id"], "speech-components/1"
            )
            self.assertEqual(list(Path(directory).iterdir()), [source])
            with self.assertRaises(ContractViolation):
                plan(source, group="ctc", token_input="ids")

    def test_invalid_token_type_output_role_and_token_axis_are_rejected(self):
        """Reject masks as token IDs, ambiguous hidden states and shortened sequences."""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            onnx.save(fixture(), source)
            with self.assertRaises(ContractViolation) as error:
                plan(source, group="text-encoder", token_input="mask")
            self.assertEqual(error.exception.code, "INTERFACE_ROLE")
            graph = fixture()
            graph.graph.output.append(h.make_tensor_value_info("hidden", T.FLOAT, [1, 4, 3]))
            onnx.save(graph, source)
            with self.assertRaises(ContractViolation) as error:
                plan(source, group="text-encoder", token_input="ids")
            self.assertEqual(error.exception.code, "INTERFACE_ROLE")
            report = plan(source, group="text-encoder", token_input="ids", primary_output="states")
            self.assertEqual(report["primary_output"], "states")
            graph.graph.node.append(
                h.make_node("ReduceMean", ["states"], ["short"], axes=[1], keepdims=1)
            )
            graph.graph.output.append(h.make_tensor_value_info("short", T.FLOAT, [1, 1, 3]))
            onnx.save(graph, source)
            with self.assertRaises(ContractViolation) as error:
                plan(source, group="text-encoder", token_input="ids", primary_output="short")
            self.assertEqual(error.exception.code, "OUTPUT_RELATION")

    def test_float_token_interface_is_rejected_even_if_the_graph_casts_it(self):
        """Require integer token IDs rather than silently accepting float inputs."""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            graph = fixture(T.FLOAT)
            graph.graph.node[0].input[1] = "integer_ids"
            graph.graph.node.insert(0, h.make_node("Cast", ["ids"], ["integer_ids"], to=T.INT64))
            onnx.save(graph, source)
            with self.assertRaises(ContractViolation) as error:
                plan(source, group="text-encoder", token_input="ids")
            self.assertEqual(error.exception.code, "INTERFACE_ROLE")

    def test_modified_external_weights_stop_before_output_creation(self):
        """Apply the shared asset fingerprint checks to text backbones."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "model.onnx"
            onnx.save_model(
                fixture(),
                source,
                save_as_external_data=True,
                all_tensors_to_one_file=True,
                location="weights.bin",
                size_threshold=0,
            )
            report = plan(source, group="text-encoder", token_input="ids")
            with (root / "weights.bin").open("ab") as stream:
                stream.write(b"changed")
            with patch("subprocess.Popen", side_effect=AssertionError("No compiler")):
                with self.assertRaises(ValueError):
                    execute(report, root / "out", compile_model=False)
            self.assertFalse((root / "out.group").exists())

    def test_shell_plan_routes_text_roles_and_rejects_conflicting_options(self):
        """Expose the shared planner through the shell without selecting ATC."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "model.onnx"
            onnx.save(fixture(), source)
            command = [
                "bash",
                str(ROOT / "onnx_to_om.sh"),
                "--plan",
                str(source),
                "--group",
                "text-encoder",
                "--token-input",
                "ids",
            ]
            environment = {**os.environ, "ONNX_PYTHON": sys.executable}
            result = subprocess.run(command, env=environment, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["token_input"], "ids")
            result = subprocess.run(
                command + ["--feature-input", "ids"],
                env=environment,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertEqual(list(root.iterdir()), [source])


if __name__ == "__main__":
    unittest.main()
