"""Structural matching and read-only planning boundaries."""

import copy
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
from onnx import helper, numpy_helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_contract import ContractViolation
from model_groups import adaptive_plan, execute, graph_signature, plan


def fixture():
    """Build a synthetic graph for structure matching tests."""
    return helper.make_model(
        helper.make_graph(
            [helper.make_node("MatMul", ["input", "weight"], ["output"])],
            "fixture",
            [helper.make_tensor_value_info("input", onnx.TensorProto.FLOAT, [1, 2])],
            [helper.make_tensor_value_info("output", onnx.TensorProto.FLOAT, [1, 2])],
            [numpy_helper.from_array(np.eye(2, dtype=np.float32), "weight")],
        ),
        opset_imports=[helper.make_opsetid("", 13)],
    )


def component_fixture(tokens=False, dynamic=False):
    """Build synthetic component interfaces, without modeling speech inference."""
    if tokens:
        inputs = [helper.make_tensor_value_info("tokens", onnx.TensorProto.INT64, [1, 8])]
        nodes = [
            helper.make_node("Cast", ["tokens"], ["float_tokens"], to=onnx.TensorProto.FLOAT),
            helper.make_node("Unsqueeze", ["float_tokens"], ["result"], axes=[1]),
        ]
        dims = [1, 1, 8]
    else:
        dims = ["batch", "time", 80] if dynamic else [1, 16, 80]
        inputs = [helper.make_tensor_value_info("features", onnx.TensorProto.FLOAT, dims)]
        nodes = [helper.make_node("Identity", ["features"], ["result"])]
    return helper.make_model(
        helper.make_graph(
            nodes,
            "component fixture",
            inputs,
            [helper.make_tensor_value_info("result", onnx.TensorProto.FLOAT, dims)],
        ),
        opset_imports=[helper.make_opsetid("", 11)],
    )


class ModelGroupsTest(unittest.TestCase):
    """Check routing and graph mutation boundaries."""

    def test_adaptive_shape_retry_is_structural_and_audited(self):
        with patch("model_groups.plan", side_effect=[
            ContractViolation("INTERNAL_SHAPE_UNPROVEN", "unknown intermediate"),
            {"group": "text-encoder", "direct_atc": True},
        ]) as planner:
            report = adaptive_plan("new.onnx", group="text-encoder", shape="input_ids:1,128")
        self.assertTrue(report["direct_atc"])
        self.assertEqual(report["adaptive_shape_retry"]["code"], "INTERNAL_SHAPE_UNPROVEN")
        self.assertFalse(planner.call_args_list[0].kwargs.get("allow_unproven_shapes", False))
        self.assertTrue(planner.call_args_list[1].kwargs["allow_unproven_shapes"])

    def test_flow_direct_atc_requires_fixed_equal_state_output(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "flow.onnx"
            graph = component_fixture()
            onnx.save(graph, source)
            failure = ContractViolation("INTERNAL_SHAPE_UNPROVEN", "unknown intermediate")
            with patch("model_groups.specialize", side_effect=failure):
                report = plan(source, group="flow-estimator", profiles=[],
                              feature_input="features", primary_output="result",
                              allow_unproven_shapes=True)
            self.assertTrue(report["direct_atc"])
            graph.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 15
            onnx.save(graph, source)
            with patch("model_groups.specialize", side_effect=failure):
                with self.assertRaisesRegex(ContractViolation, "fixed output shape equal"):
                    plan(source, group="flow-estimator", profiles=[],
                         feature_input="features", primary_output="result",
                         allow_unproven_shapes=True)

    def test_adaptive_shape_retry_keeps_other_rejections_and_profiles_strict(self):
        for code, options in (
            ("QUANTIZATION", {"group": "hifigan"}),
            ("INTERNAL_SHAPE_UNPROVEN", {"group": "vocos"}),
            ("INTERNAL_SHAPE_UNPROVEN", {"group": "text-encoder", "profile_id": "fixed"}),
        ):
            with self.subTest(code=code, options=options):
                with patch("model_groups.plan", side_effect=ContractViolation(code, "rejected")) as planner:
                    with self.assertRaises(ContractViolation):
                        adaptive_plan("new.onnx", **options)
                    planner.assert_called_once()

    def test_compiler_overrides_are_planned_and_preserved_across_all_groups(self):
        """Preserve explicit precision and fusion settings for every component."""
        from group_policies import POLICIES
        from test_export_contract import build

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fusion = root / "fusion switches.json"
            fusion.write_text('{"Switch":{"GraphFusion":{"SoftplusTanhMulPass":"off"}}}')
            settings = {
                "ATC_PRECISION_MODE": "must_keep_origin_dtype",
                "ATC_INPUT_FORMAT": "ND",
                "ATC_FUSION_SWITCH_FILE": str(fusion),
            }
            for group in POLICIES:
                with self.subTest(group=group):
                    graph, _, roles = build(group, 0, 4, 8, 7, 13)
                    source, output = root / f"{group}.onnx", root / group
                    onnx.save(graph, source)
                    with patch.dict(os.environ, settings):
                        report = plan(source, group=group, profiles=[], **roles)
                    self.assertEqual(report["compile_environment"], settings)
                    self.assertEqual(report["compiler_assets"][0]["path"], str(fusion))
                    command = shlex.split(report["conversion_command"])
                    self.assertIn("ATC_PRECISION_MODE=must_keep_origin_dtype", command)
                    self.assertIn(f"ATC_FUSION_SWITCH_FILE={fusion}", command)

                    def fake_compiler(*args, output=output, **kwargs):
                        for key, value in settings.items():
                            self.assertEqual(kwargs["env"][key], value)
                        Path(str(output) + ".om").write_bytes(b"simulated artifact")
                        return 0

                    with patch.dict(os.environ, {"ATC_PRECISION_MODE": "allow_mix_precision"}):
                        with patch("subprocess.call", side_effect=fake_compiler):
                            self.assertEqual(execute(report, output), 0)

    def test_compiler_fusion_config_change_stops_before_execution(self):
        """Reject compiler configuration changed after planning without starting ATC."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output, fusion = root / "model.onnx", root / "out", root / "fusion.json"
            onnx.save(component_fixture(), source)
            fusion.write_text('{"Switch":{}}')
            with patch.dict(os.environ, {"ATC_FUSION_SWITCH_FILE": str(fusion)}):
                report = plan(source, group="ctc")
            fusion.write_text('{"Switch":{"GraphFusion":{}}}')
            with patch("subprocess.call", side_effect=AssertionError("must not compile")):
                with self.assertRaisesRegex(ValueError, "changed since planning"):
                    execute(report, output)
            self.assertFalse(Path(str(output) + ".group").exists())

    def test_compiler_missing_fusion_config_rejects_plan(self):
        """Reject a misspelled required fusion configuration before preparation."""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            onnx.save(component_fixture(), source)
            with patch.dict(os.environ, {"ATC_FUSION_SWITCH_FILE": str(source) + ".missing"}):
                with self.assertRaisesRegex(ValueError, "ATC_FUSION_SWITCH_FILE"):
                    plan(source, group="ctc")

    def test_compiler_cli_replays_mixed_precision_and_initial_fusion(self):
        """Exercise group, shell and compiler layers with a simulated ATC."""
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, output, fusion = root / "model.onnx", root / "out", root / "fusion.json"
            onnx.save(component_fixture(), source)
            fusion.write_text('{"Switch":{"GraphFusion":{"SoftplusTanhMulPass":"off"}}}')
            atc = root / "atc"
            arguments = root / "arguments.json"
            atc.write_text(
                f"#!{sys.executable}\nimport json,os,sys\nfrom pathlib import Path\n"
                "Path(os.environ['MOCK_ARGUMENTS']).write_text(json.dumps(sys.argv[1:]))\n"
                "output=next(a.split('=',1)[1] for a in sys.argv[1:] if a.startswith('--output='))\n"
                "Path(output+'.om').write_bytes(b'simulated artifact')\n"
            )
            atc.chmod(0o755)
            result = subprocess.run(
                [
                    "bash",
                    str(Path(__file__).resolve().parents[1] / "onnx_to_om.sh"),
                    "--compile",
                    str(source),
                    "--group",
                    "flow-estimator",
                    "--output",
                    str(output),
                ],
                env={
                    **os.environ,
                    "PATH": str(root) + os.pathsep + os.environ["PATH"],
                    "ONNX_PYTHON": sys.executable,
                    "MOCK_ARGUMENTS": str(arguments),
                    "ATC_PRECISION_MODE": "must_keep_origin_dtype",
                    "ATC_FUSION_SWITCH_FILE": str(fusion),
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            args = json.loads(arguments.read_text())
            self.assertIn("--precision_mode=must_keep_origin_dtype", args)
            path = next(a.split("=", 1)[1] for a in args if a.startswith("--fusion_switch_file="))
            self.assertEqual(Path(path).read_bytes(), fusion.read_bytes())

    def test_shape_whitespace_and_static_empty_shape_are_normalized(self):
        """Accept equivalent complete shapes without downstream parser errors."""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            onnx.save(component_fixture(), source)
            for shape in (" features:1,16,80 ", "", None):
                with self.subTest(shape=shape):
                    report = plan(source, group="ctc", shape=shape)
                    self.assertEqual(report["input_shape"], "features:1,16,80")

    def test_reference_profiles_also_require_batch_one(self):
        """Apply batch restrictions to automatic and explicit reference selection."""
        graph = component_fixture(dynamic=True)
        profile = {
            "group": "matcha-estimator",
            "reference": "synthetic component fixture",
            "graph_signature": graph_signature(graph),
            "input_shape": "features:1,16,80",
            "runtime_boundary": "Synthetic test only",
        }
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            onnx.save(graph, source)
            for group in ("auto", "matcha-estimator"):
                with self.subTest(group=group):
                    with self.assertRaisesRegex(ValueError, "batch 1"):
                        plan(
                            source,
                            group=group,
                            shape="features:2,16,80",
                            profiles=[profile],
                        )

    def test_weights_can_change_but_topology_cannot(self):
        """Match changed weights while rejecting changed connections."""
        model = fixture()
        changed = copy.deepcopy(model)
        changed.graph.initializer[0].CopyFrom(
            numpy_helper.from_array(np.full((2, 2), 2, dtype=np.float32), "weight")
        )
        self.assertEqual(graph_signature(model), graph_signature(changed))
        changed.graph.node[0].input.reverse()
        self.assertNotEqual(graph_signature(model), graph_signature(changed))

    def test_integer_constants_are_part_of_structure(self):
        """Reject changes to constants controlling shapes or quantization."""
        model = fixture()
        model.graph.initializer.append(numpy_helper.from_array(np.array([1]), "shape"))
        changed = copy.deepcopy(model)
        changed.graph.initializer[-1].CopyFrom(numpy_helper.from_array(np.array([2]), "shape"))
        self.assertNotEqual(graph_signature(model), graph_signature(changed))

    def test_output_connections_are_part_of_structure(self):
        """Reject graphs that expose a different intermediate as the same output."""
        model = fixture()
        model.graph.node.append(helper.make_node("Relu", ["output"], ["other"]))
        changed = copy.deepcopy(model)
        changed.graph.node[0].output[0] = "other"
        changed.graph.node[1].input[0] = "other"
        changed.graph.node[1].output[0] = "output"
        self.assertNotEqual(graph_signature(model), graph_signature(changed))

    def test_domain_cleanup_preserves_source_and_operator_graph(self):
        """Prepare a copy without running ATC or altering source operators."""
        model = component_fixture()
        model.opset_import.append(helper.make_opsetid("unused.fixture", 1))
        profiles = [
            {
                "group": "ctc",
                "reference": "synthetic test fixture",
                "graph_signature": graph_signature(model),
                "input_shape": "features:1,16,80",
                "runtime_boundary": "test fixture",
            }
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.onnx"
            output = Path(temporary) / "future"
            onnx.save(model, path)
            original = path.read_bytes()
            report = plan(path, output=output, profiles=profiles)

            def fake_compiler(*args, **kwargs):
                Path(str(output) + ".om").write_bytes(b"simulated test artifact")
                return 0

            with patch("subprocess.call", side_effect=fake_compiler) as compiler:
                self.assertEqual(execute(report, output), 0)
            prepared = onnx.load(str(output) + ".group/model.onnx")
            self.assertEqual([v.domain for v in prepared.opset_import], [""])
            self.assertEqual(
                [(node.op_type, list(node.input), list(node.output)) for node in prepared.graph.node],
                [(node.op_type, list(node.input), list(node.output)) for node in model.graph.node],
            )
            self.assertEqual(path.read_bytes(), original)
            result = json.loads(Path(str(output) + ".group/result.json").read_text())
            self.assertEqual(result["status"], "compiled")
            self.assertTrue(result["compiled"])
            self.assertFalse(result["numerical_equivalence_checked"])
            self.assertIn("sha256", result["artifact"])
            command = compiler.call_args.args[0]
            self.assertEqual(command[-1], "features:1,16,80")
            self.assertIn(".group/model.onnx", command[-3])
            with self.assertRaises(FileExistsError):
                execute(report, output)

    def test_failed_compiler_does_not_leave_partial_om(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.onnx"
            output = Path(temporary) / "failed"
            onnx.save(component_fixture(), path)
            report = plan(path, group="ctc", output=output)

            def fake_compiler(*_args, **_kwargs):
                Path(str(output) + ".om").write_bytes(b"partial")
                return 1

            with patch("subprocess.call", side_effect=fake_compiler):
                self.assertEqual(execute(report, output), 1)
            self.assertFalse(Path(str(output) + ".om").exists())
            result = json.loads(Path(str(output) + ".group/result.json").read_text())
            self.assertEqual(result["status"], "failed")
            self.assertFalse(result["compiled"])

    def test_plan_does_not_execute_or_write_and_rejects_wrong_shape(self):
        """Keep inspection read-only and reject shapes outside the interface."""
        model = component_fixture()
        profiles = [
            {
                "group": "ctc",
                "reference": "synthetic test fixture",
                "graph_signature": graph_signature(model),
                "input_shape": "features:1,16,80",
                "runtime_boundary": "test fixture",
            }
        ]
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "fixture.onnx"
            onnx.save(model, path)
            with patch("subprocess.Popen", side_effect=AssertionError("must not execute")):
                report = plan(path, output=Path(temporary) / "future", profiles=profiles)
            self.assertEqual(report["status"], "matches_reference_structure")
            self.assertFalse(report["compiled"])
            self.assertEqual(list(Path(temporary).iterdir()), [path])
            with self.assertRaisesRegex(ValueError, "expected"):
                plan(path, shape="features:1,16,81", profiles=profiles)
            self.assertEqual(
                plan(path, group="matcha-estimator", profiles=profiles)["group"], "matcha-estimator"
            )
            with self.assertRaisesRegex(ValueError, "outside"):
                plan(path, profiles=[])

    def test_declared_component_groups_share_planning_without_claiming_support(self):
        """Exercise all general interfaces independently of reference fingerprints."""
        groups = {
            "ctc": False,
            "parallel-acoustic": True,
            "flow-estimator": False,
            "matcha-estimator": False,
            "hifigan": False,
        }
        with tempfile.TemporaryDirectory() as temporary:
            for group, tokens in groups.items():
                with self.subTest(group=group):
                    path = Path(temporary) / f"{group}.onnx"
                    graph = component_fixture(tokens=tokens)
                    if group == "hifigan":
                        graph.graph.node[0].CopyFrom(
                            helper.make_node(
                                "ReduceMean", ["features"], ["result"], axes=[1], keepdims=1
                            )
                        )
                        graph.graph.output[0].type.tensor_type.shape.dim[1].dim_value = 1
                    onnx.save(graph, path)
                    with patch("subprocess.Popen", side_effect=AssertionError("must not execute")):
                        report = plan(path, group=group, profiles=[])
                    self.assertEqual(report["selection"], "declared_component")
                    self.assertEqual(report["status"], "requires_atc_validation")
                    self.assertFalse(report["performance_verified"])
                    self.assertIn("model_groups.py", report["conversion_command"])
                    with self.assertRaisesRegex(ValueError, "outside"):
                        plan(path, profiles=[])

    def test_dynamic_shapes_and_ambiguous_roles_require_explicit_choices(self):
        """Reject guessed shapes, batch sizes and primary tensor roles."""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "dynamic.onnx"
            model = component_fixture(dynamic=True)
            onnx.save(model, path)
            with self.assertRaisesRegex(ValueError, "INPUT_SHAPE"):
                plan(path, group="ctc")
            with self.assertRaisesRegex(ValueError, "batch 1"):
                plan(path, group="ctc", shape="features:2,16,80")
            report = plan(path, group="ctc", shape="features:1,32,80")
            self.assertEqual(report["input_shape"], "features:1,32,80")
            model.graph.input.append(
                helper.make_tensor_value_info("condition", onnx.TensorProto.FLOAT, [1, 32, 80])
            )
            onnx.save(model, path)
            shape = "features:1,32,80;condition:1,32,80"
            with self.assertRaisesRegex(ValueError, "feature-input"):
                plan(path, group="flow-estimator", shape=shape)
            report = plan(path, group="flow-estimator", shape=shape, feature_input="features")
            self.assertEqual(report["feature_input"], "features")

    def test_random_sampling_and_custom_operators_are_rejected(self):
        """Require deterministic prepared components with standard operators."""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "unsupported.onnx"
            model = component_fixture()
            model.graph.node[0].output[0] = "hidden"
            model.graph.node.extend(
                [
                    helper.make_node("RandomNormal", [], ["noise"], shape=[1]),
                    helper.make_node("Add", ["hidden", "noise"], ["result"]),
                ]
            )
            onnx.save(model, path)
            with self.assertRaisesRegex(ValueError, "random sampling"):
                plan(path, group="flow-estimator")
            model = component_fixture()
            model.graph.node[0].domain = "fixture.custom"
            model.opset_import.append(helper.make_opsetid("fixture.custom", 1))
            onnx.save(model, path)
            with self.assertRaisesRegex(ValueError, "custom-domain"):
                plan(path, group="ctc")

    def test_quantized_graphs_and_unsupported_casts_are_rejected(self):
        """Keep general components on the floating export path."""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "quantized.onnx"
            model = component_fixture()
            model.graph.initializer.append(
                numpy_helper.from_array(np.array(0.1, np.float32), "scale")
            )
            del model.graph.node[:]
            model.graph.node.extend(
                [
                    helper.make_node("QuantizeLinear", ["features", "scale"], ["q"]),
                    helper.make_node("DequantizeLinear", ["q", "scale"], ["result"]),
                ]
            )
            onnx.save(model, path)
            with self.assertRaisesRegex(ValueError, "Quantized operators"):
                plan(path, group="ctc")
            model = component_fixture()
            del model.graph.node[:]
            model.graph.node.extend(
                [
                    helper.make_node("Cast", ["features"], ["double"], to=onnx.TensorProto.DOUBLE),
                    helper.make_node("Cast", ["double"], ["result"], to=onnx.TensorProto.FLOAT),
                ]
            )
            onnx.save(model, path)
            with self.assertRaisesRegex(ValueError, "Cast precision"):
                plan(path, group="ctc")

    def test_internal_uint8_mask_is_allowed_without_quantized_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "mask.onnx"
            model = component_fixture()
            model.graph.initializer.append(
                numpy_helper.from_array(np.array(0, dtype=np.float32), "zero")
            )
            del model.graph.node[:]
            model.graph.node.extend(
                [
                    helper.make_node("Greater", ["features", "zero"], ["mask"]),
                    helper.make_node("Cast", ["mask"], ["byte_mask"], to=onnx.TensorProto.UINT8),
                    helper.make_node("Cast", ["byte_mask"], ["result"], to=onnx.TensorProto.FLOAT),
                ]
            )
            onnx.save(model, path)
            self.assertEqual(plan(path, group="ctc")["status"], "requires_atc_validation")

    def test_internal_uint8_constant_is_allowed_without_quantized_weights(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "constant-mask.onnx"
            model = component_fixture()
            del model.graph.node[:]
            model.graph.node.extend(
                [
                    helper.make_node("Constant", [], ["byte"],
                                     value=numpy_helper.from_array(np.array([1], dtype=np.uint8))),
                    helper.make_node("Cast", ["byte"], ["offset"], to=onnx.TensorProto.FLOAT),
                    helper.make_node("Add", ["features", "offset"], ["result"]),
                ]
            )
            onnx.save(model, path)
            self.assertEqual(plan(path, group="ctc")["status"], "requires_atc_validation")

    def test_target_configuration_is_recorded_and_replayed(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "component.onnx"
            onnx.save(component_fixture(), path)
            settings = {"SOC_VERSION": "Ascend310B1", "ATC_HOST_ENV_OS": "linux",
                        "ATC_HOST_ENV_CPU": "aarch64"}
            report = plan(path, group="ctc", compiler_settings=settings)
            self.assertEqual(report["target"]["host_cpu"], "aarch64")
            self.assertEqual(report["target"]["soc"], "Ascend310B1")
            for key, value in settings.items():
                self.assertIn(f"{key}={value}", shlex.split(report["conversion_command"]))

    def test_ctc_unproven_shapes_require_explicit_atc_validation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, output = root / "variable.onnx", root / "compiled"
            model = component_fixture()
            model.graph.input.append(
                helper.make_tensor_value_info("mask", onnx.TensorProto.BOOL, [16])
            )
            del model.graph.node[:]
            model.graph.node.append(
                helper.make_node("Compress", ["features", "mask"], ["result"], axis=1)
            )
            onnx.save(model, source)
            with self.assertRaisesRegex(ValueError, "Output shapes remain data-dependent"):
                plan(source, group="ctc")
            report = plan(source, group="ctc", allow_unproven_shapes=True)
            self.assertTrue(report["direct_atc"])
            self.assertFalse(report["output_shape_proven"])
            self.assertIn("--allow-unproven-shapes", report["conversion_command"])

            def fake_compiler(command, **kwargs):
                self.assertEqual(command[2], str(source))
                Path(str(output) + ".om").write_bytes(b"simulated artifact")
                return 0

            with patch("subprocess.call", side_effect=fake_compiler):
                self.assertEqual(execute(report, output), 0)
            result = json.loads(Path(str(output) + ".group/result.json").read_text())
            self.assertEqual(result["status"], "compiled")
            self.assertFalse(result["numerical_equivalence_checked"])

    def test_shell_plan_and_list_never_start_compiler(self):
        """Expose general group planning through the root shell entry."""
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            model = directory / "component.onnx"
            onnx.save(component_fixture(), model)
            atc = directory / "atc"
            atc.write_text('#!/bin/sh\ntouch "$COMPILER_MARKER"\nexit 99\n')
            atc.chmod(0o755)
            env = {
                **os.environ,
                "ONNX_PYTHON": sys.executable,
                "PATH": f"{directory}:{os.environ['PATH']}",
                "COMPILER_MARKER": str(directory / "compiler-started"),
            }
            result = subprocess.run(
                ["bash", str(root / "onnx_to_om.sh"), "--plan", str(model), "--group", "ctc"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout)["group"], "ctc")
            result = subprocess.run(
                ["bash", str(root / "onnx_to_om.sh"), "--list-groups"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("hifigan", json.loads(result.stdout)["groups"])
            self.assertEqual(sorted(v.name for v in directory.iterdir()), ["atc", "component.onnx"])


if __name__ == "__main__":
    unittest.main()
