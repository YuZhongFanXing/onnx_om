"""Exercise export contracts across synthetic architectures without an ATC process."""

import copy
import itertools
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
from onnx import TensorProto as T
from onnx import helper as h
from onnx import numpy_helper as nh
from onnx.reference import ReferenceEvaluator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_contract import ContractViolation
from group_policies import POLICIES, describe_contract
from model_groups import execute, graph_signature, plan

ROOT = Path(__file__).resolve().parents[1]


def tensor(name, shape, dtype=T.FLOAT):
    """Describe a synthetic component tensor."""
    return h.make_tensor_value_info(name, dtype, shape)


def build(group, variant, width, frames, seed, opset):
    """Create distinct graph structures with declared component interfaces."""
    rng = np.random.default_rng(seed)
    inputs = [tensor("features", [1, width, frames])]
    nodes, weights, functions = [], [], []
    roles = {"feature_input": "features", "primary_output": "result"}

    def weight(name, shape):
        weights.append(nh.from_array(rng.normal(0, 0.05, shape).astype(np.float32), name))
        return name

    if group == "ctc":
        if variant == 0:
            nodes = [
                h.make_node("Conv", ["features", weight("kernel", (7, width, 3))], ["logits"]),
                h.make_node("Transpose", ["logits"], ["result"], perm=[0, 2, 1]),
            ]
        else:
            inputs = [tensor("features", [1, frames, width])]
            nodes = [
                h.make_node("MatMul", ["features", weight("projection", (width, width))], ["q"]),
                h.make_node("Transpose", ["q"], ["k"], perm=[0, 2, 1]),
                h.make_node("MatMul", ["q", "k"], ["scores"]),
                h.make_node("Softmax", ["scores"], ["attention"], axis=-1),
                h.make_node("MatMul", ["attention", "features"], ["context"]),
                h.make_node("MatMul", ["context", weight("head", (width, 7))], ["result"]),
            ]
        outputs = [tensor("result", [1, "time", 7])]
    elif group == "ctc-waveform":
        inputs = [tensor("features", [1, frames])]
        weights.append(nh.from_array(np.array([1, frames, 1], np.int64), "wave_shape"))
        nodes = [
            h.make_node("Reshape", ["features", "wave_shape"], ["frames"]),
            h.make_node("MatMul", ["frames", weight("head", (1, 7))], ["logits"]),
        ]
        nodes += [h.make_node("Identity" if variant == 0 else "Relu",
                              ["logits"], ["result"])]
        outputs = [tensor("result", [1, frames, 7])]
    elif group == "parallel-acoustic":
        if variant == 0:
            inputs = [tensor("features", [1, frames], T.INT64)]
            nodes = [
                h.make_node(
                    "Gather", [weight("embedding", (16, width)), "features"], ["hidden"], axis=0
                ),
                h.make_node("MatMul", ["hidden", weight("decoder", (width, 5))], ["result"]),
            ]
            outputs = [tensor("result", [1, frames, 5])]
        else:
            nodes = [
                h.make_node("Conv", ["features", weight("mel_kernel", (5, width, 1))], ["mel"]),
                h.make_node("Tanh", ["mel"], ["result"]),
            ]
            outputs = [tensor("result", [1, 5, frames])]
    elif group == "text-encoder":
        inputs = [tensor("tokens", [1, frames], T.INT64)]
        roles = {"token_input": "tokens", "primary_output": "result"}
        nodes = [h.make_node("Gather", [weight("embedding", (16, width)), "tokens"], ["hidden"])]
        if variant == 0:
            nodes += [h.make_node("Identity", ["hidden"], ["result"])]
        else:
            inputs += [tensor("mask", [1, frames], T.INT64)]
            weights.append(nh.from_array(np.array([2], np.int64), "axes"))
            nodes += [
                h.make_node(
                    "MatMul", ["hidden", weight("projection", (width, width))], ["encoded"]
                ),
                h.make_node("Cast", ["mask"], ["mask_float"], to=T.FLOAT),
                h.make_node("Unsqueeze", ["mask_float", "axes"], ["mask_3d"]),
                h.make_node("Mul", ["encoded", "mask_3d"], ["result"]),
            ]
        outputs = [tensor("result", [1, frames, width])]
    elif group in ("flow-estimator", "matcha-estimator"):
        inputs += [tensor("condition", [1, width, frames]), tensor("time", [])]
        nodes = [
            h.make_node("Add", ["features", "condition"], ["conditioned"]),
            h.make_node("Mul", ["conditioned", "time"], ["scaled"]),
        ]
        if variant == 0:
            nodes += [
                h.make_node("Conv", ["scaled", weight("velocity", (width, width, 1))], ["result"])
            ]
        else:
            functions = [
                h.make_function(
                    "synthetic",
                    "Swish",
                    ["x"],
                    ["y"],
                    [h.make_node("Sigmoid", ["x"], ["s"]), h.make_node("Mul", ["x", "s"], ["y"])],
                    [h.make_opsetid("", opset)],
                )
            ]
            nodes += [h.make_node("Swish", ["scaled"], ["result"], domain="synthetic")]
        outputs = [tensor("result", [1, width, frames])]
    elif group == "hifigan":
        nodes = [
            h.make_node(
                "ConvTranspose",
                ["features", weight("upsample", (width, 1, 4))],
                ["wave"],
                strides=[2],
            ),
            h.make_node("Tanh", ["wave"], ["bounded"]),
        ]
        if variant == 0:
            nodes += [h.make_node("Identity", ["bounded"], ["result"])]
            outputs = [tensor("result", [1, 1, "samples"])]
        else:
            nodes += [h.make_node("Flatten", ["bounded"], ["result"], axis=1)]
            outputs = [tensor("result", [1, "samples"])]
    else:
        if variant == 0:
            nodes = [
                h.make_node("Conv", ["features", weight("spectrum", (5, width, 1))], ["phase"])
            ]
        else:
            nodes = [
                h.make_node("Transpose", ["features"], ["hidden"], perm=[0, 2, 1]),
                h.make_node("MatMul", ["hidden", weight("spectrum", (width, 5))], ["projected"]),
                h.make_node("Transpose", ["projected"], ["phase"], perm=[0, 2, 1]),
            ]
        nodes += [
            h.make_node("Exp", ["phase"], ["result"]),
            h.make_node("Cos", ["phase"], ["real"]),
            h.make_node("Sin", ["phase"], ["imag"]),
        ]
        outputs = [tensor(name, [1, 5, frames]) for name in ("result", "real", "imag")]
    graph = h.make_model(
        h.make_graph(nodes, "synthetic export contract fixture", inputs, outputs, weights),
        functions=functions,
        opset_imports=[h.make_opsetid("", opset)],
        ir_version=8,
    )
    if functions:
        graph.opset_import.append(h.make_opsetid("synthetic", 1))
    feeds = {}
    for value in inputs:
        shape = tuple(d.dim_value for d in value.type.tensor_type.shape.dim)
        feeds[value.name] = (
            rng.integers(0, 16, shape, dtype=np.int64)
            if value.type.tensor_type.elem_type == T.INT64
            else rng.normal(0, 0.1, shape).astype(np.float32)
        )
    return graph, feeds, roles


class ExportContractTest(unittest.TestCase):
    """Check reuse across topology, width, length, weights, opset and storage."""

    def test_unregistered_architecture_matrix(self):
        """Prepare 256 synthetic exports using the same model-independent rules."""
        count = 0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for group, variant, width, frames, seed, opset in itertools.product(
                POLICIES, (0, 1), (4, 8), (8, 12), (3, 17), (13, 17)
            ):
                with self.subTest(
                    group=group, variant=variant, width=width, frames=frames, seed=seed, opset=opset
                ):
                    graph, feeds, roles = build(group, variant, width, frames, seed, opset)
                    if seed == 17:
                        names = {
                            value.name: f"argument_{index}"
                            for index, value in enumerate(graph.graph.input)
                        }
                        names.update(
                            {
                                value.name: f"prediction_{index}"
                                for index, value in enumerate(graph.graph.output)
                            }
                        )
                        for value in [*graph.graph.input, *graph.graph.output]:
                            value.name = names[value.name]
                        for node in graph.graph.node:
                            for values in (node.input, node.output):
                                for index, name in enumerate(values):
                                    values[index] = names.get(name, name)
                        feeds = {names[name]: value for name, value in feeds.items()}
                        roles = {role: names[name] for role, name in roles.items()}
                        temporal_axis = (
                            1
                            if (group == "ctc" and variant == 1)
                            or group == "ctc-waveform"
                            or (group == "parallel-acoustic" and variant == 0)
                            or group == "text-encoder"
                            else 2
                        )
                        for value in graph.graph.input:
                            if len(value.type.tensor_type.shape.dim) >= 2:
                                value.type.tensor_type.shape.dim[0].dim_param = "batch"
                                value.type.tensor_type.shape.dim[temporal_axis].dim_param = "frames"
                    shape = ";".join(
                        name + ":" + ",".join(map(str, value.shape))
                        for name, value in feeds.items()
                        if value.ndim
                    )
                    case = root / f"{group}-{variant}-{width}-{frames}-{seed}-{opset}"
                    case.mkdir()
                    source = case / "unregistered.onnx"
                    if seed == 17:
                        onnx.save_model(
                            graph,
                            source,
                            save_as_external_data=True,
                            all_tensors_to_one_file=True,
                            location="source.bin",
                            size_threshold=0,
                        )
                    else:
                        onnx.save(graph, source)
                    original = onnx.load(source)
                    before = source.read_bytes()
                    with patch(
                        "subprocess.Popen", side_effect=AssertionError("No compiler or subprocess")
                    ):
                        report = plan(source, group=group, shape=shape, profiles=[], **roles)
                        self.assertEqual(execute(report, case / "prepared", compile_model=False), 0)
                    prepared = onnx.load(case / "prepared.group/model.onnx")
                    left = ReferenceEvaluator(original).run(None, feeds)
                    right = ReferenceEvaluator(prepared).run(None, feeds)
                    for expected, actual in zip(left, right):
                        np.testing.assert_array_equal(expected, actual)
                        self.assertTrue(np.isfinite(actual).all())
                    self.assertEqual(source.read_bytes(), before)
                    self.assertEqual(report["selection"], "declared_component")
                    self.assertEqual(report["contract"], describe_contract(group))
                    result = json.loads((case / "prepared.group/result.json").read_text())
                    self.assertEqual(result["status"], "prepared")
                    self.assertEqual(
                        result["contract"]["definition_sha256"],
                        report["contract"]["definition_sha256"],
                    )
                    self.assertFalse(list(case.rglob("*.om")))
                    count += 1
        self.assertEqual(count, 256)

    def test_reference_registration_never_bypasses_contract(self):
        """Reject incompatible reference interfaces just like explicit components."""
        graph, _, _ = build("ctc", 0, 4, 8, 3, 13)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            onnx.save(graph, source)
            profile = dict(
                group="vocos",
                reference="synthetic incompatible fixture",
                graph_signature=graph_signature(graph),
                input_shape="features:1,4,8",
                feature_input="features",
                primary_output="result",
            )
            for group in ("auto", "vocos"):
                with self.subTest(group=group), self.assertRaises(ContractViolation) as rejected:
                    plan(source, group=group, profiles=[profile])
                self.assertEqual(rejected.exception.code, "INTERFACE_OUTPUTS")

    def test_half_precision_export_preserves_dtype_and_values(self):
        """Keep FP16 graph computation and weights in the common preparation path."""
        graph, feeds, roles = build("ctc", 1, 4, 8, 3, 13)
        for value in [*graph.graph.input, *graph.graph.output]:
            value.type.tensor_type.elem_type = T.FLOAT16
        for value in graph.graph.initializer:
            value.CopyFrom(nh.from_array(nh.to_array(value).astype(np.float16), value.name))
        feeds = {name: value.astype(np.float16) for name, value in feeds.items()}
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            onnx.save(graph, source)
            report = plan(source, group="ctc", profiles=[], **roles)
            execute(report, Path(directory) / "result", compile_model=False)
            prepared = onnx.load(Path(directory) / "result.group/model.onnx")
            self.assertEqual(prepared.graph.output[0].type.tensor_type.elem_type, T.FLOAT16)
            np.testing.assert_array_equal(
                ReferenceEvaluator(graph).run(None, feeds)[0],
                ReferenceEvaluator(prepared).run(None, feeds)[0],
            )

    def test_shape_relationships_are_enforced(self):
        """Reject graph components whose inferred outputs violate their roles."""
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            for group in ("flow-estimator", "hifigan", "vocos", "ctc"):
                graph, _, roles = build(group, 0, 4, 8, 3, 13)
                if group == "flow-estimator":
                    graph.graph.initializer[-1].CopyFrom(
                        nh.from_array(np.ones((5, 4, 1), np.float32), "velocity")
                    )
                elif group == "hifigan":
                    graph.graph.initializer[-1].CopyFrom(
                        nh.from_array(np.ones((4, 2, 4), np.float32), "upsample")
                    )
                elif group == "vocos":
                    graph.graph.node[-1].CopyFrom(
                        h.make_node("ReduceMean", ["phase"], ["imag"], axes=[1], keepdims=1)
                    )
                else:
                    graph.graph.node.append(
                        h.make_node("Transpose", ["result"], ["wrong_batch"], perm=[1, 0, 2])
                    )
                    graph.graph.output[0].name = "wrong_batch"
                    roles["primary_output"] = "wrong_batch"
                onnx.save(graph, source)
                with self.subTest(group=group), self.assertRaises(ContractViolation) as rejected:
                    plan(source, group=group, profiles=[], **roles)
                self.assertIn(rejected.exception.code, ("OUTPUT_RELATION", "BATCH_SIZE"))

    def test_unknown_live_intermediate_cannot_hide_behind_a_static_output(self):
        """Reject a dynamic intermediate even when reductions yield a static output."""
        graph = h.make_model(
            h.make_graph(
                [
                    h.make_node("NonZero", ["features"], ["positions"]),
                    h.make_node("Cast", ["positions"], ["floats"], to=T.FLOAT),
                    h.make_node("ReduceSum", ["floats"], ["sum"], keepdims=0),
                    h.make_node("Add", ["features", "sum"], ["result"]),
                ],
                "synthetic dynamic intermediate fixture",
                [tensor("features", [1, 4, 8])],
                [tensor("result", [1, 4, 8])],
            ),
            opset_imports=[h.make_opsetid("", 11)],
            ir_version=8,
        )
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            onnx.save(graph, source)
            with self.assertRaises(ContractViolation) as rejected:
                plan(source, group="ctc")
            self.assertEqual(rejected.exception.code, "INTERNAL_SHAPE_UNPROVEN")

    def test_dead_computations_are_removed_without_rewriting_live_semantics(self):
        """Exclude unused random/custom nodes and retain initializer-backed inputs."""
        graph, feeds, roles = build("ctc", 1, 4, 8, 3, 13)
        original = copy.deepcopy(graph)
        graph.graph.node.extend(
            [
                h.make_node("RandomNormal", [], ["unused_noise"], shape=[1]),
                h.make_node("Unused", [], ["unused_custom"], domain="synthetic.dead"),
            ]
        )
        graph.opset_import.append(h.make_opsetid("synthetic.dead", 1))
        graph.graph.initializer.append(nh.from_array(np.array([1], np.float32), "default_argument"))
        graph.graph.input.append(tensor("default_argument", [1]))
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "model.onnx"
            onnx.save(graph, source)
            report = plan(source, group="ctc", profiles=[], **roles)
            execute(report, Path(directory) / "result", compile_model=False)
            prepared = onnx.load(Path(directory) / "result.group/model.onnx")
            self.assertIn("default_argument", {v.name for v in prepared.graph.initializer})
            self.assertIn("default_argument", {v.name for v in prepared.graph.input})
            np.testing.assert_array_equal(
                ReferenceEvaluator(original).run(None, feeds)[0],
                ReferenceEvaluator(prepared).run(None, feeds)[0],
            )
            self.assertEqual(
                report["preparation"]["remove_unreachable_operators"],
                {"RandomNormal": 1, "Unused": 1},
            )

    def test_contract_description_and_generated_snapshot_match(self):
        """Keep CLI rules and the generated reference derived from one definition."""
        snapshot = json.loads((ROOT / "docs/export-contracts.json").read_text())["contracts"]
        for group in POLICIES:
            result = subprocess.run(
                ["bash", str(ROOT / "onnx_to_om.sh"), "--describe-contract", group],
                env={**os.environ, "ONNX_PYTHON": sys.executable},
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads(result.stdout), snapshot[group])
        from dataclasses import replace

        before = describe_contract("ctc")["definition_sha256"]
        with patch.dict(POLICIES, {"ctc": replace(POLICIES["ctc"], output_ranks=(2,))}):
            self.assertNotEqual(describe_contract("ctc")["definition_sha256"], before)


if __name__ == "__main__":
    unittest.main()
