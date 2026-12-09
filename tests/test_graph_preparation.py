"""Exercise graph normalization and publication without a hardware compiler."""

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
from onnx import numpy_helper
from onnx.reference import ReferenceEvaluator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_contract import MAX_SHAPE_ELEMENTS
from graph_preparation import fold_shape_constants
from model_groups import execute, plan


def tensor(name, dims, dtype=T.FLOAT):
    """Describe one synthetic tensor interface."""
    return h.make_tensor_value_info(name, dtype, dims)


def model(nodes, inputs, outputs, weights=(), functions=(), domain="", opset=13):
    """Build a synthetic standard-operator model."""
    return h.make_model(
        h.make_graph(nodes, "synthetic normalization fixture", inputs, outputs, list(weights)),
        functions=list(functions),
        opset_imports=[h.make_opsetid(domain, opset)],
        ir_version=8,
    )


class PreparationTest(unittest.TestCase):
    """Check semantic preservation, source integrity and truthful result states."""

    def setUp(self):
        """Allocate an isolated model and output directory."""
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "model.onnx"
        self.output = self.root / "candidate"

    def prepare(self, graph, group, shape=None):
        """Materialize a candidate while forbidding subprocess execution."""
        onnx.save(graph, self.source)
        report = plan(self.source, group=group, shape=shape, profiles=[])
        with patch("subprocess.call", side_effect=AssertionError("ATC must not start")):
            self.assertEqual(execute(report, self.output, compile_model=False), 0)
        prepared = onnx.load(str(self.output) + ".group/model.onnx")
        return report, prepared

    def assert_equivalent(self, original, prepared, inputs):
        """Compare original and prepared graphs with the ONNX reference engine."""
        expected = ReferenceEvaluator(original).run(None, inputs)
        actual = ReferenceEvaluator(prepared).run(None, inputs)
        self.assertEqual(len(expected), len(actual))
        for left, right in zip(expected, actual):
            np.testing.assert_array_equal(left, right)

    def test_duplicate_node_labels_are_renamed_without_changing_values(self):
        graph = model(
            [h.make_node("Identity", ["features"], ["hidden"], name="Constant_10"),
             h.make_node("Identity", ["hidden"], ["result"], name="Constant_10")],
            [tensor("features", [1, 4, 8])], [tensor("result", [1, 4, 8])],
        )
        report, prepared = self.prepare(graph, "ctc")
        self.assertEqual(report["preparation"]["renamed_duplicate_nodes"], 1)
        self.assertEqual(len({node.name for node in prepared.graph.node}), 2)
        self.assert_equivalent(graph, prepared,
                               {"features": np.ones((1, 4, 8), dtype=np.float32)})

    def test_unnamed_nodes_receive_nonconflicting_labels(self):
        graph = model(
            [h.make_node("Identity", ["features"], ["hidden"], name="Constant_10"),
             h.make_node("Identity", ["hidden"], ["result"])],
            [tensor("features", [1, 4, 8])], [tensor("result", [1, 4, 8])],
        )
        report, prepared = self.prepare(graph, "ctc")
        self.assertEqual(report["preparation"]["assigned_unnamed_nodes"], 1)
        self.assertTrue(all(node.name for node in prepared.graph.node))
        self.assertEqual(len({node.name for node in prepared.graph.node}), 2)
        self.assert_equivalent(graph, prepared,
                               {"features": np.ones((1, 4, 8), dtype=np.float32)})

    def test_function_bodies_are_checked_and_standard_body_is_inlined(self):
        """Preserve activation values when expanding a standard function body."""
        function = h.make_function(
            "fixture",
            "Activation",
            ["x"],
            ["y"],
            [h.make_node("Relu", ["x"], ["y"])],
            [h.make_opsetid("", 13)],
        )
        graph = model(
            [h.make_node("Activation", ["features"], ["result"], domain="fixture")],
            [tensor("features", [1, 4, 8])],
            [tensor("result", [1, 4, 8])],
            functions=[function],
        )
        graph.opset_import.append(h.make_opsetid("fixture", 1))
        report, prepared = self.prepare(graph, "ctc")
        self.assertEqual(report["preparation"]["inline_local_functions"], ["fixture::Activation"])
        self.assertFalse(prepared.functions)
        self.assertEqual([entry.domain for entry in prepared.opset_import], [""])
        values = np.arange(-16, 16, dtype=np.float32).reshape(1, 4, 8)
        self.assert_equivalent(graph, prepared, {"features": values})

    def test_unsupported_function_body_is_rejected_after_inlining(self):
        """Reject custom operators hidden inside model-local functions."""
        function = h.make_function(
            "fixture",
            "Activation",
            ["x"],
            ["y"],
            [h.make_node("Unknown", ["x"], ["y"], domain="unsupported")],
            [h.make_opsetid("unsupported", 1)],
        )
        graph = model(
            [h.make_node("Activation", ["x"], ["y"], domain="fixture")],
            [tensor("x", [1, 4, 8])],
            [tensor("y", [1, 4, 8])],
            functions=[function],
        )
        graph.opset_import.append(h.make_opsetid("fixture", 1))
        onnx.save(graph, self.source)
        with self.assertRaisesRegex(ValueError, "custom-domain"):
            plan(self.source, group="ctc")

    def test_shape_arithmetic_is_folded_without_running_the_network(self):
        """Resolve Slice bounds from static metadata without using input values."""
        weights = [
            numpy_helper.from_array(np.array([2], np.int64), "axis"),
            numpy_helper.from_array(np.array([2], np.int64), "two"),
            numpy_helper.from_array(np.array([0], np.int64), "start"),
        ]
        graph = model(
            [
                h.make_node("Shape", ["features"], ["shape"]),
                h.make_node("Gather", ["shape", "axis"], ["channels"]),
                h.make_node("Div", ["channels", "two"], ["end"]),
                h.make_node("Slice", ["features", "start", "end", "axis"], ["result"]),
            ],
            [tensor("features", ["batch", "time", 6])],
            [tensor("result", ["batch", "time", "channels"])],
            weights,
        )
        report, prepared = self.prepare(graph, "ctc", "features:1,4,6")
        self.assertEqual(report["preparation"]["output_shapes"], {"result": [1, 4, 3]})
        self.assertEqual(
            report["preparation"]["folded_shape_operators"], {"Div": 1, "Gather": 1, "Shape": 1}
        )
        data = np.arange(24, dtype=np.float32).reshape(1, 4, 6)
        self.assert_equivalent(graph, prepared, {"features": data})

    def test_static_range_indices_are_folded(self):
        """Resolve exporter-generated positional indices from fixed dimensions."""
        weights = [
            numpy_helper.from_array(np.array(value, np.int64), name)
            for name, value in (("zero", 0), ("one", 1), ("axis", 2))
        ]
        graph = model(
            [
                h.make_node("Shape", ["features"], ["shape"]),
                h.make_node("Gather", ["shape", "axis"], ["width"]),
                h.make_node("Range", ["zero", "width", "one"], ["positions"]),
                h.make_node("Gather", ["features", "positions"], ["result"], axis=2),
            ],
            [tensor("features", [1, 4, "channels"])],
            [tensor("result", [1, 4, "channels"])],
            weights,
        )
        report, prepared = self.prepare(graph, "ctc", "features:1,4,6")
        self.assertEqual(report["preparation"]["folded_shape_operators"]["Range"], 1)
        self.assert_equivalent(
            graph, prepared, {"features": np.arange(24, dtype=np.float32).reshape(1, 4, 6)}
        )

    def test_size_expression_proves_reshape(self):
        """Resolve reshape dimensions obtained from tensor element counts."""
        weights = [
            numpy_helper.from_array(np.array(value, np.int64), name)
            for name, value in (("batch_time", [1, 4]), ("divisor", 4), ("axis", [0]))
        ]
        graph = model(
            [
                h.make_node("Size", ["features"], ["count"]),
                h.make_node("Div", ["count", "divisor"], ["width"]),
                h.make_node("Unsqueeze", ["width", "axis"], ["width_vector"]),
                h.make_node("Concat", ["batch_time", "width_vector"], ["target"], axis=0),
                h.make_node("Reshape", ["features", "target"], ["result"]),
            ],
            [tensor("features", [1, 4, "channels"])],
            [tensor("result", [1, 4, "channels"])],
            weights,
        )
        report, prepared = self.prepare(graph, "ctc", "features:1,4,6")
        self.assertEqual(report["preparation"]["folded_shape_operators"]["Size"], 1)
        self.assert_equivalent(
            graph, prepared, {"features": np.arange(24, dtype=np.float32).reshape(1, 4, 6)}
        )

    def test_external_constant_attribute_is_folded(self):
        """Load external tensor attributes relative to their source ONNX."""
        graph = model(
            [
                h.make_node(
                    "Constant",
                    [],
                    ["target"],
                    value=numpy_helper.from_array(np.array([1, 4, 6], np.int64)),
                ),
                h.make_node("Reshape", ["features", "target"], ["result"]),
            ],
            [tensor("features", [1, 4, 6])],
            [tensor("result", [1, 4, 6])],
        )
        onnx.save_model(
            graph,
            self.source,
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="constants.bin",
            size_threshold=0,
            convert_attribute=True,
        )
        report = plan(self.source, group="ctc", profiles=[])
        with patch("subprocess.Popen", side_effect=AssertionError("ATC must not start")):
            self.assertEqual(execute(report, self.output, compile_model=False), 0)
        self.assert_equivalent(
            onnx.load(self.source),
            onnx.load(str(self.output) + ".group/model.onnx"),
            {"features": np.arange(24, dtype=np.float32).reshape(1, 4, 6)},
        )

    def test_range_folding_handles_directions_and_empty_sequences(self):
        """Match ONNX semantics for increasing, decreasing and empty ranges."""
        for start, stop, step in ((0, 7, 2), (7, 0, -2), (0, 7, -1), (7, 0, 1)):
            with self.subTest(start=start, stop=stop, step=step):
                weights = [
                    numpy_helper.from_array(np.array(value, np.int64), name)
                    for name, value in (("start", start), ("stop", stop), ("step", step))
                ]
                graph = model(
                    [h.make_node("Range", ["start", "stop", "step"], ["indices"])],
                    [],
                    [tensor("indices", [None], T.INT64)],
                    weights,
                )
                original = onnx.ModelProto()
                original.CopyFrom(graph)
                self.assertEqual(fold_shape_constants(graph, self.root), {"Range": 1})
                self.assert_equivalent(original, graph, {})

    def test_shape_expansion_budget_is_checked_before_evaluation(self):
        """Leave oversized expressions untouched without allocating their results."""
        for operation in ("Range", "Concat"):
            with self.subTest(operation=operation):
                if operation == "Range":
                    values = (("a", 0), ("b", 10**12), ("c", 1))
                    inputs, attributes = ["a", "b", "c"], {}
                else:
                    values = (
                        ("a", np.ones(MAX_SHAPE_ELEMENTS, np.int64)),
                        ("b", np.ones(MAX_SHAPE_ELEMENTS, np.int64)),
                    )
                    inputs, attributes = ["a", "b"], {"axis": 0}
                graph = model(
                    [h.make_node(operation, inputs, ["indices"], **attributes)],
                    [],
                    [tensor("indices", [None], T.INT64)],
                    [
                        numpy_helper.from_array(np.array(value, np.int64), name)
                        for name, value in values
                    ],
                )
                with patch(
                    "onnx.reference.ReferenceEvaluator",
                    side_effect=AssertionError("oversized evaluation"),
                ):
                    self.assertEqual(fold_shape_constants(graph, self.root), {})
                self.assertEqual(graph.graph.node[0].op_type, operation)

    def test_large_integer_constant_is_not_loaded_by_the_evaluator(self):
        """Apply the element budget to typed Constant attributes as well."""
        graph = model(
            [h.make_node("Constant", [], ["values"], value_ints=[1] * (MAX_SHAPE_ELEMENTS + 1))],
            [],
            [tensor("values", [MAX_SHAPE_ELEMENTS + 1], T.INT64)],
        )
        with patch(
            "onnx.reference.ReferenceEvaluator", side_effect=AssertionError("large constant")
        ):
            self.assertEqual(fold_shape_constants(graph, self.root), {})

    def test_opset12_unsqueeze_shape_constant_avoids_reference_evaluator_bug(self):
        graph = model(
            [h.make_node("Unsqueeze", ["scalar"], ["dimension"], axes=[0])],
            [], [tensor("dimension", [1], T.INT64)],
            [numpy_helper.from_array(np.array(3, dtype=np.int64), "scalar")],
            opset=12,
        )
        onnx.checker.check_model(graph)
        self.assertEqual(fold_shape_constants(graph, self.root), {"Unsqueeze": 1})
        value = next(a.t for a in graph.graph.node[0].attribute if a.name == "value")
        np.testing.assert_array_equal(numpy_helper.to_array(value), np.array([3], dtype=np.int64))

    def test_parallel_acoustic_unproven_shapes_need_explicit_atc_mode(self):
        graph = model(
            [h.make_node("Compress", ["features", "mask"], ["mel"], axis=1)],
            [tensor("features", [1, 4, 8]), tensor("mask", [4], T.BOOL)],
            [tensor("mel", [1, None, 8])],
        )
        onnx.save(graph, self.source)
        with self.assertRaisesRegex(ValueError, "Output shapes remain data-dependent"):
            plan(self.source, group="parallel-acoustic", feature_input="features",
                 primary_output="mel")
        report = plan(self.source, group="parallel-acoustic", feature_input="features",
                      primary_output="mel", allow_unproven_shapes=True)
        self.assertTrue(report["direct_atc"])
        self.assertFalse(report["output_shape_proven"])

        graph.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 2
        onnx.save(graph, self.source)
        with self.assertRaisesRegex(ValueError, "Output batch differs"):
            plan(self.source, group="parallel-acoustic", feature_input="features",
                 primary_output="mel", allow_unproven_shapes=True)

    def test_static_conditional_shape_uses_both_branches(self):
        """Fold conditional Slice limits without sampling runtime feature values."""
        for width in (4, 8):
            with self.subTest(width=width):
                self.output = self.root / f"candidate-{width}"
                graph = model(
                    [
                        h.make_node("Shape", ["features"], ["shape"]),
                        h.make_node("Gather", ["shape", "axis"], ["width"]),
                        h.make_node("Greater", ["width", "limit"], ["exceeds_limit"]),
                        h.make_node("Where", ["exceeds_limit", "limit", "width"], ["end"]),
                        h.make_node("Slice", ["features", "start", "end", "axis"], ["result"]),
                    ],
                    [tensor("features", [1, 4, "channels"])],
                    [tensor("result", [1, 4, None])],
                    [
                        numpy_helper.from_array(np.array(value, np.int64), name)
                        for name, value in (("axis", [2]), ("limit", [6]), ("start", [0]))
                    ],
                )
                report, prepared = self.prepare(graph, "ctc", f"features:1,4,{width}")
                self.assertEqual(
                    report["preparation"]["output_shapes"], {"result": [1, 4, min(width, 6)]}
                )
                self.assert_equivalent(
                    graph,
                    prepared,
                    {"features": np.arange(4 * width, dtype=np.float32).reshape(1, 4, width)},
                )

    def test_runtime_indices_are_never_folded_from_annotations(self):
        """Keep value-dependent Range expressions outside static shape evaluation."""
        graph = model(
            [h.make_node("Range", ["start", "stop", "step"], ["indices"])],
            [tensor("stop", [], T.INT64)],
            [tensor("indices", [6], T.INT64)],
            [
                numpy_helper.from_array(np.array(value, np.int64), name)
                for name, value in (("start", 0), ("step", 1))
            ],
        )
        with patch(
            "onnx.reference.ReferenceEvaluator", side_effect=AssertionError("runtime evaluation")
        ):
            self.assertEqual(fold_shape_constants(graph, self.root), {})

    def test_shape_folding_propagates_through_dependent_slices(self):
        """Resolve shape algebra revealed by an earlier normalization pass."""
        weights = [
            numpy_helper.from_array(np.array([2], np.int64), "axis"),
            numpy_helper.from_array(np.array([2], np.int64), "two"),
            numpy_helper.from_array(np.array([0], np.int64), "start"),
        ]
        nodes = []
        source = "features"
        for index in range(2):
            shape, channels, end, result = [
                f"{name}_{index}" for name in ("shape", "channels", "end", "result")
            ]
            nodes.extend(
                [
                    h.make_node("Shape", [source], [shape]),
                    h.make_node("Gather", [shape, "axis"], [channels]),
                    h.make_node("Div", [channels, "two"], [end]),
                    h.make_node("Slice", [source, "start", end, "axis"], [result]),
                ]
            )
            source = result
        graph = model(
            nodes,
            [tensor("features", ["batch", "time", 8])],
            [tensor(source, ["batch", "time", None])],
            weights,
        )
        report, prepared = self.prepare(graph, "ctc", "features:1,4,8")
        self.assertEqual(report["preparation"]["output_shapes"], {source: [1, 4, 2]})
        self.assertEqual(report["preparation"]["folded_shape_operators"]["Div"], 2)
        values = np.arange(32, dtype=np.float32).reshape(1, 4, 8)
        self.assert_equivalent(graph, prepared, {"features": values})

    def test_hifigan_four_dimensional_convolution_export(self):
        """Accept a four-dimensional generator export without changing its layout."""
        weights = [numpy_helper.from_array(np.ones((2, 1, 1, 3), np.float32), "weight")]
        graph = model(
            [h.make_node("ConvTranspose", ["mel", "weight"], ["wave"])],
            [tensor("mel", [1, 2, 1, 4])],
            [tensor("wave", [1, 1, 1, 6])],
            weights,
        )
        # A prepared export exposes a rank-3 waveform after removing the dummy spatial axis.
        graph.graph.node.append(h.make_node("Squeeze", ["wave", "axis"], ["result"]))
        graph.graph.initializer.append(numpy_helper.from_array(np.array([2], np.int64), "axis"))
        del graph.graph.output[:]
        graph.graph.output.append(tensor("result", [1, 1, 6]))
        report, prepared = self.prepare(graph, "hifigan")
        self.assertEqual(report["feature_input"], "mel")
        values = np.arange(8, dtype=np.float32).reshape(1, 2, 1, 4)
        self.assert_equivalent(graph, prepared, {"mel": values})

    def test_parallel_acoustic_decoder_accepts_features(self):
        """Prepare a feature-input acoustic decoder without claiming compilation."""
        graph = model(
            [h.make_node("Relu", ["hidden"], ["mel"])],
            [tensor("hidden", [1, 4, 80])],
            [tensor("mel", [1, 4, 80])],
        )
        report, _ = self.prepare(graph, "parallel-acoustic")
        self.assertEqual(report["feature_input"], "hidden")
        result = json.loads(Path(str(self.output) + ".group/result.json").read_text())
        self.assertEqual(result["status"], "prepared")
        self.assertFalse(result["compiled"])
        self.assertFalse(result["numerical_equivalence_checked"])
        self.assertFalse(Path(str(self.output) + ".om").exists())

    def test_data_dependent_output_lengths_are_outside_static_contract(self):
        """Reject output cardinality determined by runtime feature values."""
        graph = model(
            [
                h.make_node("NonZero", ["features"], ["positions"]),
                h.make_node("Cast", ["positions"], ["floats"], to=T.FLOAT),
                h.make_node("Unsqueeze", ["floats"], ["result"], axes=[0]),
            ],
            [tensor("features", [1, 4, 8])],
            [tensor("result", [1, 3, None])],
            opset=11,
        )
        onnx.save(graph, self.source)
        with self.assertRaisesRegex(ValueError, "data-dependent or unresolved"):
            plan(self.source, group="ctc")
        self.assertEqual(list(self.root.iterdir()), [self.source])

    def test_output_annotations_do_not_freeze_data_dependent_cardinality(self):
        """Reject runtime cardinality even when exporter annotations look static."""
        for dimensions in ([1, 3, "time"], [1, 3, 4]):
            with self.subTest(dimensions=dimensions):
                graph = model(
                    [
                        h.make_node("NonZero", ["features"], ["positions"]),
                        h.make_node("Cast", ["positions"], ["floats"], to=T.FLOAT),
                        h.make_node("Unsqueeze", ["floats"], ["result"], axes=[0]),
                    ],
                    [tensor("features", [1, "time", 8])],
                    [tensor("result", dimensions)],
                    opset=11,
                )
                graph.graph.value_info.append(tensor("positions", [3, "time"], T.INT64))
                onnx.save(graph, self.source)
                with self.assertRaisesRegex(ValueError, "data-dependent or unresolved"):
                    plan(self.source, group="ctc", shape="features:1,4,8")

    def test_inferred_output_rank_must_match_component_contract(self):
        """Reject a rank-changing graph hidden behind a declared output shape."""
        graph = model(
            [h.make_node("Flatten", ["features"], ["result"], axis=1)],
            [tensor("features", [1, 4, 8])],
            [tensor("result", [1, 4, 8])],
        )
        onnx.save(graph, self.source)
        with self.assertRaises((ValueError, onnx.shape_inference.InferenceError)):
            plan(self.source, group="ctc")

    def test_dropout_requires_proven_inference_mode(self):
        """Reject training and runtime Dropout while accepting inference exports."""
        for mode in ("default", "false", "constant-false", "true", "runtime"):
            with self.subTest(mode=mode):
                inputs = [tensor("features", [1, 4, 8])]
                weights = [numpy_helper.from_array(np.array(0.5, np.float32), "ratio")]
                nodes = []
                arguments = ["features"]
                if mode != "default":
                    arguments += ["ratio", "training"]
                    if mode == "runtime":
                        inputs.append(tensor("training", [], T.BOOL))
                    else:
                        value = numpy_helper.from_array(np.array(mode == "true"), "training")
                        if mode == "constant-false":
                            nodes.append(h.make_node("Constant", [], ["training"], value=value))
                        else:
                            weights.append(value)
                nodes.append(h.make_node("Dropout", arguments, ["result"]))
                graph = model(nodes, inputs, [tensor("result", [1, 4, 8])], weights)
                onnx.save(graph, self.source)
                if mode in ("true", "runtime"):
                    with self.assertRaisesRegex(ValueError, "Dropout in inference mode"):
                        plan(self.source, group="ctc")
                else:
                    self.assertEqual(plan(self.source, group="ctc")["group"], "ctc")
        for is_test in (0, 1):
            graph = model(
                [h.make_node("Dropout", ["features"], ["result"], is_test=is_test)],
                [tensor("features", [1, 4, 8])],
                [tensor("result", [1, 4, 8])],
                opset=6,
            )
            onnx.save(graph, self.source)
            if is_test:
                self.assertEqual(plan(self.source, group="ctc")["group"], "ctc")
            else:
                with self.assertRaisesRegex(ValueError, "Dropout in inference mode"):
                    plan(self.source, group="ctc")

    def test_failed_preparation_records_failure_and_preserves_source(self):
        """Keep a write failure from becoming a prepared or compiled result."""
        graph = model(
            [h.make_node("Identity", ["features"], ["result"])],
            [tensor("features", [1, 4, 8])],
            [tensor("result", [1, 4, 8])],
        )
        onnx.save(graph, self.source)
        original = self.source.read_bytes()
        report = plan(self.source, group="ctc")
        with (
            patch("onnx.save_model", side_effect=OSError("simulated disk write failure")),
            patch("subprocess.call", side_effect=AssertionError("ATC must not start")),
            self.assertRaisesRegex(OSError, "disk write failure"),
        ):
            execute(report, self.output, compile_model=False)
        result = json.loads(Path(str(self.output) + ".group/result.json").read_text())
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["compiled"])
        self.assertIn("disk write failure", result["error"])
        self.assertEqual(self.source.read_bytes(), original)

    def test_existing_output_artifacts_are_preserved(self):
        """Refuse an occupied output prefix before preparing any new files."""
        graph = model(
            [h.make_node("Identity", ["features"], ["result"])],
            [tensor("features", [1, 4, 8])],
            [tensor("result", [1, 4, 8])],
        )
        onnx.save(graph, self.source)
        report = plan(self.source, group="ctc")
        for suffix in (".om", ".atc.log", ".work", ".report.json", ".sensevoice", ".group"):
            with self.subTest(suffix=suffix):
                occupied = Path(str(self.output) + suffix)
                occupied.write_bytes(b"existing artifact")
                with self.assertRaises(FileExistsError):
                    execute(report, self.output, compile_model=False)
                self.assertEqual(occupied.read_bytes(), b"existing artifact")
                occupied.unlink()

    def test_external_weight_changes_invalidate_the_plan(self):
        """Detect external weight mutations before creating an output directory."""
        graph = model(
            [h.make_node("MatMul", ["features", "weight"], ["result"])],
            [tensor("features", [1, 4, 16])],
            [tensor("result", [1, 4, 8])],
            [numpy_helper.from_array(np.ones((16, 8), np.float32), "weight")],
        )
        onnx.save_model(
            graph,
            str(self.source),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="source.bin",
            size_threshold=0,
        )
        report = plan(self.source, group="ctc")
        self.assertEqual(len(report["source_assets"]), 2)
        external = self.root / "source.bin"
        external.write_bytes(bytes([external.read_bytes()[0] ^ 1]) + external.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, "changed since planning"):
            execute(report, self.output, compile_model=False)
        self.assertFalse(Path(str(self.output) + ".group").exists())

    def test_external_assets_are_copied_into_independent_candidate(self):
        """Keep prepared graphs loadable after removing original external assets."""
        graph = model(
            [h.make_node("MatMul", ["features", "weight"], ["result"])],
            [tensor("features", [1, 4, 16])],
            [tensor("result", [1, 4, 80])],
            [numpy_helper.from_array(np.ones((16, 80), np.float32), "weight")],
        )
        onnx.save_model(
            graph,
            str(self.source),
            save_as_external_data=True,
            all_tensors_to_one_file=True,
            location="source.bin",
            size_threshold=0,
        )
        original = onnx.load(self.source)
        report = plan(self.source, group="ctc")
        execute(report, self.output, compile_model=False)
        self.source.unlink()
        (self.root / "source.bin").unlink()
        prepared = onnx.load(str(self.output) + ".group/model.onnx")
        self.assert_equivalent(original, prepared, {"features": np.ones((1, 4, 16), np.float32)})

    def test_zero_exit_without_an_om_is_not_success(self):
        """Record failure when a compiler exits zero without publishing an artifact."""
        graph = model(
            [h.make_node("Identity", ["x"], ["y"])],
            [tensor("x", [1, 4, 8])],
            [tensor("y", [1, 4, 8])],
        )
        onnx.save(graph, self.source)
        report = plan(self.source, group="ctc")
        with patch("subprocess.call", return_value=0):
            with self.assertRaisesRegex(RuntimeError, "nonempty OM"):
                execute(report, self.output)
        result = json.loads(Path(str(self.output) + ".group/result.json").read_text())
        self.assertEqual(result["status"], "failed")
        self.assertFalse(result["compiled"])

    def test_prepare_cli_never_launches_atc(self):
        """Keep the public preparation mode independent of compiler availability."""
        graph = model(
            [h.make_node("Identity", ["x"], ["y"])],
            [tensor("x", [1, 4, 8])],
            [tensor("y", [1, 4, 8])],
        )
        onnx.save(graph, self.source)
        marker = self.root / "atc-started"
        atc = self.root / "atc"
        atc.write_text('#!/bin/sh\ntouch "$ATC_MARKER"\nexit 99\n')
        atc.chmod(0o755)
        entry = Path(__file__).resolve().parents[1] / "onnx_to_om.sh"
        result = subprocess.run(
            [
                "bash",
                str(entry),
                "--prepare",
                str(self.source),
                "--group",
                "ctc",
                "--output",
                str(self.output),
            ],
            env={
                **os.environ,
                "ONNX_PYTHON": sys.executable,
                "ATC_MARKER": str(marker),
                "PATH": str(self.root) + os.pathsep + os.environ["PATH"],
            },
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(marker.exists())
        with self.assertRaises(FileExistsError):
            execute(plan(self.source, group="ctc"), self.output, compile_model=False)

    def test_asr_groups_are_restricted_to_ctc(self):
        """Reject non-CTC ASR groups before opening a source model."""
        for group in ("paraformer", "transducer-encoder"):
            with self.assertRaisesRegex(ValueError, "Unknown model group"):
                plan(self.source, group=group)


if __name__ == "__main__":
    unittest.main()
