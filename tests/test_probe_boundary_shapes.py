"""Runtime boundary observations for fixed-shape subgraph extraction."""

import os
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from scripts.extract_subgraph import extract
from scripts.probe_boundary_shapes import probe


ROOT = Path(__file__).resolve().parents[1]


class ProbeBoundaryShapesTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source.onnx"
        graph = helper.make_graph(
            [helper.make_node("Range", ["start", "x", "delta"], ["range"]),
             helper.make_node("ReduceSum", ["range"], ["total"], keepdims=0)],
            "data-dependent-boundary",
            [helper.make_tensor_value_info("x", TensorProto.INT64, [])],
            [helper.make_tensor_value_info("total", TensorProto.INT64, [])],
            [numpy_helper.from_array(np.array(0, dtype=np.int64), "start"),
             numpy_helper.from_array(np.array(1, dtype=np.int64), "delta")],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        onnx.save_model(model, str(self.source), save_as_external_data=True,
                        all_tensors_to_one_file=True, location="weights.bin", size_threshold=0)
        self.first = self.root / "first.npz"
        self.second = self.root / "second.npz"
        np.savez(self.first, x=np.array(3, dtype=np.int64))
        np.savez(self.second, x=np.array(3, dtype=np.int64))

    def test_probe_and_extract_data_dependent_boundary_with_external_weights(self):
        observed = probe(self.source, [self.first, self.second], ["range"])
        self.assertEqual(observed["boundary_shapes"], ["range:int64:3"])
        candidate = self.root / "component.onnx"
        command = [sys.executable, str(ROOT / "scripts/extract_subgraph.py"),
                   str(self.source), str(candidate), "--input", "x", "--output", "range",
                   "--probe-inputs", str(self.first), "--probe-inputs", str(self.second)]
        completed = subprocess.run(command, capture_output=True, text=True,
                                   env={**os.environ, "ONNX_RUNTIME_PYTHON": sys.executable})
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        self.assertEqual(json.loads(completed.stdout)["shape_observation"]["boundary_shapes"],
                         ["x:int64:", "range:int64:3"])
        self.assertEqual(onnx.load(str(candidate), load_external_data=False).graph.output[0]
                         .type.tensor_type.shape.dim[0].dim_value, 3)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
        np.testing.assert_array_equal(session.run(None, {"x": np.array(3, dtype=np.int64)})[0],
                                      np.array([0, 1, 2], dtype=np.int64))

    def test_rejects_input_dependent_boundary_shape_change(self):
        np.savez(self.second, x=np.array(4, dtype=np.int64))
        with self.assertRaisesRegex(ValueError, "differs across input probes"):
            probe(self.source, [self.first, self.second], ["range"])

    def test_runtime_confirms_rank_missing_from_shape_inference(self):
        inferred = onnx.shape_inference.infer_shapes(
            onnx.load(str(self.source), load_external_data=False), strict_mode=False)
        boundary = next(value for value in inferred.graph.value_info if value.name == "range")
        boundary.type.tensor_type.ClearField("shape")
        with patch("scripts.probe_boundary_shapes.onnx.shape_inference.infer_shapes",
                   return_value=inferred):
            observed = probe(self.source, [self.first], ["range"])
        self.assertEqual(observed["boundary_shapes"], ["range:int64:3"])

    def test_rejects_conflict_with_source_static_shape(self):
        model = onnx.load(str(self.source))
        model.graph.value_info.append(helper.make_tensor_value_info("range", TensorProto.INT64, [4]))
        onnx.save_model(model, str(self.root / "static.onnx"))
        with self.assertRaisesRegex(ValueError, "conflicts with ONNX"):
            extract(self.root / "static.onnx", self.root / "bad.onnx", ["x"], ["range"],
                    [("range", TensorProto.INT64, [3])])


if __name__ == "__main__":
    unittest.main()
