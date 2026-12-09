"""First-step extraction follows state-update dataflow, not exporter node names."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from scripts.auto_flow_step import pipeline, propose


class AutoFlowStepTest(unittest.TestCase):
    def test_prepares_all_state_updates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "complete.onnx"
            graph = helper.make_graph([
                helper.make_node("RandomNormalLike", ["mean"], ["noise"]),
                helper.make_node("Mul", ["noise", "sigma"], ["state"]),
                helper.make_node("Sub", ["state", "mean"], ["estimate0"]),
                helper.make_node("Mul", ["estimate0", "dt"], ["scaled0"]),
                helper.make_node("Add", ["state", "scaled0"], ["state1"]),
                helper.make_node("Sub", ["state1", "mean"], ["estimate1"]),
                helper.make_node("Mul", ["estimate1", "dt"], ["scaled1"]),
                helper.make_node("Add", ["state1", "scaled1"], ["result"]),
            ], "two flow steps",
                [helper.make_tensor_value_info("mean", TensorProto.FLOAT, [1, 1, 2])],
                [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 1, 2])],
                [numpy_helper.from_array(np.asarray(0.5, np.float32), "sigma"),
                 numpy_helper.from_array(np.asarray(0.25, np.float32), "dt")])
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            source)
            proposal = propose(source, scope="all")
            self.assertEqual(proposal["state_updates"], ["state1", "result"])
            self.assertEqual(proposal["output"], "result")
            probes = []
            for index in (1, 2):
                path = root / f"probe-{index}.npz"
                np.savez(path, mean=np.full((1, 1, 2), index, np.float32))
                probes.append(path)
            report = pipeline(source, root / "prepared", "prepare", probes, scope="all")
            self.assertEqual(report["status"], "prepared")
            self.assertEqual(report["cpu_parity"]["status"], "passed")
            self.assertEqual(report["extraction"]["outputs"], ["result"])

    def test_prepares_component_with_observed_source_input(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "complete.onnx"
            graph = helper.make_graph([
                helper.make_node("RandomNormalLike", ["mean"], ["noise"]),
                helper.make_node("Mul", ["noise", "sigma"], ["state"]),
                helper.make_node("Sub", ["state", "mean"], ["difference"]),
                helper.make_node("Mul", ["difference", "mask"], ["estimate"]),
                helper.make_node("Mul", ["estimate", "dt"], ["scaled"]),
                helper.make_node("Add", ["state", "scaled"], ["result"]),
            ], "unnamed flow export",
                [helper.make_tensor_value_info("mean", TensorProto.FLOAT, [1, 1, 2]),
                 helper.make_tensor_value_info("mask", TensorProto.FLOAT, [1, 1, 2])],
                [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 1, 2])],
                [numpy_helper.from_array(np.asarray(0.5, np.float32), "sigma"),
                 numpy_helper.from_array(np.asarray(0.25, np.float32), "dt")])
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            source)
            proposal = propose(source)
            self.assertEqual(proposal["inputs"], ["state", "mean"])
            self.assertEqual(proposal["source_inputs"], ["mask"])
            probes = []
            for index in (1, 2):
                path = root / f"probe-{index}.npz"
                np.savez(path, mean=np.full((1, 1, 2), index, np.float32),
                         mask=np.ones((1, 1, 2), np.float32))
                probes.append(path)
            report = pipeline(source, root / "prepared", "prepare", probes)
            self.assertEqual(report["status"], "prepared")
            self.assertEqual(report["cpu_parity"]["status"], "passed")
            self.assertEqual(report["extraction"]["auto_source_inputs"], ["mask"])
            self.assertEqual(report["input_shape"],
                             "state:1,1,2;mean:1,1,2;mask:1,1,2")

    def test_rejects_graph_without_direct_state_update(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "incomplete.onnx"
            graph = helper.make_graph([
                helper.make_node("RandomNormalLike", ["mean"], ["noise"]),
                helper.make_node("Mul", ["noise", "mean"], ["state"]),
                helper.make_node("Identity", ["state"], ["result"]),
            ], "no update",
                [helper.make_tensor_value_info("mean", TensorProto.FLOAT, [1, 1, 2])],
                [helper.make_tensor_value_info("result", TensorProto.FLOAT, [1, 1, 2])])
            onnx.save_model(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)]),
                            source)
            with self.assertRaisesRegex(ValueError, "state update"):
                propose(source)


if __name__ == "__main__":
    unittest.main()
