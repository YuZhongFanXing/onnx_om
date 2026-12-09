"""Verify Koko's Euler-output extraction on a small compatible graph."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from scripts.extract_koko_velocity import extract, sha256


def flow_step(velocity_uses_dt=False):
    velocity_inputs = ["dt", "mu"] if velocity_uses_dt else ["x", "mu"]
    nodes = [
        helper.make_node("Add", velocity_inputs, ["raw_velocity"]),
        helper.make_node("Mul", ["dt", "raw_velocity"], ["scaled"]),
        helper.make_node("Add", ["x", "scaled"], ["x_next"]),
    ]
    graph = helper.make_graph(
        nodes, "Koko Euler fixture",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 4]),
         helper.make_tensor_value_info("mu", TensorProto.FLOAT, [1, 2, 4]),
         helper.make_tensor_value_info("dt", TensorProto.FLOAT, [1])],
        [helper.make_tensor_value_info("x_next", TensorProto.FLOAT, [1, 2, 4])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    return model


class ExtractKokoVelocityTest(unittest.TestCase):
    def test_output_matches_euler_velocity_and_drops_dt(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "flow.onnx", root / "velocity.onnx"
            onnx.save(flow_step(), source)
            before = sha256(source)
            summary = extract(source, target)
            self.assertEqual(sha256(source), before)
            self.assertEqual(summary["velocity_tensor"], "raw_velocity")
            candidate = onnx.load(target)
            self.assertEqual([value.name for value in candidate.graph.input], ["x", "mu"])
            self.assertEqual(candidate.graph.output[0].name, "velocity")
            onnx.checker.check_model(candidate)

            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            original = ort.InferenceSession(str(source), sess_options=options)
            rewritten = ort.InferenceSession(str(target), sess_options=options)
            x = np.random.default_rng(7).normal(size=(1, 2, 4)).astype(np.float32)
            mu = np.random.default_rng(8).normal(size=(1, 2, 4)).astype(np.float32)
            dt = np.array([0.125], dtype=np.float32)
            next_state = original.run(None, {"x": x, "mu": mu, "dt": dt})[0]
            velocity = rewritten.run(None, {"x": x, "mu": mu})[0]
            np.testing.assert_allclose(velocity, (next_state - x) / dt, rtol=1e-6, atol=1e-6)

    def test_rejects_dt_dependent_velocity_and_existing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "flow.onnx", root / "velocity.onnx"
            onnx.save(flow_step(velocity_uses_dt=True), source)
            with self.assertRaisesRegex(ValueError, "depends on dt"):
                extract(source, target)
            self.assertFalse(target.exists())

            onnx.save(flow_step(), source)
            target.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                extract(source, target)
            self.assertEqual(target.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
