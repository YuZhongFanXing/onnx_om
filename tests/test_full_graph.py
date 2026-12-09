"""Complete-graph manifests must account for every source operator."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from scripts.full_graph import audit


class FullGraphAuditTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / "complete.onnx"
        graph = helper.make_graph([
            helper.make_node("MatMul", ["features", "weight"], ["hidden"]),
            helper.make_node("Relu", ["hidden"], ["decoded"]),
            helper.make_node("Shape", ["decoded"], ["dimensions"]),
        ], "complete", [helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, 3])],
            [helper.make_tensor_value_info("decoded", TensorProto.FLOAT, [1, 3]),
             helper.make_tensor_value_info("dimensions", TensorProto.INT64, [2])],
            [helper.make_tensor("weight", TensorProto.FLOAT, [3, 3], [1] * 9)])
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
        model.ir_version = 10
        onnx.save_model(model, str(self.source))
        self.spec = {
            "source_sha256": hashlib.sha256(self.source.read_bytes()).hexdigest(),
            "components": [{"id": "decoder", "group": "parallel-acoustic",
                            "inputs": ["features"], "outputs": ["decoded"]}],
            "host_node_indices": [2],
        }

    def test_neural_component_and_host_shape_are_covered(self):
        result = audit(self.source, self.spec)
        self.assertEqual(result["covered_neural_nodes"], 2)
        self.assertEqual(result["host_nodes"], 1)

    def test_uncovered_neural_node_rejected(self):
        self.spec["components"][0]["outputs"] = ["hidden"]
        with self.assertRaisesRegex(ValueError, "Unassigned ONNX operators"):
            audit(self.source, self.spec)

    def test_neural_node_cannot_be_declared_host_control(self):
        self.spec["components"][0]["outputs"] = ["hidden"]
        self.spec["host_node_indices"] = [1, 2]
        with self.assertRaisesRegex(ValueError, "non-control operators"):
            audit(self.source, self.spec)

    def test_source_change_invalidates_manifest(self):
        self.spec["source_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "source_sha256"):
            audit(self.source, self.spec)

    def test_reviewed_host_stage_accepts_scalar_but_rejects_vector_weight(self):
        model = onnx.load(str(self.source))
        model.graph.node.extend([helper.make_node("Mul", ["decoded", "scale"], ["scaled"])])
        model.graph.output.extend([helper.make_tensor_value_info(
            "scaled", TensorProto.FLOAT, [1, 3])])
        self.spec["host_stages"] = [{
            "reason": "postprocess", "ranges": [[3, 3]],
            "review": "A scalar scale is applied to the component output.",
        }]
        for dimensions, values, accepted in (([], [2], True), ([3], [2, 2, 2], False)):
            del model.graph.initializer[1:]
            model.graph.initializer.extend([helper.make_tensor(
                "scale", TensorProto.FLOAT, dimensions, values)])
            onnx.save_model(model, str(self.source))
            self.spec["source_sha256"] = hashlib.sha256(self.source.read_bytes()).hexdigest()
            if accepted:
                self.assertEqual(audit(self.source, self.spec)["host_nodes"], 2)
            else:
                with self.assertRaisesRegex(ValueError, "floating model weights"):
                    audit(self.source, self.spec)


if __name__ == "__main__":
    unittest.main()
