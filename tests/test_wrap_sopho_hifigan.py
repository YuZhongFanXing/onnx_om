"""Verify the supported Sopho layout wrapper preserves the original output."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

from scripts.wrap_sopho_hifigan import sha256, wrap


def sopho_fixture():
    graph = helper.make_graph(
        [helper.make_node("ReduceMean", ["logmel"], ["mean"], axes=[1], keepdims=1,
                          name="WrapMelSqueeze"),
         helper.make_node("Cast", ["mean"], ["transpose_103.tmp_0"],
                          to=TensorProto.FLOAT, name="OutputCast")],
        "Sopho layout fixture",
        [helper.make_tensor_value_info("logmel", TensorProto.FLOAT, ["frames", 80])],
        [helper.make_tensor_value_info("transpose_103.tmp_0", TensorProto.FLOAT,
                                       ["samples", 1])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 9)])
    model.ir_version = 10
    return model


class WrapSophoHifiganTest(unittest.TestCase):
    def test_wrapped_output_is_exact_and_node_names_are_unique(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "source.onnx", root / "wrapped.onnx"
            onnx.save(sopho_fixture(), source)
            before = sha256(source)
            wrap(source, target)
            self.assertEqual(sha256(source), before)
            wrapped = onnx.load(target)
            onnx.checker.check_model(wrapped)
            names = [node.name for node in wrapped.graph.node if node.name]
            self.assertEqual(len(names), len(set(names)))
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            original = ort.InferenceSession(str(source), sess_options=options)
            candidate = ort.InferenceSession(str(target), sess_options=options)
            mel = np.random.default_rng(11).normal(size=(1, 80, 6)).astype(np.float32)
            reference = original.run(None, {"logmel": mel[0].T})[0]
            waveform = candidate.run(None, {"mel": mel})[0]
            np.testing.assert_allclose(waveform, reference.T[None, :, :], rtol=1e-6, atol=1e-6)

    def test_rejects_other_exporters_and_existing_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "source.onnx", root / "wrapped.onnx"
            model = sopho_fixture()
            model.graph.output[0].name = "unexpected"
            model.graph.node[-1].output[0] = "unexpected"
            onnx.save(model, source)
            with self.assertRaisesRegex(ValueError, "Sopho FP32 waveform output"):
                wrap(source, target)
            self.assertFalse(target.exists())

            onnx.save(sopho_fixture(), source)
            target.write_bytes(b"existing")
            with self.assertRaises(FileExistsError):
                wrap(source, target)
            self.assertEqual(target.read_bytes(), b"existing")


if __name__ == "__main__":
    unittest.main()
