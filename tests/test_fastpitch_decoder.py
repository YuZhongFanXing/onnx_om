"""Verify the fixed-frame FastPitch decoder keeps both runtime inputs."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from scripts.extract_fastpitch_decoder import EXPANDED, MASK, extract


class FastPitchDecoderTest(unittest.TestCase):
    def test_extracted_decoder_matches_full_graph(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.onnx"
            candidate = Path(temporary) / "decoder.onnx"
            frames = 4
            indices = numpy_helper.from_array(np.arange(80, dtype=np.int64), "indices")
            graph = helper.make_graph(
                [
                    helper.make_node("Identity", ["hidden"], [EXPANDED]),
                    helper.make_node("Identity", ["mask_input"], [MASK]),
                    helper.make_node("Cast", [MASK], ["float_mask"], to=TensorProto.FLOAT),
                    helper.make_node("Mul", [EXPANDED, "float_mask"], ["masked"]),
                    helper.make_node("Gather", ["masked", "indices"], ["features"], axis=2),
                    helper.make_node("Transpose", ["features"], ["mel_spec"], perm=[0, 2, 1]),
                ],
                "fixture",
                [helper.make_tensor_value_info("hidden", TensorProto.FLOAT, [1, frames, 384]),
                 helper.make_tensor_value_info("mask_input", TensorProto.BOOL, [1, frames, 1])],
                [helper.make_tensor_value_info("mel_spec", TensorProto.FLOAT, [1, 80, frames])],
                [indices],
            )
            original = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
            onnx.save(original, source)
            summary = extract(source, candidate, frames)
            self.assertEqual(summary["output_shape"], [1, 80, frames])

            inputs = {
                "hidden": np.arange(frames * 384, dtype=np.float32).reshape(1, frames, 384),
                "mask_input": np.array([[[True], [False], [True], [True]]]),
            }
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            original.graph.output.extend([
                helper.make_tensor_value_info(EXPANDED, TensorProto.FLOAT, [1, frames, 384]),
                helper.make_tensor_value_info(MASK, TensorProto.BOOL, [1, frames, 1]),
            ])
            reference, hidden, mask = ort.InferenceSession(
                original.SerializeToString(), options, providers=["CPUExecutionProvider"]
            ).run(None, inputs)
            actual = ort.InferenceSession(
                str(candidate), options, providers=["CPUExecutionProvider"]
            ).run(None, {"expanded_hidden": hidden, "valid_mask": mask})[0]
            np.testing.assert_array_equal(actual, reference)


if __name__ == "__main__":
    unittest.main()
