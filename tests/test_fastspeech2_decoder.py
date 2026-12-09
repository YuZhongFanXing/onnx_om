"""Keep the fixed-frame decoder boundary and batch wrapper equivalent."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from scripts.extract_fastspeech2_decoder import CUT_NAME, extract


class FastSpeech2DecoderTest(unittest.TestCase):
    def test_extracted_decoder_matches_full_graph(self):
        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "source.onnx"
            candidate = Path(temporary) / "decoder.onnx"
            width = 4
            bias = numpy_helper.from_array(np.zeros((1, width, 256), dtype=np.float32), "bias")
            mel_indices = numpy_helper.from_array(np.arange(80, dtype=np.int64), "mel_indices")
            nodes = [
                helper.make_node("Add", ["text", "bias"], [CUT_NAME]),
                helper.make_node("Gather", [CUT_NAME, "mel_indices"], ["spectra"], axis=2),
                helper.make_node("Constant", [], ["zero"], value=numpy_helper.from_array(
                    np.array(0, dtype=np.int64))),
                helper.make_node("Gather", ["spectra", "zero"], ["mel"], axis=0),
            ]
            graph = helper.make_graph(
                nodes, "fixture",
                [helper.make_tensor_value_info("text", TensorProto.FLOAT, [1, width, 256])],
                [helper.make_tensor_value_info("mel", TensorProto.FLOAT, [width, 80])],
                [bias, mel_indices],
            )
            original = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
            onnx.save(original, source)
            summary = extract(source, candidate, width)
            self.assertEqual(summary["output_shape"], [1, width, 80])

            original.graph.output.append(
                helper.make_tensor_value_info(CUT_NAME, TensorProto.FLOAT, [1, width, 256])
            )
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            data = np.arange(width * 256, dtype=np.float32).reshape(1, width, 256)
            reference, state = ort.InferenceSession(
                original.SerializeToString(), options, providers=["CPUExecutionProvider"]
            ).run(None, {"text": data})
            actual = ort.InferenceSession(
                str(candidate), options, providers=["CPUExecutionProvider"]
            ).run(None, {"decoder_state": state})[0]
            np.testing.assert_array_equal(actual[0], reference)


if __name__ == "__main__":
    unittest.main()
