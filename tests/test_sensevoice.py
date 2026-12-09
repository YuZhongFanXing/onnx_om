from pathlib import Path
import os
import json
import numpy as np
import subprocess
import sys
import tempfile
import unittest

import onnx
from onnx import TensorProto, helper


SCRIPT = Path(__file__).resolve().parents[1] / "sensevoice" / "compile.py"


class SenseVoiceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.model = Path(temporary.name) / "model.onnx"

    def save_model(self, quantized=False):
        inputs = [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", "T", 560]),
            helper.make_tensor_value_info("x_length", TensorProto.INT32, ["N"]),
            helper.make_tensor_value_info("language", TensorProto.INT32, ["N"]),
            helper.make_tensor_value_info("text_norm", TensorProto.INT32, ["N"]),
        ]
        nodes = [helper.make_node("Identity", ["x"], ["output"])]
        if quantized:
            nodes = [helper.make_node("DynamicQuantizeLinear", ["x"], ["q", "scale", "zero"]),
                     helper.make_node("Identity", ["x"], ["output"])]
        graph = helper.make_graph(nodes, "sensevoice", inputs,
                                  [helper.make_tensor_value_info("output", TensorProto.FLOAT, ["N", "T", 560])])
        onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), str(self.model))

    def run_script(self, *arguments):
        return subprocess.run([sys.executable, str(SCRIPT), *arguments, str(self.model)],
                              capture_output=True, text=True)

    def test_check_and_plan_do_not_compile(self):
        self.save_model()
        check = self.run_script("--check")
        self.assertEqual(check.returncode, 0, check.stderr)
        self.assertIn("x:1,256,560;x_length:1;language:1;text_norm:1", check.stdout)
        plan = self.run_script("--plan", "--frames", "512")
        self.assertEqual(plan.returncode, 0, plan.stderr)
        self.assertIn("x:1,512,560", plan.stdout)
        self.assertIn("ATC_INPUT_FORMAT=ND", plan.stdout)
        self.assertFalse(self.model.with_name("model_frames256.om").exists())

    def test_unknown_quantized_pattern_stops_preparation(self):
        self.save_model(quantized=True)
        # Make quantization observable so it cannot be eliminated as dead code.
        model = onnx.load(str(self.model))
        model.graph.output.append(helper.make_tensor_value_info("q", TensorProto.UINT8, ["N", "T", 560]))
        onnx.save(model, str(self.model))
        result = self.run_script("--prepare")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unrecognized live quantization", result.stderr)

    def test_other_interfaces_are_rejected(self):
        self.save_model()
        model = onnx.load(str(self.model))
        model.graph.input[0].name = "speech"
        onnx.save(model, str(self.model))
        result = self.run_script("--check")
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unrecognized SenseVoice interface", result.stderr)

    def test_compile_delegates_to_atc_wrapper(self):
        self.save_model()
        binary = self.model.parent / "bin"
        binary.mkdir()
        atc = binary / "atc"
        atc.write_text("#!/bin/sh\n"
                       "for arg in \"$@\"; do\n"
                       "  case $arg in --output=*) output=${arg#--output=} ;; esac\n"
                       "done\n"
                       "printf OM > \"${output}.om\"\n")
        atc.chmod(0o755)
        output = self.model.parent / "compiled"
        result = subprocess.run(
            [sys.executable, str(SCRIPT), "--compile", str(self.model), "--output", str(output)],
            capture_output=True, text=True,
            env={**os.environ, "PATH": f"{binary}:{os.environ['PATH']}", "ONNX_PYTHON": sys.executable},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(Path(f"{output}.om").read_bytes(), b"OM")
        log = Path(f"{output}.atc.log").read_text()
        self.assertIn("--soc_version=Ascend310B1", log)
        self.assertIn("--input_format=ND", log)
        self.assertIn("--precision_mode=allow_fp32_to_fp16", log)
        self.assertIn("--input_shape=x:1,256,560;x_length:1;language:1;text_norm:1", log)

        # The user-facing entry needs only a path, and respects a static T.
        model = onnx.load(str(self.model))
        model.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 512
        onnx.save(model, str(self.model))
        result = subprocess.run(
            ['bash', str(SCRIPT.parents[1] / 'onnx_to_om.sh'), str(self.model)],
            capture_output=True, text=True,
            env={**os.environ, 'PATH': f"{binary}:{os.environ['PATH']}", 'ONNX_PYTHON': sys.executable},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(self.model.with_suffix('.om').read_bytes(), b'OM')
        self.assertIn('x:1,512,560', self.model.with_suffix('.atc.log').read_text())

        # Quantized source follows the same public entry and prepares automatically.
        del model.graph.node[:]
        model.graph.node.extend([
            helper.make_node('DynamicQuantizeLinear', ['x'], ['q', 'a_s', 'a_z']),
            helper.make_node('MatMulInteger', ['q', 'w', 'a_z', 'z'], ['mm']),
            helper.make_node('Cast', ['mm'], ['cast'], to=TensorProto.FLOAT),
            helper.make_node('Mul', ['s', 'a_s'], ['scales']),
            helper.make_node('Mul', ['scales', 'cast'], ['output']),
        ])
        model.graph.initializer.extend([
            onnx.numpy_helper.from_array(np.ones((560,2), np.int8), 'w'),
            onnx.numpy_helper.from_array(np.array(0, np.int8), 'z'),
            onnx.numpy_helper.from_array(np.array(.1, np.float32), 's'),
        ])
        model.graph.output[0].type.tensor_type.shape.dim[2].dim_value = 2
        onnx.save(model, str(self.model))
        quant_output = self.model.parent / 'quant-output'
        result = subprocess.run(
            ['bash', str(SCRIPT.parents[1] / 'onnx_to_om.sh'), str(self.model), str(quant_output)],
            capture_output=True, text=True,
            env={**os.environ, 'PATH': f"{binary}:{os.environ['PATH']}", 'ONNX_PYTHON': sys.executable},
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        provenance = json.loads(Path(str(quant_output) + '.sensevoice/provenance.json').read_text())
        self.assertEqual(provenance['converted_matmuls'], 1)
        self.assertTrue(Path(str(quant_output) + '.om').exists())


if __name__ == "__main__":
    unittest.main()
