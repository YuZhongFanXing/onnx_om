"""Opt-in regression for the exact SenseVoice ONNX used in the board success case."""

import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sensevoice"))
from adapt import REFERENCE_SOURCE_SHA256, digest


REFERENCE_ONNX = os.environ.get("SENSEVOICE_REFERENCE_ONNX")
REFERENCE_GRAPH_SHA256 = "4021d9a4ea9827f7377d07ae9db47222caa8da9b9b4192296c933cd54b6d1112"


@unittest.skipUnless(REFERENCE_ONNX, "set SENSEVOICE_REFERENCE_ONNX to run the full reference regression")
class ReferenceCaseTest(unittest.TestCase):
    def test_unified_entry_preserves_historical_graph_and_atc_options(self):
        source = Path(REFERENCE_ONNX)
        self.assertEqual(digest(source), REFERENCE_SOURCE_SHA256)
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            binary = root / "bin"
            binary.mkdir()
            atc = binary / "atc"
            atc.write_text(
                "#!/bin/sh\n"
                "printf '%s\\n' \"$@\" > \"$FAKE_ATC_ARGS\"\n"
                "for arg in \"$@\"; do\n"
                "  case $arg in --output=*) output=${arg#--output=} ;; esac\n"
                "done\n"
                "printf OM > \"${output}.om\"\n"
            )
            atc.chmod(0o755)
            output = root / "compiled"
            arguments = root / "atc-args.txt"
            env = {**os.environ, "PATH": f"{binary}:{os.environ['PATH']}",
                   "ONNX_PYTHON": sys.executable, "FAKE_ATC_ARGS": str(arguments)}
            env.pop("AUTO_FALLBACK", None)
            env.pop("ATC_LOG_LEVEL", None)
            result = subprocess.run(
                ["bash", str(Path(__file__).resolve().parents[1] / "onnx_to_om.sh"),
                 str(source), str(output)],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            directory = Path(str(output) + ".sensevoice")
            prepared = directory / "model.dequantized.onnx"
            changes = json.loads((directory / "provenance.json").read_text())
            self.assertEqual(changes["adapter"], "historical_reference")
            self.assertEqual(changes["converted_matmuls"], 281)
            self.assertEqual(changes["input_shape"], "x:1,256,560;x_length:1;language:1;text_norm:1")
            self.assertEqual(prepared.stat().st_size, 937634389)
            self.assertEqual(digest(prepared), REFERENCE_GRAPH_SHA256)
            self.assertFalse((directory / "weights.bin").exists())
            report = json.loads(Path(str(output) + ".report.json").read_text())
            self.assertFalse(report["auto_fallback"])
            self.assertEqual(report["successful_stage"], "00-original")
            command = arguments.read_text()
            for option in ("--soc_version=Ascend310B1", "--input_format=ND",
                           "--precision_mode=allow_fp32_to_fp16", "--log=error",
                           "--input_shape=x:1,256,560;x_length:1;language:1;text_norm:1"):
                self.assertIn(option, command)


if __name__ == "__main__":
    unittest.main()
