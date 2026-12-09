"""A failed original build is retried only after a checked rewrite."""

import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from scripts.retry_convtranspose import matches_failure, retry


class ConvTransposeRetryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "model"
        (self.root / "model.group").mkdir()
        self.log = self.root / "model.atc.log"

    def test_only_specific_kernel_failure_matches(self):
        self.log.write_text("E40021 Conv2DTranspose reuse stages are not in same scope")
        self.assertTrue(matches_failure(self.log))
        self.assertIsNone(retry("source.onnx", self.output, "text-encoder", "x:1,2", {}, self.log))
        self.log.write_text("E40021 Conv2DTranspose unsupported kernel size")
        self.assertFalse(matches_failure(self.log))
        self.log.write_text("EZ3002 Conv2DTranspose data type DT_INT64 of input [input_size] is not supported")
        self.assertTrue(matches_failure(self.log))

    @patch("scripts.retry_convtranspose.rewrite_all", return_value={"rewrites": [{}]})
    @patch("scripts.retry_convtranspose.subprocess.run")
    def test_parity_failure_prevents_compiler_retry(self, run, _rewrite):
        self.log.write_text("E40021 Conv2DTranspose reuse stages are not in same scope")
        run.return_value = CompletedProcess([], 1, "", "not equivalent")
        result = retry("source.onnx", self.output, "hifigan", "x:1,2", {}, self.log)
        self.assertEqual(result["status"], "parity_failed")
        run.assert_called_once()
        self.assertFalse(Path(str(self.output) + ".om").exists())

    @patch("scripts.retry_convtranspose.rewrite_all", return_value={"rewrites": [{"stride": 2}]})
    @patch("scripts.retry_convtranspose.subprocess.run")
    def test_equivalent_rewrite_can_publish_compiled_artifact(self, run, _rewrite):
        self.log.write_text("E40021 Conv2DTranspose reuse stages are not in same scope")

        def process(command, **_kwargs):
            if "check_rewrite_parity.py" in command[1]:
                return CompletedProcess(command, 0, json.dumps({"status": "passed"}), "")
            (self.root / "model.group/convtranspose-retry.om").write_bytes(b"compiled")
            return CompletedProcess(command, 0)

        run.side_effect = process
        result = retry("source.onnx", self.output, "hifigan", "x:1,2", {}, self.log)
        self.assertEqual(result["status"], "compiled")
        self.assertEqual(Path(str(self.output) + ".om").read_bytes(), b"compiled")
        self.assertEqual(run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
