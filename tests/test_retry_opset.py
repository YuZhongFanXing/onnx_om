"""Check guarded high-opset retry and artifact publication."""

import json
import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from scripts.retry_opset import matches_failure, retry


class OpsetRetryTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output = self.root / "model"
        (self.root / "model.group").mkdir()
        self.log = self.root / "model.atc.log"

    def test_only_parser_failure_triggers(self):
        self.log.write_text("E19010 No parser is registered for Op [/node]")
        self.assertTrue(matches_failure(self.log))
        self.log.write_text("E19010 shape error")
        self.assertFalse(matches_failure(self.log))

    @patch("scripts.retry_opset.normalize", return_value={"target_opset": 17})
    @patch("scripts.retry_opset.subprocess.run")
    def test_failed_candidate_cannot_publish_partial_om(self, run, _normalize):
        self.log.write_text("E19010 No parser is registered for Op [/node]")

        def process(command, **_kwargs):
            if "check_rewrite_parity.py" in command[1]:
                return CompletedProcess(command, 0, json.dumps({"status": "passed"}), "")
            (self.root / "model.group/opset-normalized.om").write_bytes(b"partial")
            return CompletedProcess(command, 1)

        run.side_effect = process
        result = retry("source.onnx", self.output, "ctc", "x:1,2", {}, self.log)
        self.assertEqual(result["status"], "compile_failed")
        self.assertFalse(Path(str(self.output) + ".om").exists())

    @patch("scripts.retry_opset.normalize", return_value={"target_opset": 17})
    @patch("scripts.retry_opset.subprocess.run")
    def test_successful_candidate_is_published(self, run, _normalize):
        self.log.write_text("E19010 No parser is registered for Op [/node]")

        def process(command, **_kwargs):
            if "check_rewrite_parity.py" in command[1]:
                return CompletedProcess(command, 0, json.dumps({"status": "passed"}), "")
            (self.root / "model.group/opset-normalized.om").write_bytes(b"compiled")
            return CompletedProcess(command, 0)

        run.side_effect = process
        result = retry("source.onnx", self.output, "ctc", "x:1,2", {}, self.log)
        self.assertEqual(result["status"], "compiled")
        self.assertEqual(Path(str(self.output) + ".om").read_bytes(), b"compiled")


if __name__ == "__main__":
    unittest.main()
