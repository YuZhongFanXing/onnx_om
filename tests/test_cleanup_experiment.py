"""Experiment cleanup removes only verified generated artifacts."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.cleanup_experiment import cleanup


class CleanupExperimentTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.catalog = {"cases": [{"id": "case"}]}
        for phase in ("initial", "final"):
            directory = self.root / phase / "case"
            directory.mkdir(parents=True)
            artifact = directory / "model.om"
            artifact.write_bytes(b"verified OM")
            (directory / "model.work").mkdir()
            (directory / "model.work" / "copy.om").write_bytes(b"copy")
            (directory / "command.log").write_text("compiler evidence\n")
            (directory / "result.json").write_text(json.dumps({
                "status": "compiled", "compiled": True, "board_status": "passed",
                "oms": [{"path": str(artifact),
                         "sha256": hashlib.sha256(artifact.read_bytes()).hexdigest()}],
            }))

    @patch("scripts.cleanup_experiment.validate")
    def test_dry_run_then_remove_artifacts_only(self, _validate):
        report = cleanup(self.catalog, self.root)
        self.assertFalse(report["applied"])
        self.assertTrue((self.root / "initial/case/model.om").exists())
        report = cleanup(self.catalog, self.root, apply=True)
        self.assertEqual(report["cases"], 2)
        for phase in ("initial", "final"):
            directory = self.root / phase / "case"
            self.assertFalse((directory / "model.om").exists())
            self.assertFalse((directory / "model.work").exists())
            self.assertTrue((directory / "command.log").exists())
            self.assertFalse(json.loads((directory / "result.json").read_text())[
                "artifacts_retained"])

    @patch("scripts.cleanup_experiment.validate")
    def test_unverified_board_result_blocks_cleanup(self, _validate):
        result_path = self.root / "final/case/result.json"
        result = json.loads(result_path.read_text())
        result["board_status"] = "not_run"
        result_path.write_text(json.dumps(result))
        with self.assertRaisesRegex(ValueError, "board check"):
            cleanup(self.catalog, self.root, apply=True)
        self.assertTrue((self.root / "initial/case/model.om").exists())


if __name__ == "__main__":
    unittest.main()
