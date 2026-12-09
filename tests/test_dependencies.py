import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_dependencies", ROOT / "check_dependencies.py")
checker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checker)


class DependencyCheckTest(unittest.TestCase):
    def test_discovery_finds_existing_venv_without_creating_one(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            venv = root / "project" / ".venv"
            venv.mkdir(parents=True)
            (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
            before = sorted(str(path) for path in root.rglob("*"))
            self.assertEqual(list(checker.discover([root])), [str(venv / "bin/python")])
            self.assertEqual(sorted(str(path) for path in root.rglob("*")), before)

    def test_explicit_environment_reports_packages_without_importing_onnxsim(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / "bin"
            binary.mkdir()
            atc = binary / "atc"
            atc.write_text("#!/bin/sh\nexit 0\n")
            atc.chmod(0o755)
            # Importing this would fail; detection must avoid any onnxsim import.
            (root / "onnxsim.py").write_text("raise RuntimeError('must not import onnxsim during detection')\n")
            before = sorted(str(path) for path in root.rglob("*"))
            env = {**os.environ, "PATH": f"{binary}:{os.environ['PATH']}",
                   "PYTHONPATH": str(root), "PYTHONDONTWRITEBYTECODE": "1"}
            result = subprocess.run(
                [sys.executable, "-B", str(ROOT / "check_dependencies.py"),
                 "--python", sys.executable, "--require-fallback"],
                cwd=root, env=env, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("Reuse existing environment", result.stdout)
            self.assertIn("onnxsim: available", result.stdout)
            self.assertNotIn("must not import", result.stdout)
            self.assertEqual(sorted(str(path) for path in root.rglob("*")), before)

    def test_nonexistent_python_is_reported_without_installation(self):
        result = checker.inspect_python("/no/such/python")
        self.assertIn("error", result)
        self.assertFalse(checker.ready(result))


if __name__ == "__main__":
    unittest.main()
