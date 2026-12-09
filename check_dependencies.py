#!/usr/bin/env python3
"""Inspect existing Python environments without installing or creating anything."""

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys


# Run inside each interpreter: installed files in another venv are not sufficient.
# Never import onnxsim here: its import can invoke pip if ORT is unavailable.
PROBE = r'''
import importlib.metadata as metadata
import importlib.util
import json
import sys

result = {"python": sys.executable, "version": sys.version.split()[0], "packages": {}}
for name in ("onnx", "onnxruntime", "onnxsim"):
    item = {"available": False}
    try:
        item["version"] = metadata.version(name)
        if importlib.util.find_spec(name) is None:
            raise ImportError("module not found")
        if name != "onnxsim":
            __import__(name)
        else:
            distribution = metadata.distribution(name)
            files = distribution.files or []
            if not any("onnxsim_cpp2py_export" in str(path)
                       and distribution.locate_file(path).is_file() for path in files):
                raise ImportError("onnxsim native extension not found")
            item["note"] = "installed files checked; import deferred to fallback"
        item["available"] = True
    except Exception as exc:
        item["error"] = str(exc)
    result["packages"][name] = item
print(json.dumps(result))
'''


def discover(roots):
    """Bounded search for venv metadata; don't walk installed packages or models."""
    excluded = {".git", "node_modules", "site-packages", "lib", "lib64", "models", "output"}
    for root in roots:
        root = Path(root).absolute()
        for directory, children, files in os.walk(root):
            depth = len(Path(directory).relative_to(root).parts)
            children[:] = sorted(child for child in children if child not in excluded)
            if "pyvenv.cfg" in files:
                yield str(Path(directory) / "bin/python")
                children[:] = []
            elif depth >= 3:
                children[:] = []


def inspect_python(executable):
    try:
        result = subprocess.run(
            [executable, "-B", "-c", PROBE], capture_output=True, text=True, timeout=30,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        if result.returncode:
            return {"python": executable, "error": result.stderr.strip() or "probe failed"}
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError) as exc:
        return {"python": executable, "error": str(exc)}


def ready(item, fallback=False):
    packages = item.get("packages", {})
    required = ("onnx", "onnxruntime", "onnxsim") if fallback else ("onnx",)
    return all(packages.get(name, {}).get("available", False) for name in required)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--python", help="Check only this interpreter; otherwise discover existing venvs")
    parser.add_argument("--search-root", action="append", default=[], help="Additional project directory to search")
    parser.add_argument("--require-fallback", action="store_true", help="Require simplification dependencies too")
    args = parser.parse_args()
    explicit = args.python or os.environ.get("ONNX_PYTHON")
    candidates = [explicit] if explicit else [
        str(Path(os.environ["VIRTUAL_ENV"]) / "bin/python") if os.environ.get("VIRTUAL_ENV") else sys.executable,
        shutil.which("python3"),
        *discover([Path.cwd(), *args.search_root]),
    ]
    unique = []
    for candidate in candidates:
        if candidate:
            located = shutil.which(candidate) or candidate
            # Do not resolve symlinks: different venvs may share one base binary.
            located = os.path.abspath(located)
            if located not in unique:
                unique.append(located)
    print("Detection only: no package installation or environment creation.")
    atc = shutil.which("atc")
    print("ATC: " + (atc or "not in PATH; source /usr/local/Ascend/ascend-toolkit/set_env.sh"))
    results = [inspect_python(candidate) for candidate in unique]
    for item in results:
        print(f"\nPython: {item['python']} ({item.get('version', 'unavailable')})")
        if "error" in item:
            print("  Probe failed: " + item["error"])
            continue
        for name, package in item["packages"].items():
            state = "available" if package["available"] else "missing/broken"
            print(f"  {name}: {state}; version={package.get('version', 'unknown')}")
            if "error" in package:
                print("    " + package["error"])
            if "note" in package:
                print("    " + package["note"])
    selected = next((x for x in results if ready(x, True)), None)
    selected = selected or next((x for x in results if ready(x)), None)
    if selected:
        print("\nReuse existing environment; no reinstall required:")
        print("export ONNX_PYTHON=" + shlex.quote(selected["python"]))
        if not ready(selected, True):
            print("Original compilation is available; simplification dependencies are incomplete.")
        else:
            print("Compilation and simplification dependencies found; installed versions are preserved.")
            print("Simplifier loading and model compatibility are checked when fallback runs.")
    else:
        print("\nNo environment with a usable onnx import found.")
    print("Check another environment: python3 check_dependencies.py --python /path/to/venv/bin/python")
    print("Only if dependencies are missing, follow the conditional installation steps in README.md.")
    return 0 if atc and selected and ready(selected, args.require_fallback) else 1


if __name__ == "__main__":
    sys.exit(main())
