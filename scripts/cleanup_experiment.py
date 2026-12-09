#!/usr/bin/env python3
"""Remove verified experiment build artifacts while retaining results and logs."""

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.validate_experiment import validate


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def targets(case_dir):
    directories = sorted((path for path in case_dir.rglob("*.work") if path.is_dir()),
                         key=lambda path: len(path.parts))
    files = [path for path in case_dir.rglob("*") if path.is_file()
             and (path.name.endswith((".om", ".onnx", ".onnx.weights"))
                  or path.name == "weights.bin" and path.parent.name.endswith(".group"))
             and not any(parent in directories for parent in path.parents)]
    return directories, files


def directory_bytes(directory):
    return sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())


def cleanup(catalog, root, apply=False):
    validate(catalog)
    cases = []
    for phase in ("initial", "final"):
        for case in catalog["cases"]:
            case_dir = root / phase / case["id"]
            result_path = case_dir / "result.json"
            if not result_path.is_file():
                raise FileNotFoundError(f"Missing experiment result: {result_path}")
            result = json.loads(result_path.read_text())
            if result["status"] not in ("compiled", "failed", "timeout"):
                raise ValueError(f"Experiment is not finished: {result_path}")
            if result.get("compiled") and result.get("board_status") != "passed":
                raise ValueError(f"Compiled OM has no passing board check: {result_path}")
            for item in result.get("oms", []):
                artifact = Path(item["path"])
                if not artifact.resolve().is_relative_to(case_dir.resolve()):
                    raise ValueError(f"OM path escapes case directory: {artifact}")
                if artifact.exists() and sha256(artifact) != item["sha256"]:
                    raise ValueError(f"OM checksum changed: {artifact}")
            directories, files = targets(case_dir)
            size = sum(directory_bytes(path) for path in directories)
            size += sum(path.stat().st_size for path in files)
            cases.append((result_path, result, directories, files, size))
    total = sum(item[4] for item in cases)
    if apply:
        for result_path, result, directories, files, size in cases:
            for path in files:
                path.unlink()
            for path in directories:
                shutil.rmtree(path)
            result["artifacts_retained"] = False
            result["cleanup_removed_bytes"] = size
            result_path.write_text(json.dumps(result, indent=2) + "\n")
    return {"cases": len(cases), "removed_bytes" if apply else "removable_bytes": total,
            "applied": apply}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("results_root", type=Path)
    parser.add_argument("--apply", action="store_true", help="Remove verified build artifacts")
    args = parser.parse_args()
    print(json.dumps(cleanup(json.loads(args.catalog.read_text()),
                             args.results_root, args.apply), indent=2))


if __name__ == "__main__":
    main()
