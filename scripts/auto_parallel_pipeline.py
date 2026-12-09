#!/usr/bin/env python3
"""Audit, compare and compile a recognizable parallel TTS graph."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.auto_parallel_boundaries import propose  # noqa: E402
from scripts.full_graph import run, sha256  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]


def pipeline(source, output, mode, tokens=128, frames=128):
    specification = propose(source, tokens, frames)
    if mode == "plan":
        return {"status": "boundary_candidate", "manifest": specification}
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    manifest = output / "boundaries.json"
    manifest.write_text(json.dumps(specification, indent=2) + "\n")
    report = {"status": "preparing", "source": str(Path(source).resolve()),
              "source_sha256": specification["source_sha256"],
              "manifest": str(manifest), "tokens": tokens, "frames": frames,
              "compiled": False, "board_status": "not_run"}
    started = time.monotonic()
    try:
        prepared = output / "prepared"
        report["preparation"] = run(source, specification, prepared, compile_model=False)
        runtime_python = os.environ.get("ONNX_RUNTIME_PYTHON", sys.executable)
        find_command = [runtime_python, str(ROOT / "scripts/find_parallel_parity_inputs.py"),
                        str(prepared / "text_and_duration.onnx"), "--duration-output",
                        specification["components"][0]["outputs"][1], "--tokens", str(tokens),
                        "--frames", str(frames), "--output-dir", str(output),
                        "--token-input", specification["interface_roles"]["tokens"],
                        "--length-input", specification["interface_roles"]["lengths"],
                        "--scale-input", specification["interface_roles"]["scales"]]
        found = subprocess.run(find_command, capture_output=True, text=True,
                               timeout=180, check=False)
        (output / "find-parity-inputs.log").write_text(found.stdout + found.stderr)
        if found.returncode:
            raise RuntimeError("Could not find fixed-frame parity inputs")
        inputs = json.loads(found.stdout)
        report["parity_inputs"] = inputs
        checks = []
        for item in inputs:
            command = [runtime_python, str(ROOT / "scripts/check_full_graph_parity.py"),
                       str(source), "--manifest", str(manifest), "--extracted-dir",
                       str(prepared), "--inputs", item["path"]]
            checked = subprocess.run(command, capture_output=True, text=True,
                                     timeout=180, check=False)
            log = output / f"parity-token-{item['token']}.log"
            log.write_text(checked.stdout + checked.stderr)
            if checked.returncode:
                raise RuntimeError(f"CPU boundary parity failed for token {item['token']}")
            check = json.loads(checked.stdout)
            if check["status"] != "passed":
                raise RuntimeError(f"CPU boundary parity failed for token {item['token']}")
            checks.append(check)
        report["cpu_parity"] = checks
        if mode == "prepare":
            report["status"] = "prepared"
            return report
        compiled = run(source, specification, output / "compiled", compile_model=True)
        report["compilation"] = compiled
        if compiled["status"] != "compiled":
            raise RuntimeError("At least one neural component failed compilation")
        artifacts = [output / "compiled" / (item["id"] + ".om")
                     for item in specification["components"]]
        if any(not path.is_file() or path.stat().st_size == 0 for path in artifacts):
            raise RuntimeError("A compiled component OM is missing or empty")
        report["oms"] = [{"path": str(path), "bytes": path.stat().st_size,
                          "sha256": sha256(path)} for path in artifacts]
        report.update(status="compiled", compiled=True)
        return report
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        (output / "auto-report.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "prepare", "compile"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--frames", type=int, default=128)
    args = parser.parse_args()
    if args.mode != "plan" and args.output is None:
        parser.error("prepare and compile require --output")
    result = pipeline(args.source, args.output, args.mode, args.tokens, args.frames)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
