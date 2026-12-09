"""Retry a parser-rejected high-opset graph through checked normalization."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.normalize_opset import normalize
from scripts.retry_convtranspose import matches_failure as convtranspose_failure
from scripts.retry_convtranspose import retry as retry_convtranspose


ROOT = Path(__file__).resolve().parents[1]


def matches_failure(log):
    content = Path(log).read_text(errors="replace") if Path(log).is_file() else ""
    return "E19010" in content and "No parser is registered for Op" in content


def retry(source, output, group, input_shape, environment, original_log):
    if not matches_failure(original_log):
        return None
    output = Path(output).resolve()
    directory = Path(str(output) + ".group")
    candidate = directory / "opset-normalized.onnx"
    result = {"strategy": "checked-opset-normalization", "status": "started"}
    try:
        result["normalization"] = normalize(source, candidate)
        runtime_python = os.environ.get("ONNX_RUNTIME_PYTHON", sys.executable)
        parity_command = [runtime_python, str(ROOT / "scripts/check_rewrite_parity.py"),
                          str(source), str(candidate), "--input-shape", input_shape]
        checked = subprocess.run(parity_command, capture_output=True, text=True,
                                 timeout=180, check=False)
        (directory / "opset-parity.log").write_text(checked.stdout + checked.stderr)
        result["parity_command"] = parity_command
        if checked.returncode:
            result.update(status="parity_failed", returncode=checked.returncode)
            return result
        result["cpu_parity"] = json.loads(checked.stdout)
        if result["cpu_parity"]["status"] != "passed":
            result["status"] = "parity_failed"
            return result
        candidate_output = directory / "opset-normalized"
        command = ["bash", str(ROOT / "onnx_to_om.sh"), str(candidate),
                   str(candidate_output), input_shape]
        result["command"] = command
        with (directory / "opset-compile.stdout.log").open("w") as stream:
            completed = subprocess.run(command, env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, check=False)
        result["returncode"] = completed.returncode
        artifact = Path(str(candidate_output) + ".om")
        success = completed.returncode == 0
        if completed.returncode and group == "hifigan" and convtranspose_failure(
                Path(str(candidate_output) + ".atc.log")):
            Path(str(candidate_output) + ".group").mkdir(exist_ok=False)
            result["convtranspose_retry"] = retry_convtranspose(
                candidate, candidate_output, group, input_shape, environment,
                Path(str(candidate_output) + ".atc.log"))
            success = result["convtranspose_retry"] is not None and result[
                "convtranspose_retry"]["status"] == "compiled"
        if not success or not artifact.is_file() or not artifact.stat().st_size:
            result["status"] = "compile_failed"
            return result
        shutil.copyfile(artifact, Path(str(output) + ".om"))
        result["status"] = "compiled"
        return result
    except Exception as exc:
        result.update(status="retry_failed", error=f"{type(exc).__name__}: {exc}")
        return result
