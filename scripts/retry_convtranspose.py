"""One guarded retry for a known CANN 1D ConvTranspose kernel failure."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

from scripts.rewrite_strided_convtranspose import rewrite_all


def matches_failure(log):
    content = Path(log).read_text(errors="replace") if Path(log).is_file() else ""
    return (all(marker in content for marker in (
        "E40021", "Conv2DTranspose", "reuse stages are not in same scope"))
        or all(marker in content for marker in (
            "EZ3002", "Conv2DTranspose", "data type DT_INT64 of input [input_size] is not supported")))


def retry(source, output, group, input_shape, environment, original_log):
    if group != "hifigan" or not matches_failure(original_log):
        return None
    output = Path(output).resolve()
    directory = Path(str(output) + ".group")
    rewritten = directory / "convtranspose-rewritten.onnx"
    result = {"strategy": "strided-convtranspose-matmul", "status": "started"}
    try:
        result["rewrite"] = rewrite_all(source, rewritten)
        runtime_python = os.environ.get("ONNX_RUNTIME_PYTHON", sys.executable)
        parity_command = [runtime_python,
                          str(Path(__file__).with_name("check_rewrite_parity.py")),
                          str(source), str(rewritten), "--input-shape", input_shape]
        checked = subprocess.run(parity_command, capture_output=True, text=True,
                                 timeout=180, check=False)
        (directory / "convtranspose-parity.log").write_text(checked.stdout + checked.stderr)
        result["parity_command"] = parity_command
        if checked.returncode:
            result.update(status="parity_failed", returncode=checked.returncode)
            return result
        result["cpu_parity"] = json.loads(checked.stdout)
        if result["cpu_parity"]["status"] != "passed":
            result["status"] = "parity_failed"
            return result
        retry_output = directory / "convtranspose-retry"
        command = ["bash", str(Path(__file__).resolve().parents[1] / "onnx_to_om.sh"),
                   str(rewritten), str(retry_output), input_shape]
        result["command"] = command
        with (directory / "convtranspose-retry.stdout.log").open("w") as stream:
            completed = subprocess.run(command, env=environment, stdout=stream,
                                       stderr=subprocess.STDOUT, check=False)
        result["returncode"] = completed.returncode
        artifact = Path(str(retry_output) + ".om")
        if completed.returncode or not artifact.is_file() or not artifact.stat().st_size:
            result["status"] = "compile_failed"
            return result
        shutil.copyfile(artifact, Path(str(output) + ".om"))
        result["status"] = "compiled"
        return result
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        result.update(status="retry_failed", error=f"{type(exc).__name__}: {exc}")
        return result
