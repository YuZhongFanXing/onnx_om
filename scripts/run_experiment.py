#!/usr/bin/env python3
"""Download and evaluate frozen ONNX cases without replacing failed samples."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.validate_experiment import validate  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
CANN_ENV = Path("/usr/local/Ascend/ascend-toolkit/set_env.sh")
FRAMES = {"ctc": 256, "parallel-acoustic": 128, "flow-estimator": 96,
          "hifigan": 16, "vocos": 128, "text-encoder": 128}


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(asset, destination, endpoint, connections=8):
    if destination.exists():
        if destination.stat().st_size != asset["bytes"] or file_sha256(destination) != asset["sha256"]:
            raise ValueError(f"Existing asset failed checksum: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".partial")
    url = asset["url"].replace("https://huggingface.co", endpoint, 1)
    if connections:
        command = ["aria2c", "-c", "-x", str(connections), "-s", str(connections),
                   "-k", "1M", "--file-allocation=none", "--console-log-level=warn",
                   "--summary-interval=0", "-d", str(destination.parent),
                   "-o", temporary.name, url]
        completed = subprocess.run(command, capture_output=True, text=True, check=False)
        if completed.returncode:
            raise RuntimeError(f"aria2c failed for {destination}: {completed.stderr[-500:]}")
        if temporary.stat().st_size != asset["bytes"] or file_sha256(temporary) != asset["sha256"]:
            raise ValueError(f"Downloaded asset failed pinned size/SHA256: {destination}")
        temporary.rename(destination)
        return
    if temporary.exists():
        raise FileExistsError(f"Incomplete previous download needs review: {temporary}")
    digest = hashlib.sha256()
    size = 0
    try:
        with urlopen(url, timeout=90) as response, open(temporary, "xb") as stream:
            for chunk in iter(lambda: response.read(1024 * 1024), b""):
                size += len(chunk)
                if size > asset["bytes"]:
                    raise ValueError("Downloaded asset exceeds declared size")
                stream.write(chunk)
                digest.update(chunk)
        if size != asset["bytes"] or digest.hexdigest() != asset["sha256"]:
            raise ValueError(f"Downloaded asset failed pinned size/SHA256: {destination}")
        temporary.rename(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def concrete_shape(source, group):
    model = onnx.load(str(source), load_external_data=False)
    initializers = {value.name for value in model.graph.initializer}
    fields = []
    for value in model.graph.input:
        if value.name in initializers:
            continue
        dims = list(value.type.tensor_type.shape.dim)
        if not dims:
            continue
        sizes = []
        for axis, dim in enumerate(dims):
            if dim.HasField("dim_value") and dim.dim_value > 0:
                sizes.append(dim.dim_value)
            elif axis == 0:
                sizes.append(1)
            elif group == "ctc" and len(dims) == 2 and axis == 1:
                sizes.append(16000)
            elif group == "text-encoder" and axis == 1:
                sizes.append(128)
            elif axis == len(dims) - 1 and group in ("hifigan", "vocos", "flow-estimator"):
                sizes.append(FRAMES[group])
            elif axis == 1:
                sizes.append(FRAMES[group])
            else:
                raise ValueError(f"Cannot infer dimension {axis} of {value.name}; record an explicit shape")
        fields.append(value.name + ":" + ",".join(map(str, sizes)))
    return ";".join(fields)


def execution_group(source, category, phase):
    if phase != "final":
        return category
    model = onnx.load(str(source), load_external_data=False)
    if category == "vocos":
        from model_recognition import recognize

        if recognize(model)["auto_group"] == "hifigan":
            return "hifigan"
        return category
    if category != "ctc":
        return category
    inputs = [value for value in model.graph.input
              if value.name not in {weight.name for weight in model.graph.initializer}]
    floats = [value for value in inputs
              if value.type.tensor_type.elem_type in (onnx.TensorProto.FLOAT,
                                                      onnx.TensorProto.FLOAT16)]
    if len(floats) == 1 and len(floats[0].type.tensor_type.shape.dim) == 2:
        return "ctc-waveform"
    return category


def compiler_environment():
    if not CANN_ENV.is_file():
        raise FileNotFoundError(f"CANN environment script is missing: {CANN_ENV}")
    completed = subprocess.run(["bash", "-c", f"source {CANN_ENV} >/dev/null && env -0"],
                               check=True, capture_output=True)
    environment = dict(os.environ)
    for entry in completed.stdout.split(b"\0"):
        if b"=" in entry:
            key, value = entry.split(b"=", 1)
            environment[os.fsdecode(key)] = os.fsdecode(value)
    environment.update(ONNX_PYTHON=sys.executable, ATC_HOST_ENV_OS="linux",
                       ATC_HOST_ENV_CPU="aarch64", OMP_NUM_THREADS="2",
                       TE_PARALLEL_COMPILER="2")
    environment["PATH"] = str(Path(sys.executable).parent) + ":" + environment.get("PATH", "")
    toolkit = Path(environment.get("ASCEND_TOOLKIT_HOME", "/usr/local/Ascend/ascend-toolkit/latest"))
    devlib = toolkit / "x86_64-linux/devlib"
    if not (devlib / "libascend_hal.so").is_file():
        raise FileNotFoundError(f"ATC host development library is missing: {devlib}")
    environment["LD_LIBRARY_PATH"] = str(devlib) + ":" + environment.get("LD_LIBRARY_PATH", "")
    return environment


def run_case(case, assets_root, results_root, phase, endpoint, timeout, compile_model,
             connections=8, boundary_root=None):
    case_dir = results_root / phase / case["id"]
    if case_dir.exists():
        raise FileExistsError(f"Case already has a {phase} result: {case_dir}")
    case_dir.mkdir(parents=True)
    result = {"id": case["id"], "group": case["group"], "split": case["split"],
              "phase": phase, "source_sha256": case["assets"][0]["sha256"],
              "status": "started", "compiled": False, "board_status": "not_run",
              "manual_interventions": 0}
    started = time.monotonic()
    try:
        source_dir = assets_root / case["id"]
        for asset in case["assets"]:
            download(asset, source_dir / asset["path"], endpoint, connections)
        source = source_dir / case["assets"][0]["path"]
        onnx.checker.check_model(str(source))
        shape = concrete_shape(source, case["group"])
        result["input_shape"] = shape
        selected_group = execution_group(source, case["group"], phase)
        result["execution_group"] = selected_group
        boundary = (Path(boundary_root) / (case["id"] + ".json")
                    if boundary_root is not None and phase == "final" else None)
        auto_parallel = False
        if (phase == "final" and selected_group == "parallel-acoustic"
                and not (boundary is not None and boundary.is_file())):
            from scripts.auto_parallel_boundaries import propose

            try:
                propose(source)
            except ValueError:
                pass
            else:
                auto_parallel = True
        if boundary is not None and boundary.is_file():
            command = ["bash", str(ROOT / "onnx_to_om.sh"),
                       "--full-compile" if compile_model else "--full-plan",
                       str(source), "--manifest", str(boundary)]
            if compile_model:
                command += ["--output", str(case_dir / "full")]
            result["boundary_manifest_sha256"] = file_sha256(boundary)
        elif auto_parallel:
            command = ["bash", str(ROOT / "onnx_to_om.sh"),
                       "--auto-parallel-compile" if compile_model else "--auto-parallel-plan",
                       str(source)]
            if compile_model:
                command += ["--output", str(case_dir / "auto")]
            result["boundary_selection"] = "graph_derived"
        else:
            command = ["bash", str(ROOT / "onnx_to_om.sh"),
                       "--compile" if compile_model else "--plan", str(source),
                       "--group", selected_group, "--input-shape", shape]
            if phase == "final" and selected_group == "hifigan":
                command.append("--allow-unproven-shapes")
                from model_recognition import recognize

                feature_input = recognize(onnx.load(str(source), load_external_data=False)).get(
                    "feature_input")
                if feature_input:
                    command += ["--feature-input", feature_input]
            if compile_model:
                command += ["--output", str(case_dir / "model")]
        result["command"] = command
        env = compiler_environment()
        with open(case_dir / "command.log", "w") as log:
            try:
                completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, timeout=timeout, check=False)
                result["returncode"] = completed.returncode
                result["status"] = "compiled" if compile_model and completed.returncode == 0 else (
                    "planned" if not compile_model and completed.returncode == 0 else "failed")
            except subprocess.TimeoutExpired:
                result["status"] = "timeout"
        artifacts = (sorted((case_dir / "full").glob("*.om")) if boundary is not None
                     and boundary.is_file() else
                     sorted((case_dir / "auto/compiled").glob("*.om")) if auto_parallel
                     else [case_dir / "model.om"])
        if result["status"] == "compiled":
            if not artifacts or any(not path.is_file() or path.stat().st_size == 0
                                    for path in artifacts):
                raise RuntimeError("Compiler returned success without a nonempty OM")
            result["compiled"] = True
            result["oms"] = [{"path": str(path), "bytes": path.stat().st_size,
                              "sha256": file_sha256(path)} for path in artifacts]
            postprocess = case_dir / "model.postprocess.json"
            if postprocess.is_file():
                result["postprocess"] = {"path": str(postprocess),
                                         "sha256": file_sha256(postprocess)}
    except Exception as exc:
        result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    except KeyboardInterrupt:
        result["status"] = "interrupted"
        raise
    finally:
        result["elapsed_seconds"] = time.monotonic() - started
        (case_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def board_case(case, results_root, phase, timeout):
    case_dir = results_root / phase / case["id"]
    result_path = case_dir / "result.json"
    result = json.loads(result_path.read_text())
    if not result.get("compiled"):
        raise ValueError(f"Case {case['id']} has no compiled OM")
    artifacts = result.get("oms") or [dict(result["om"], path=str(case_dir / "model.om"))]
    for item in artifacts:
        if file_sha256(item["path"]) != item["sha256"]:
            raise ValueError(f"OM checksum changed for case {case['id']}")
    started = time.monotonic()
    checks = []
    for index, item in enumerate(artifacts):
        command = ["bash", str(ROOT / "scripts/verify_om_on_board.sh"), item["path"]]
        try:
            completed = subprocess.run(command, cwd=ROOT, capture_output=True,
                                       text=True, timeout=timeout, check=False)
            (case_dir / f"board-{index}.log").write_text(completed.stdout + completed.stderr)
            check = {"path": item["path"], "returncode": completed.returncode,
                     "status": "passed" if completed.returncode == 0 else "failed"}
            if completed.returncode == 0:
                check["result"] = json.loads(completed.stdout.strip().splitlines()[-1])
        except subprocess.TimeoutExpired:
            check = {"path": item["path"], "status": "timeout"}
        checks.append(check)
        if check["status"] != "passed":
            break
    result["board_checks"] = checks
    result["board_status"] = "passed" if len(checks) == len(artifacts) and all(
        check["status"] == "passed" for check in checks) else "failed"
    result["board_elapsed_seconds"] = time.monotonic() - started
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--assets-root", type=Path, required=True)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--phase", choices=("initial", "final"), required=True)
    parser.add_argument("--split", choices=("development", "holdout", "all"), default="all")
    parser.add_argument("--case", help="Evaluate only this case id")
    parser.add_argument("--endpoint", default="https://hf-mirror.com")
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--board-only", action="store_true")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Resume an interrupted batch without changing prior case results")
    parser.add_argument("--download-connections", type=int, default=8,
                        help="aria2c connections per asset; 0 uses a single Python stream")
    parser.add_argument("--boundary-root", type=Path,
                        help="Reviewed full-graph manifests used only in the final phase")
    args = parser.parse_args()
    catalog = json.loads(args.catalog.read_text())
    validate(catalog)
    selected = [case for case in catalog["cases"]
                if (args.split == "all" or case["split"] == args.split)
                and (args.case is None or case["id"] == args.case)]
    if not selected:
        parser.error("No cases match the requested filters")
    for case in selected:
        result_path = args.results_root / args.phase / case["id"] / "result.json"
        if args.skip_existing and result_path.exists():
            print(json.dumps({"id": case["id"], "status": "already_recorded"}), flush=True)
            continue
        result = (board_case(case, args.results_root, args.phase, args.timeout)
                  if args.board_only else
                  run_case(case, args.assets_root, args.results_root, args.phase,
                           args.endpoint, args.timeout, not args.plan_only,
                           args.download_connections, args.boundary_root))
        print(json.dumps({key: result[key] for key in
                          ("id", "status", "compiled", "elapsed_seconds")}), flush=True)


if __name__ == "__main__":
    main()
