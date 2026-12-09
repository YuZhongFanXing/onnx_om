#!/usr/bin/env python3
"""Choose verified graph strategies, then compile with an auditable fallback chain."""

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspect_onnx import validate_input_shape
from model_recognition import recognize


ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "onnx_to_om.sh"


def _inputs(model):
    initializers = {value.name for value in model.graph.initializer}
    return [value for value in model.graph.input if value.name not in initializers]


def _sample_shapes(inputs, paths):
    expected = {value.name: value for value in inputs}
    selected = None
    for path in paths:
        with np.load(path, allow_pickle=False) as archive:
            if set(archive.files) != set(expected):
                raise ValueError(f"NPZ fields differ from graph inputs: {path}")
            current = {}
            for name, value in expected.items():
                array = archive[name]
                if not value.type.HasField("tensor_type"):
                    raise ValueError(f"Non-tensor input cannot be fixed from NPZ: {name}")
                try:
                    required_dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(
                        value.type.tensor_type.elem_type))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Unsupported NPZ input dtype for {name}") from exc
                if array.dtype != required_dtype or any(size < 1 for size in array.shape):
                    raise ValueError(f"NPZ dtype or dimensions disagree with ONNX: {name}: {path}")
                current[name] = list(array.shape)
        if selected is not None and current != selected:
            raise ValueError(f"NPZ input shapes differ across samples: {path}")
        selected = current
    return selected


def _fixed_shape(inputs, samples, explicit):
    if explicit is not None:
        validate_input_shape(inputs, explicit)
        if samples is not None:
            selected = {name: tuple(int(size) for size in dims.split(","))
                        for name, dims in (part.strip().split(":", 1)
                                           for part in explicit.split(";"))}
            observed = {value.name: tuple(samples[value.name])
                        for value in inputs if samples[value.name]}
            if observed != selected:
                raise ValueError("Explicit input shape differs from supplied NPZ samples")
        return explicit
    if samples is not None:
        shape = ";".join(
            f"{value.name}:{','.join(map(str, samples[value.name]))}"
            for value in inputs if samples[value.name])
        validate_input_shape(inputs, shape)
        return shape
    validate_input_shape(inputs, "")
    return ";".join(
        f"{value.name}:{','.join(str(dim.dim_value) for dim in value.type.tensor_type.shape.dim)}"
        for value in inputs if value.type.tensor_type.shape.dim)


def _symbolic_profile(inputs, tokens, frames, image_size, audio_samples):
    token_graph = any(value.type.tensor_type.elem_type in (onnx.TensorProto.INT32,
                                                            onnx.TensorProto.INT64)
                      and len(value.type.tensor_type.shape.dim) == 2 for value in inputs)
    symbols = {}
    parts = []
    for value in inputs:
        dimensions = []
        tensor = value.type.tensor_type
        if not tensor.HasField("shape"):
            raise ValueError(f"Input has no declared rank: {value.name}")
        rank = len(tensor.shape.dim)
        waveform = (rank == 2 and tensor.elem_type in (onnx.TensorProto.FLOAT,
                                                       onnx.TensorProto.FLOAT16)
                    and value.name.lower() in {"wav", "audio", "waveform", "speech",
                                               "input_values"})
        integer_tokens = (rank == 2 and tensor.elem_type in (onnx.TensorProto.INT32,
                                                              onnx.TensorProto.INT64))
        float_features = (rank == 3 and tensor.elem_type in (onnx.TensorProto.FLOAT,
                                                             onnx.TensorProto.FLOAT16))
        image = (rank == 4 and tensor.elem_type in (onnx.TensorProto.FLOAT,
                                                    onnx.TensorProto.FLOAT16))
        static_axes = {index for index, dim in enumerate(tensor.shape.dim)
                       if dim.HasField("dim_value") and dim.dim_value > 0}
        for axis, dimension in enumerate(tensor.shape.dim):
            if dimension.HasField("dim_value") and dimension.dim_value > 0:
                dimensions.append(dimension.dim_value)
                continue
            name = dimension.dim_param.lower() if dimension.HasField("dim_param") else ""
            if "batch" in name or name in {"n", "b", "bs"} and axis == 0:
                selected = 1
            elif waveform and axis == 1 and name in {"samples", "length", "time", "t"}:
                selected = audio_samples
            elif "frame" in name:
                selected = frames
            elif name in {"mel_length", "max_duration"} and rank == 3:
                selected = frames
            elif name == "f" and rank == 3 and axis == 2 \
                    and value.name.lower() in {"mel", "mels", "mel_spec"}:
                selected = frames
            elif (any(part in name for part in ("time", "token", "sequence", "seq_len"))
                  or name in {"t", "seq", "length"}):
                selected = tokens if token_graph else frames
            elif name in {"h", "height", "image_height"} and rank >= 3:
                selected = image_size
            elif name in {"w", "width", "image_width"} and rank >= 3:
                selected = image_size
            elif rank > 1 and axis == 0:
                selected = 1
            elif rank == 1 and axis == 0 and value.name.lower().endswith(("length", "lengths")):
                selected = 1
            elif integer_tokens and axis == 1:
                selected = tokens
            elif waveform and axis == 1:
                selected = audio_samples
            elif float_features and axis in (1, 2) and 3 - axis in static_axes:
                selected = frames
            elif image and ((axis in (2, 3) and 1 in static_axes)
                            or (axis in (1, 2) and 3 in static_axes)):
                selected = image_size
            else:
                raise ValueError(f"Unrecognized symbolic input dimension: {value.name}: {name or '?'}")
            key = name or f"{value.name}[{axis}]"
            if key in symbols and symbols[key] != selected:
                raise ValueError(f"Conflicting symbolic profile: {name}")
            symbols[key] = selected
            dimensions.append(selected)
        if dimensions:
            if math.prod(dimensions) > 16_000_000:
                raise ValueError(f"Automatic profile exceeds 16M elements: {value.name}")
            parts.append(f"{value.name}:{','.join(map(str, dimensions))}")
    shape = ";".join(parts)
    validate_input_shape(inputs, shape)
    return shape, symbols


def strategies(source, model, paths, shape, tokens, frames, generate_inputs=False):
    routes = []
    rejected = []
    graph_inputs = _inputs(model)
    if len(graph_inputs) == 3 and len(model.graph.output) == 3:
        try:
            from scripts.auto_parallel_boundaries import propose

            manifest = propose(source, tokens, frames)
            routes.append({"name": "parallel_components", "scope": "components",
                           "component_count": len(manifest["components"])})
        except (ImportError, ValueError) as exc:
            rejected.append({"name": "parallel_components", "reason": str(exc)})
    if (len(paths) == 2 or generate_inputs and not paths and shape is not None) and any(
            node.op_type == "RandomNormalLike"
                               for node in model.graph.node):
        try:
            from scripts.auto_flow_step import propose

            proposal = propose(source, scope="all")
            routes.append({"name": "flow_sampler", "scope": "component",
                           "state_updates": len(proposal["state_updates"]),
                           "generated_inputs_required": not paths})
        except (ImportError, ValueError) as exc:
            rejected.append({"name": "flow_sampler", "reason": str(exc)})
    recognition = recognize(model)
    if recognition["auto_group"] and shape is not None:
        routes.append({"name": "group_auto", "scope": "group_contract",
                       "group": recognition["auto_group"]})
    if shape is not None:
        routes.append({"name": "direct", "scope": "full_onnx_graph"})
    else:
        rejected.append({"name": "direct", "reason": "Dynamic inputs need --input-shape or NPZ samples"})
    return routes, rejected


def plan(source, paths=(), explicit_shape=None, tokens=128, frames=128,
         generate_inputs=False, image_size=224, audio_samples=16000):
    source = Path(source).resolve()
    if not source.is_file() or source.suffix != ".onnx":
        raise ValueError(f"Expected an existing ONNX file: {source}")
    if len(paths) > 2:
        raise ValueError("At most two --inputs NPZ samples are supported")
    onnx.checker.check_model(str(source))
    model = onnx.load(str(source), load_external_data=False)
    inputs = _inputs(model)
    samples = _sample_shapes(inputs, paths) if paths else None
    try:
        shape = _fixed_shape(inputs, samples, explicit_shape)
        shape_error = None
        profile_source = "explicit" if explicit_shape is not None else (
            "sample_inputs" if samples is not None else "onnx_static")
        profile_assumptions = {}
    except ValueError as exc:
        if paths or explicit_shape is not None:
            raise
        shape, shape_error, profile_source, profile_assumptions = None, str(exc), None, {}
        try:
            shape, profile_assumptions = _symbolic_profile(inputs, tokens, frames,
                                                           image_size, audio_samples)
            shape_error = None
            profile_source = "symbolic_defaults"
        except ValueError as profile_exc:
            shape_error = f"{shape_error}; automatic profile: {profile_exc}"
    routes, rejected = strategies(source, model, paths, shape, tokens, frames,
                                 generate_inputs)
    if shape_error:
        rejected.append({"name": "shape_selection", "reason": shape_error})
    return {"status": "planned" if routes else "unavailable", "source": str(source),
            "input_shape": shape, "profile_source": profile_source,
            "profile_assumptions": profile_assumptions,
            "sample_inputs": [str(Path(path).resolve()) for path in paths],
            "strategies": routes, "rejected": rejected,
            "board_status": "not_run"}


def _command(route, source, output, shape, paths, tokens, frames):
    name = route["name"]
    if name == "parallel_components":
        return (["bash", str(ENTRY), "--auto-parallel-compile", str(source), "--output",
                 str(output / "parallel"), "--tokens", str(tokens), "--frames", str(frames)],
                output / "parallel/compiled", "*.om")
    if name == "flow_sampler":
        command = ["bash", str(ENTRY), "--auto-flow-compile", str(source), "--scope", "all"]
        for path in paths:
            command.extend(("--inputs", str(path)))
        return (command + ["--output", str(output / "flow")], output / "flow", "sampler.om")
    if name == "group_auto":
        return (["bash", str(ENTRY), "--compile", str(source), "--group", "auto",
                 "--input-shape", shape, "--output", str(output / "group")], output, "group.om")
    if name == "direct":
        return (["bash", str(ENTRY), str(source), str(output / "direct/model"), shape],
                output / "direct", "model.om")
    raise ValueError(f"Unknown strategy: {name}")


def _run(command, log, environment, timeout):
    def stop(process):
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    with log.open("w") as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=environment, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
        try:
            return process.wait(timeout=timeout), False
        except subprocess.TimeoutExpired:
            stop(process)
            return 124, True
        except KeyboardInterrupt:
            stop(process)
            raise


def _reduced_profiles(source, original, tokens, frames, image_size, audio_samples):
    inputs = _inputs(onnx.load(str(source), load_external_data=False))
    profiles = []
    seen = {original}
    for divisor in (2, 4, 8, 16):
        reduced_tokens = min(tokens, max(16, tokens // divisor))
        reduced_frames = min(frames, max(16, frames // divisor))
        shape, assumptions = _symbolic_profile(inputs, reduced_tokens,
                                               reduced_frames, image_size, audio_samples)
        if shape not in seen:
            profiles.append((shape, assumptions))
            seen.add(shape)
    return profiles


def compile_all(source, output, paths=(), explicit_shape=None, tokens=128, frames=128,
                timeout=900, generate_inputs=False, image_size=224,
                audio_samples=16000):
    result = plan(source, paths, explicit_shape, tokens, frames, generate_inputs,
                  image_size, audio_samples)
    source = Path(result["source"])
    paths = [Path(path) for path in result["sample_inputs"]]
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    result.update(status="running", output=str(output), attempts=[], compiled=False)
    report_path = output / "auto-report.json"
    environment = dict(os.environ)
    if len(paths) == 2:
        environment["ONNX_PARITY_INPUTS"] = ";".join(str(Path(path).resolve()) for path in paths)
    try:
        for route in result["strategies"]:
            if route.get("generated_inputs_required"):
                probe_log = output / "generated-inputs.log"
                probe_command = [sys.executable, str(ROOT / "scripts/generate_valid_inputs.py"),
                                 str(source), "--input-shape", result["input_shape"],
                                 "--output-dir", str(output / "generated-inputs")]
                probe_code, probe_timeout = _run(probe_command, probe_log, environment,
                                                 min(timeout, 120))
                if probe_code:
                    result["attempts"].append({"strategy": route["name"],
                                               "scope": route["scope"],
                                               "status": "probe_timeout" if probe_timeout
                                               else "probe_failed", "log": str(probe_log),
                                               "returncode": probe_code})
                    report_path.write_text(json.dumps(result, indent=2) + "\n")
                    continue
                paths = [output / "generated-inputs" / f"probe-{index}.npz"
                         for index in (1, 2)]
                _sample_shapes(_inputs(onnx.load(str(source), load_external_data=False)),
                               paths)
                result["sample_inputs"] = [str(path) for path in paths]
                environment["ONNX_PARITY_INPUTS"] = ";".join(str(path) for path in paths)
            profiles = [(result["input_shape"], result.get("profile_assumptions", {}))]
            if result.get("profile_source") == "symbolic_defaults" and not paths:
                profiles += _reduced_profiles(source, result["input_shape"], tokens,
                                              frames, image_size, audio_samples)
            retry_block_limit = False
            for index, (shape, assumptions) in enumerate(profiles):
                if index and not retry_block_limit:
                    break
                target = output if index == 0 else output / f"{route['name']}-profile-{index}"
                if index:
                    target.mkdir()
                command, artifact_dir, pattern = _command(route, source, target, shape,
                                                          paths, tokens, frames)
                suffix = f"-profile-{index}" if index else ""
                log = output / f"{route['name']}{suffix}.log"
                attempt = {"strategy": route["name"], "scope": route["scope"],
                           "input_shape": shape, "command": command, "log": str(log),
                           "status": "running"}
                result["attempts"].append(attempt)
                report_path.write_text(json.dumps(result, indent=2) + "\n")
                started = time.monotonic()
                code, timed_out = _run(command, log, environment, timeout)
                artifacts = sorted(path for path in artifact_dir.glob(pattern)
                                   if path.is_file() and path.stat().st_size > 0)
                attempt.update(returncode=code, elapsed_seconds=time.monotonic() - started,
                               status="timeout" if timed_out else
                               "compiled" if code == 0 and artifacts else "failed")
                log_text = log.read_text(errors="replace")
                missing_library = (code == 127 and
                                   "error while loading shared libraries" in log_text)
                invalid_python_config = (code != 0 and
                                         "when executing the cmd python3-config --prefix"
                                         in log_text)
                if missing_library or invalid_python_config:
                    attempt["status"] = "environment_failed"
                    result.update(status="environment_failed",
                                  next_step=("Use a CANN-compatible ONNX_PYTHON interpreter "
                                             "whose python3-config works in PATH"
                                             if invalid_python_config else
                                             "Load the CANN environment and add the toolkit "
                                             "x86_64-linux/devlib directory to LD_LIBRARY_PATH"))
                    break
                if attempt["status"] == "compiled":
                    if index:
                        result["initial_input_shape"] = result["input_shape"]
                    result.update(status="compiled", compiled=True,
                                  selected_strategy=route["name"], scope=route["scope"],
                                  input_shape=shape, profile_assumptions=assumptions,
                                  oms=[{"path": str(path), "bytes": path.stat().st_size}
                                       for path in artifacts])
                    break
                retry_block_limit = (attempt["status"] == "failed"
                                     and "block_numer" in log_text and "32767" in log_text)
                report_path.write_text(json.dumps(result, indent=2) + "\n")
            if result["status"] in {"compiled", "environment_failed"}:
                break
        else:
            result["status"] = "failed" if result["strategies"] else "unavailable"
    except BaseException as exc:
        result.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                      error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "compile"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--inputs", action="append", type=Path, default=[])
    parser.add_argument("--input-shape")
    parser.add_argument("--generate-inputs", action="store_true",
                        help="Validate two generated CPU probes for an eligible flow graph")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--audio-samples", type=int, default=16000)
    parser.add_argument("--timeout", type=int, default=900,
                        help="Maximum seconds per compilation strategy")
    args = parser.parse_args()
    if min(args.tokens, args.frames, args.image_size, args.audio_samples,
           args.timeout) < 1:
        parser.error("Profile dimensions and timeout must be positive")
    if args.generate_inputs and args.inputs:
        parser.error("--generate-inputs and --inputs are mutually exclusive")
    if args.mode == "compile" and args.output is None:
        parser.error("Compilation requires --output")
    result = (plan(args.source, args.inputs, args.input_shape, args.tokens, args.frames,
                   args.generate_inputs, args.image_size, args.audio_samples)
              if args.mode == "plan" else
              compile_all(args.source, args.output, args.inputs, args.input_shape,
                          args.tokens, args.frames, args.timeout, args.generate_inputs,
                          args.image_size, args.audio_samples))
    print(json.dumps(result, indent=2))
    return 0 if args.mode == "plan" or result["compiled"] else 1


if __name__ == "__main__":
    sys.exit(main())
