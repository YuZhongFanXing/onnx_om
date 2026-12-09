#!/usr/bin/env python3
"""Compile with ATC, using verified generic rewrites for known graph failures.

Transformation sources and limitations are documented in README.md.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from compiler_options import fusion_file
from graph_preparation import source_assets


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class SkipTransform(Exception):
    pass


class CompilerEnvironmentFailure(Exception):
    pass


def transform(source, destination, shape, kind, target_opset):
    # Lazy imports: a successful original compilation never loads onnxsim/ORT.
    import onnx

    model = onnx.load(str(source))
    initializer_names = {item.name for item in model.graph.initializer}

    def interface(graph):
        return (
            [(x.name, x.type.tensor_type.elem_type) for x in graph.input
             if x.name not in initializer_names],
            [(x.name, x.type.tensor_type.elem_type) for x in graph.output],
        )

    original_interface = interface(model.graph)
    versions = {"onnx": onnx.__version__}
    if kind == "msit-empty-slice":
        msit = shutil.which("msit")
        if not msit:
            raise SkipTransform("msit is not installed; KnowledgeEmptySliceFix unavailable")
        if not any(node.op_type == "Slice" for node in model.graph.node):
            raise SkipTransform("No Slice node for KnowledgeEmptySliceFix")
        command = [msit, "debug", "surgeon", "optimize", "--input", str(source),
                   "--output-file", str(destination), "--knowledges", "KnowledgeEmptySliceFix"]
        print(shlex.join(command), flush=True)
        result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, errors="replace")
        print(result.stdout, end="", flush=True)
        if result.returncode or not destination.is_file():
            raise RuntimeError(f"msit surgeon failed (exit {result.returncode}); command: {shlex.join(command)}")
        candidate = onnx.load(str(destination))
        if candidate.graph.SerializeToString() == model.graph.SerializeToString():
            raise SkipTransform("KnowledgeEmptySliceFix found no matching graph pattern")
        if interface(candidate.graph) != original_interface:
            raise RuntimeError("MSIT changed input/output names or types; candidate rejected")
        onnx.checker.check_model(str(destination))
        return versions
    if kind == "inline-functions":
        if not model.functions:
            raise SkipTransform("No model-local ONNX functions to inline")
        from onnx import inliner

        model = inliner.inline_local_functions(model)
        if model.functions:
            raise RuntimeError("ONNX inliner left unresolved model-local functions")
    elif kind == "simplify":
        # onnxsim 0.4.36 attempts a pip install on import if ORT is absent.
        # Detect dependencies first so a conversion never installs packages.
        for module in ("onnxruntime", "onnxsim"):
            if importlib.util.find_spec(module) is None:
                raise RuntimeError(f"Missing {module}; install requirements.txt to enable simplification")
        import onnxruntime
        import onnxsim

        shapes = {}
        if shape:
            for part in shape.split(";"):
                name, sizes = part.strip().split(":", 1)
                shapes[name] = [int(x) for x in sizes.split(",")]
        # check_n=0 is intentional: this workflow accepts compilation only.
        # Random integers are not valid language IDs/lengths for all ASR graphs.
        model, checked = onnxsim.simplify(
            model, overwrite_input_shapes=shapes or None, check_n=0
        )
        if not checked:
            raise RuntimeError("ONNX Simplifier reported a failed check")
        versions.update(onnxsim=onnxsim.__version__, onnxruntime=onnxruntime.__version__)
    elif kind == "infer-shapes":
        before = len(model.graph.value_info)
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        if len(model.graph.value_info) == before:
            raise RuntimeError("ONNX shape inference added no intermediate shapes")
    elif kind == "opset":
        from onnx import version_converter

        current = next(item.version for item in model.opset_import if item.domain in ("", "ai.onnx"))
        if target_opset >= current:
            raise ValueError(f"FALLBACK_OPSET must be lower than the model opset {current}")
        model = version_converter.convert_version(model, target_opset)
    else:
        raise ValueError(f"Unknown transform: {kind}")
    if interface(model.graph) != original_interface:
        raise RuntimeError("Transformation changed input/output names or types; candidate rejected")
    # Keep large tensors beside the candidate instead of exceeding protobuf's limit.
    onnx.save_model(model, str(destination), save_as_external_data=True,
                    all_tensors_to_one_file=True, location="weights.bin", size_threshold=1024)
    onnx.checker.check_model(str(destination))
    return versions


UNSUPPORTED_PATTERNS = (
    re.compile(r"Check op\[(?P<name>[^\]]+)\]'s type\[(?P<type>[^\]]+)\] failed, it is not supported", re.I),
    re.compile(r"IR for Op\s*\[(?P<name>[^,\]]+),\s*optype\s*\[(?P<type>[^\]]+)\]", re.I),
    re.compile(r"(?:unsupported|not supported|not registered)\s+(?:onnx\s+)?op(?:erator)?(?:\s+type)?\s*[:=]?\s*['\[]?(?P<type>[A-Za-z_][\w.]*)", re.I),
)


def unsupported_operators(log_path):
    found = []
    with log_path.open(errors="replace") as stream:
        for line in stream:
            for pattern in UNSUPPORTED_PATTERNS:
                match = pattern.search(line)
                if match:
                    item = {key: value for key, value in match.groupdict().items() if value}
                    if item not in found:
                        found.append(item)
                    break
    return found


def has_nondeterminism(graph):
    import onnx

    unsafe = {"Dropout", "Loop", "Scan", "Multinomial", "Bernoulli"}
    for node in graph.node:
        if node.op_type.startswith("Random") or node.op_type in unsafe:
            return True
        for attribute in node.attribute:
            if attribute.type == onnx.AttributeProto.GRAPH and has_nondeterminism(attribute.g):
                return True
            if attribute.type == onnx.AttributeProto.GRAPHS and any(
                    has_nondeterminism(branch) for branch in attribute.graphs):
                return True
    return False


def validate_host_libraries(host_os, host_cpu):
    """Catch missing target runtime libraries before a costly ATC compile."""
    if bool(host_os) != bool(host_cpu):
        raise ValueError("ATC_HOST_ENV_OS and ATC_HOST_ENV_CPU must be set together")
    if not host_os:
        return
    if host_os not in {"linux", "minios"} or host_cpu not in {"aarch64", "x86_64"}:
        raise ValueError("Unsupported ATC host environment; expected linux/minios and aarch64/x86_64")
    opp = os.environ.get("ASCEND_OPP_PATH")
    if not opp:
        atc = shutil.which("atc")
        if atc and "ascend-toolkit" in Path(atc).parts:
            opp = str(Path(atc).parent.parent / "opp")
    if not opp:
        return  # A custom ATC may provide its runtime libraries elsewhere.
    base = Path(opp) / "built-in"
    required = (
        base / "op_proto/lib" / host_os / host_cpu / "libopsproto_rt.so",
        base / "op_impl/ai_core/tbe/op_tiling/lib" / host_os / host_cpu / "libopmaster_rt.so",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError("Missing ATC target host libraries: " + ", ".join(missing))


class Compiler:
    def __init__(self, args):
        self.args = args
        self.prepared = {}
        self.work = Path(str(args.output) + ".work")
        self.report_path = Path(str(args.output) + ".report.json")
        self.final_om = Path(str(args.output) + ".om")
        for path in (self.work, self.report_path, self.final_om):
            if path.exists():
                raise FileExistsError(f"Output already exists: {path}; choose another prefix")
        self.work.mkdir(parents=True)
        import onnx

        assets = source_assets(args.model, onnx.load(str(args.model), load_external_data=False))
        self.report = {"source": str(args.model), "source_sha256": sha256(args.model),
                       "source_assets": assets,
                       "soc_version": args.soc,
                       "input_shape": args.shape, "status": "running", "attempts": [],
                       "auto_fallback": args.auto_fallback,
                       "msit_empty_slice_requested": args.msit_empty_slice,
                       "numerical_equivalence_checked": False}
        if args.initial_fusion:
            original = args.initial_fusion
            directory = self.work / "compiler-config"
            directory.mkdir()
            snapshot = directory / "initial-fusion.json"
            snapshot.write_bytes(original.read_bytes())
            self.report["initial_fusion_config"] = {
                "source": str(original), "path": str(snapshot), "sha256": sha256(snapshot),
            }
            args.initial_fusion = snapshot
        self.save()
        print("Validation scope: compilation only; numerical equivalence not checked.", flush=True)

    def save(self):
        self.report_path.write_text(json.dumps(self.report, indent=2, ensure_ascii=False) + "\n")

    def compile(self, name, model, fusion=None):
        fusion = fusion or self.args.initial_fusion
        directory = self.work / name
        directory.mkdir(exist_ok=True)
        prefix = (directory / "model").resolve()
        artifact = Path(str(prefix) + ".om")
        command = ["atc", "--framework=5", f"--model={Path(model).resolve()}", f"--output={prefix}",
                   f"--soc_version={self.args.soc}"]
        host_os = os.environ.get("ATC_HOST_ENV_OS")
        host_cpu = os.environ.get("ATC_HOST_ENV_CPU")
        validate_host_libraries(host_os, host_cpu)
        if host_os:
            command.extend((f"--host_env_os={host_os}", f"--host_env_cpu={host_cpu}"))
            self.report["host_environment"] = {"os": host_os, "cpu": host_cpu}
        if self.args.shape:
            command.append(f"--input_shape={self.args.shape}")
        if self.args.input_format:
            command.append(f"--input_format={self.args.input_format}")
        if os.environ.get("ATC_PRECISION_MODE"):
            command.append(f"--precision_mode={os.environ['ATC_PRECISION_MODE']}")
        if os.environ.get("ATC_LOG_LEVEL"):
            command.append(f"--log={os.environ['ATC_LOG_LEVEL']}")
        if fusion:
            command.append(f"--fusion_switch_file={fusion}")
        entry = {"stage": name, "model": str(model), "command": command,
                 "log": str(directory / "atc.log"), "status": "running"}
        if fusion:
            entry["fusion_config_sha256"] = sha256(fusion)
        self.report["attempts"].append(entry)
        self.save()
        print(f"\n[{name}] {shlex.join(command)}", flush=True)
        with open(directory / "atc.log", "w") as log:
            with subprocess.Popen(command, cwd=directory.resolve(), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors="replace", bufsize=1) as process:
                try:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                        log.flush()
                    code = process.wait()
                except BaseException:
                    process.terminate()
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                    raise
        if code == 0 and host_os:
            hosted = Path(f"{prefix}_{host_os}_{host_cpu}.om")
            if hosted.is_file() and hosted.stat().st_size > 0:
                artifact = hosted
        success = code == 0 and artifact.is_file() and artifact.stat().st_size > 0
        entry.update(returncode=code, status="success" if success else "failed")
        if success:
            entry["atc_artifact"] = str(artifact)
        if not success:
            entry["unsupported_operators"] = unsupported_operators(directory / "atc.log")
            if code == 127 and "error while loading shared libraries" in (
                    directory / "atc.log").read_text(errors="replace"):
                self.report["status"] = "environment_failed"
                self.report["environment_failure"] = entry["log"]
                self.report["next_step"] = (
                    "ATC cannot load a shared library. Load the CANN environment and add "
                    "$ASCEND_TOOLKIT_HOME/x86_64-linux/devlib to LD_LIBRARY_PATH before retrying."
                )
                self.save()
                raise CompilerEnvironmentFailure(self.report["next_step"])
        if code == 0 and not success:
            print(f"[{name}] ATC output is missing or empty: {artifact}", flush=True)
            entry["error"] = "ATC returned zero but OM is missing or empty"
        self.save()
        if success:
            created = False
            try:
                with artifact.open("rb") as source, self.final_om.open("xb") as target:
                    created = True
                    shutil.copyfileobj(source, target)
            except BaseException:
                if created:
                    self.final_om.unlink(missing_ok=True)
                raise
            self.report.update(status="success", successful_stage=name, output=str(self.final_om),
                               output_sha256=sha256(self.final_om))
            self.save()
            print(f"Created {self.final_om}; successful stage: {name}", flush=True)
            return 0
        print(f"[{name}] ATC failed (exit {code}); candidate not published", flush=True)
        return code if code > 0 else 1

    def prepare(self, kind):
        if kind in self.prepared:
            return self.prepared[kind]
        destination = self.work / ("prepare-" + kind)
        destination.mkdir()
        candidate = destination / "candidate.onnx"
        entry = {"stage": "prepare-" + kind, "status": "running"}
        self.report["attempts"].append(entry)
        self.save()
        tool = "Ascend msit" if kind == "msit-empty-slice" else "upstream ONNX tools"
        print(f"\nFallback: {kind} using {tool}", flush=True)
        try:
            worker_python = (os.environ.get("ONNX_RUNTIME_PYTHON", sys.executable)
                             if kind == "simplify" else sys.executable)
            command = [worker_python, "-u", str(Path(__file__).resolve()),
                       str(self.args.model), str(candidate), "--prepare", kind,
                       "--shape", self.args.shape, "--target-opset", str(self.args.opset)]
            # Isolate native graph tools: a worker crash must not publish a model
            # or prevent another explicitly configured retry.
            result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, errors="replace")
            (destination / "transform.log").write_text(result.stdout)
            print(result.stdout, end="", flush=True)
            entry.update(command=command, returncode=result.returncode,
                         log=str(destination / "transform.log"))
            if result.returncode == 3:
                entry.update(status="skipped", reason=result.stdout.strip())
                self.save()
                self.prepared[kind] = None
                return None
            if result.returncode != 0:
                raise RuntimeError(f"{kind} worker failed (exit {result.returncode}); see {destination / 'transform.log'}")
            versions = json.loads((destination / "versions.json").read_text())
            entry.update(status="success", candidate=str(candidate), versions=versions,
                         onnx_sha256=sha256(candidate))
            weights = destination / "weights.bin"
            if weights.exists():
                entry["weights_sha256"] = sha256(weights)
        except Exception as exc:
            entry.update(status="failed", error=str(exc))
            print(f"[{entry['stage']}] {type(exc).__name__}: {exc}", flush=True)
            self.save()
            self.prepared[kind] = None
            return None
        self.save()
        self.prepared[kind] = candidate
        return candidate

    def cpu_parity(self, candidate, directory):
        runtime_python = os.environ.get("ONNX_RUNTIME_PYTHON", sys.executable)
        command = [runtime_python, str(Path(__file__).parent / "scripts/check_rewrite_parity.py"),
                   str(self.args.model), str(candidate), "--input-shape", self.args.shape]
        for path in filter(None, os.environ.get("ONNX_PARITY_INPUTS", "").split(";")):
            command.extend(("--probe-input", path))
        checked = subprocess.run(command, capture_output=True, text=True,
                                 timeout=180, check=False)
        log = directory / "parity.log"
        log.write_text(checked.stdout + checked.stderr)
        if checked.returncode:
            raise RuntimeError(f"CPU parity failed (exit {checked.returncode}): {log}")
        parity = json.loads(checked.stdout)
        if parity["status"] != "passed":
            raise RuntimeError(f"CPU parity failed: {log}")
        return {"command": command, "log": str(log), "result": parity}

    def preferred_control_flow(self):
        import onnx

        model = onnx.load(str(self.args.model), load_external_data=False)
        if (not any(node.op_type == "If" for node in model.graph.node)
                or has_nondeterminism(model.graph)):
            return None
        candidate = self.prepare("simplify")
        if candidate is None:
            return None
        entry = {"status": "checking", "candidate": str(candidate)}
        self.report["preferred_control_flow"] = entry
        self.save()
        try:
            entry["cpu_parity"] = self.cpu_parity(candidate, self.work / "prepare-simplify")
            entry["status"] = "passed"
            self.save()
            return candidate
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            self.save()
            return None

    def retry_static_slice(self, source, failed_stage):
        log = self.work / failed_stage / "atc.log"
        content = log.read_text(errors="replace") if log.is_file() else ""
        if "strided_slice_strides_larger_than_one.py" not in content or "src tensor overflow" not in content:
            return None
        import onnx

        original = onnx.load(str(self.args.model), load_external_data=False)
        if has_nondeterminism(original.graph):
            self.report["static_slice_retry"] = {
                "status": "skipped", "reason": "CPU parity requires deterministic graph outputs"}
            self.save()
            return None
        directory = self.work / "prepare-static-slice"
        directory.mkdir(exist_ok=True)
        candidate = directory / "candidate.onnx"
        entry = {"stage": "prepare-static-slice", "status": "running",
                 "source": str(source), "trigger": str(log)}
        self.report["attempts"].append(entry)
        self.save()
        try:
            from scripts.lower_static_strided_slice import lower_all

            entry["rewrite"] = lower_all(source, candidate)
            entry["cpu_parity"] = self.cpu_parity(candidate, directory)
            entry.update(status="success", candidate=str(candidate),
                         onnx_sha256=sha256(candidate))
            self.save()
            return candidate
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            self.save()
            return None

    def retry_convtranspose(self):
        from scripts.retry_convtranspose import matches_failure

        original_log = self.work / "00-original/atc.log"
        if not matches_failure(original_log):
            return None
        import onnx

        model = onnx.load(str(self.args.model), load_external_data=False)
        unseedable = {"Dropout", "If", "Loop", "Scan", "Multinomial", "Bernoulli"}
        random_ops = {"RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike"}
        random_nodes = [node for node in model.graph.node if node.op_type in random_ops]
        if (any(node.op_type in unseedable or
                (node.op_type.startswith("Random") and node.op_type not in random_ops)
                for node in model.graph.node)
                or (random_nodes and not os.environ.get("ONNX_PARITY_INPUTS"))):
            self.report["convtranspose_retry"] = {
                "status": "skipped", "reason": "CPU parity requires supported random nodes and two valid ONNX_PARITY_INPUTS NPZ files"}
            self.save()
            return None
        directory = self.work / "prepare-convtranspose"
        directory.mkdir()
        candidate = directory / "candidate.onnx"
        entry = {"stage": "prepare-convtranspose", "status": "running"}
        self.report["attempts"].append(entry)
        self.save()
        try:
            from scripts.rewrite_strided_convtranspose import rewrite_all

            entry["rewrite"] = rewrite_all(self.args.model, candidate)
            parity = self.cpu_parity(candidate, directory)
            entry.update(status="success", candidate=str(candidate),
                         cpu_parity=parity["result"], parity_command=parity["command"],
                         parity_log=parity["log"])
            self.save()
            return candidate
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            entry.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            self.save()
            return None

    def run(self):
        preferred = self.preferred_control_flow() if self.args.auto_fallback else None
        if preferred is not None:
            if self.compile("00-prepared-if", preferred) == 0:
                self.report["numerical_equivalence_checked"] = True
                self.report["numerical_equivalence_scope"] = "source_and_prepared_onnx_cpu"
                self.save()
                return 0
            sliced = self.retry_static_slice(preferred, "00-prepared-if")
            if sliced and self.compile("00a-static-slice", sliced) == 0:
                self.report["numerical_equivalence_checked"] = True
                self.report["numerical_equivalence_scope"] = "source_and_rewritten_onnx_cpu"
                self.save()
                return 0
        first_failure = self.compile("00-original", self.args.model)
        if first_failure == 0:
            return 0
        latest = self.args.model
        if self.args.auto_fallback:
            candidate = self.retry_convtranspose()
            if candidate:
                if self.compile("00b-convtranspose", candidate) == 0:
                    self.report["numerical_equivalence_checked"] = True
                    self.report["numerical_equivalence_scope"] = "source_and_rewritten_onnx_cpu"
                    self.save()
                    return 0
            candidate = self.prepare("inline-functions")
            if candidate:
                latest = candidate
                if self.compile("00a-inlined", candidate) == 0:
                    return 0
            candidate = self.prepare("simplify")
            parity_failed = self.report.get("preferred_control_flow", {}).get("status") == "failed"
            if candidate and not parity_failed:
                latest = candidate
                if candidate != preferred and self.compile("01-simplified", candidate) == 0:
                    return 0
                sliced = (self.retry_static_slice(candidate, "01-simplified")
                          if candidate != preferred else None)
                if sliced and self.compile("01b-static-slice", sliced) == 0:
                    self.report["numerical_equivalence_checked"] = True
                    self.report["numerical_equivalence_scope"] = "source_and_rewritten_onnx_cpu"
                    self.save()
                    return 0
            if self.args.msit_empty_slice:
                candidate = self.prepare("msit-empty-slice")
                if candidate:
                    latest = candidate
                    if self.compile("01a-msit-empty-slice", candidate) == 0:
                        return 0
            candidate = self.prepare("infer-shapes")
            if candidate:
                latest = candidate
                if self.compile("02-inferred", candidate) == 0:
                    return 0
            if self.args.opset:
                candidate = self.prepare("opset")
                if candidate:
                    latest = candidate
                    if self.compile("03-opset", candidate) == 0:
                        return 0
            if self.args.fusion:
                if self.compile("04-fusion", latest, self.args.fusion) == 0:
                    return 0
        self.report["status"] = "failed"
        unsupported = []
        for attempt in self.report["attempts"]:
            for item in attempt.get("unsupported_operators", []):
                if item not in unsupported:
                    unsupported.append(item)
        if unsupported:
            self.report["unsupported_operators"] = unsupported
            self.report["next_step"] = (
                "ATC still rejects these operators after available retries. Check the CANN 8.0.0 "
                "operator specification and ONNX plugin load errors in the attempt logs. "
                "An unsupported primitive may require a validated model-specific export, "
                "equivalent graph rewrite, or a CANN custom operator."
            )
        self.save()
        print(f"Compilation failed. No final OM published. Report: {self.report_path}", flush=True)
        return first_failure


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--shape", default="")
    parser.add_argument("--soc", default="Ascend310B1")
    parser.add_argument("--input-format", default="")
    parser.add_argument("--prepare", choices=["inline-functions", "msit-empty-slice", "simplify", "infer-shapes", "opset"], help=argparse.SUPPRESS)
    parser.add_argument("--target-opset", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.model = args.model.resolve()
    args.output = args.output.resolve()
    if args.prepare:
        try:
            versions = transform(args.model, args.output, args.shape, args.prepare, args.target_opset)
            (args.output.parent / "versions.json").write_text(json.dumps(versions))
            return 0
        except SkipTransform as exc:
            print(str(exc))
            return 3
        except Exception as exc:
            print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
    args.auto_fallback = os.environ.get("AUTO_FALLBACK", "1") != "0"
    args.msit_empty_slice = os.environ.get("FALLBACK_MSIT_EMPTY_SLICE", "0") == "1"
    try:
        args.opset = int(os.environ.get("FALLBACK_OPSET", "0"))
    except ValueError:
        parser.error("FALLBACK_OPSET must be an integer")
    try:
        args.initial_fusion = fusion_file(
            os.environ.get("ATC_FUSION_SWITCH_FILE"), "ATC_FUSION_SWITCH_FILE"
        )
        args.fusion = fusion_file(
            os.environ.get("FALLBACK_FUSION_SWITCH_FILE"), "FALLBACK_FUSION_SWITCH_FILE"
        )
    except ValueError as exc:
        parser.error(str(exc))
    if args.opset < 0:
        parser.error("FALLBACK_OPSET must be a positive integer, or 0 to disable")
    compiler = Compiler(args)
    try:
        return compiler.run()
    except CompilerEnvironmentFailure as exc:
        print(f"Compilation stopped: {exc}", file=sys.stderr)
        return 127
    except (Exception, KeyboardInterrupt) as exc:
        compiler.report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        compiler.save()
        print(f"Compilation stopped: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 130 if isinstance(exc, KeyboardInterrupt) else 1


if __name__ == "__main__":
    sys.exit(main())
