#!/usr/bin/env python3
"""Recover a recorded Matcha component using existing local preparation scripts."""

import argparse
import importlib.util
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from graph_preparation import sha256


def run(command, output, name):
    """Run a preparation stage and retain its diagnostic output."""
    print(name, flush=True)
    environment = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    with (output / f"{name}.log").open("w") as log:
        log.write(shlex.join(command) + "\n")
        log.flush()
        subprocess.run(command, env=environment, stdout=log, stderr=subprocess.STDOUT, check=True)


def recover(args):
    """Reproduce recorded intermediate graphs without compiling or replacing assets."""
    text = args.history_log.read_text()
    history = json.loads(text[text.index("{") :])
    if sha256(args.source) != history["original_sha256"]:
        raise ValueError("Source ONNX does not match the selected historical build")
    legacy = args.legacy_root.resolve()
    files = [
        legacy / "prepare_matcha_npu.py",
        *(
            legacy / "npu" / name
            for name in (
                "export_matcha_split.py",
                "export_matcha_bucket.py",
                "optimize_matcha_bucket.py",
                "prepare_matcha_split.py",
                "export_bilingual_precision.py",
                "bilingual_paths.py",
                "bilingual_fusion_switch.json",
            )
        ),
    ]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    reference = args.reference_runtime.resolve()
    precision_source = args.history_log.parent / "precision_layout.json"
    protected = {
        str(path): sha256(path)
        for path in (
            args.source,
            args.history_log,
            precision_source,
            *files,
            reference / "prefix_cpu.onnx",
            reference / "constants.npz",
            reference / "estimator_bucket_1024.om",
            reference / "vocos_16k_256.om",
        )
    }
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "status": "recovering",
        "source": str(args.source.resolve()),
        "protected_assets": protected,
        "real_atc": False,
        "historical_hashes": {},
        "optimization_python": str(args.optimization_python.absolute()),
    }
    try:
        adapted = output / "acoustic-conv.onnx"
        run(
            [sys.executable, str(files[0]), str(args.source.resolve()), str(adapted)],
            output,
            "rewrite",
        )
        if sha256(adapted) != history["source_sha256"]:
            raise ValueError("Rewritten graph differs from the historical source")
        report["historical_hashes"][adapted.name] = sha256(adapted)
        for frames in (None, 96):
            command = [
                sys.executable,
                str(legacy / "npu/export_matcha_split.py"),
                "--source",
                str(adapted),
                "--output-dir",
                str(output),
            ]
            if frames is not None:
                command += ["--frames", str(frames)]
            run(command, output, "prefix" if frames is None else "estimator")
        dynamic = onnx.load(output / "estimator_96.onnx")
        for value in [*dynamic.graph.input, *dynamic.graph.output]:
            if value.name != "time_embedding":
                value.type.tensor_type.shape.dim[2].dim_param = "T"
        onnx.checker.check_model(dynamic)
        onnx.save(dynamic, output / "estimator_dynamic_cpu.onnx")
        bucket = [
            sys.executable,
            str(legacy / "npu/export_matcha_bucket.py"),
            "--frames",
            "1024",
            "--model-dir",
            str(output),
        ]
        run(bucket, output, "bucket")
        for name in (
            "prefix_cpu.onnx",
            "estimator_96.onnx",
            "estimator_dynamic_cpu.onnx",
            "estimator_bucket_1024.onnx",
        ):
            digest = sha256(output / name)
            if digest != history["files"][name]:
                raise ValueError(f"Recovered graph differs from the historical file: {name}")
            report["historical_hashes"][name] = digest
        if sha256(reference / "constants.npz") != history["files"]["constants.npz"]:
            raise ValueError("Reference constants do not match the historical build")
        with np.load(output / "constants.npz") as new, np.load(reference / "constants.npz") as old:
            if set(new.files) != set(old.files):
                raise ValueError("Recovered constants have different names")
            for name in old.files:
                np.testing.assert_array_equal(new[name], old[name])
        report["constant_arrays_exact"] = True
        run(
            [
                str(args.optimization_python.absolute()),
                str(legacy / "npu/optimize_matcha_bucket.py"),
                "--frames",
                "1024",
                "--model-dir",
                str(output),
            ],
            output,
            "optimize",
        )
        run([*bucket, "--clean-optimized"], output, "clean")
        # The reviewed legacy exporter exposes destinations as module globals.
        # Bind them before main() so its setup cannot touch the original experiment.
        module_path = legacy / "npu/export_bilingual_precision.py"
        spec = importlib.util.spec_from_file_location("reference_precision", module_path)
        module = importlib.util.module_from_spec(spec)
        sys.path.insert(0, str(legacy / "npu"))
        try:
            spec.loader.exec_module(module)
            module.MODELS, module.OUT, module.setup = output, output, lambda: None
            module.main()
        finally:
            sys.path.pop(0)
        if json.loads((output / "precision_layout.json").read_text()) != json.loads(
            precision_source.read_text()
        ):
            raise ValueError(
                "Mixed precision layout differs from history; check the optimization Python/ORT"
            )
        report["historical_precision_layout_exact"] = True
        fusion = output / "fusion-switches.json"
        fusion.write_bytes((legacy / "npu/bilingual_fusion_switch.json").read_bytes())
        report.update(
            status="recovered",
            mixed_model=str(output / "estimator_bucket_1024_mixed.onnx"),
            precision_mode="must_keep_origin_dtype",
            fusion_switch_file=str(fusion),
            recovered_assets={
                p.name: sha256(p)
                for p in output.iterdir()
                if p.suffix in {".onnx", ".npz", ".json"}
            },
        )
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            for path, digest in protected.items():
                if sha256(path) != digest:
                    raise ValueError(f"Protected source changed: {path}")
        except BaseException as exc:
            report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            (output / "recovery.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    """Recover a known local case using explicit sources and a new destination."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--legacy-root", required=True, type=Path)
    parser.add_argument("--history-log", required=True, type=Path)
    parser.add_argument("--reference-runtime", required=True, type=Path)
    parser.add_argument("--optimization-python", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    recover(parser.parse_args())


if __name__ == "__main__":
    main()
