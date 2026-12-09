#!/usr/bin/env python3
"""Run fixed ONNX CPU cases through an Ascend OM and record numerical differences."""

import argparse
import hashlib
import json
import time
import traceback
from pathlib import Path

import acl
import numpy as np


DTYPES = {0: np.float32, 1: np.float16}


def check(code, operation):
    if code:
        raise RuntimeError(f"{operation}: ACL error {code}: {acl.get_recent_err_msg()}")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe(desc, is_input):
    section = acl.mdl
    count = (section.get_num_inputs if is_input else section.get_num_outputs)(desc)
    get_dims = section.get_input_dims if is_input else section.get_output_dims
    get_name = section.get_input_name_by_index if is_input else section.get_output_name_by_index
    get_type = section.get_input_data_type if is_input else section.get_output_data_type
    get_size = section.get_input_size_by_index if is_input else section.get_output_size_by_index
    rows = []
    for index in range(count):
        dims, code = get_dims(desc, index)
        check(code, "get tensor dimensions")
        rows.append({"index": index, "name": get_name(desc, index),
                     "shape": dims["dims"], "acl_dtype": get_type(desc, index),
                     "bytes": get_size(desc, index)})
    return rows


def case_name(acl_name):
    if ":" not in acl_name:
        return acl_name
    head, tail = acl_name.rsplit(":", 1)
    return head if tail.isdecimal() else tail


def run(model_path, cases, output_dir, max_abs, max_relative_rmse):
    output_dir = output_dir.resolve()
    result_path = output_dir / "result.json"
    if result_path.exists():
        raise FileExistsError(f"Result already exists: {result_path}")
    report = {
        "status": "starting", "model": str(model_path),
        "om_sha256": sha256(model_path), "om_bytes": model_path.stat().st_size,
        "limits": {"max_abs": max_abs, "max_relative_rmse": max_relative_rmse},
        "case_files": [{"path": str(path), "sha256": sha256(path)} for path in cases],
        "cases": [],
    }
    initialized = False
    context = model_id = desc = None
    datasets, buffers, allocations = [], [], []
    try:
        check(acl.init(), "acl.init")
        initialized = True
        check(acl.rt.set_device(0), "set_device")
        context, code = acl.rt.create_context(0)
        check(code, "create_context")
        started = time.perf_counter()
        model_id, code = acl.mdl.load_from_file(str(model_path))
        check(code, "load_from_file")
        report["load_seconds"] = time.perf_counter() - started
        desc = acl.mdl.create_desc()
        check(acl.mdl.get_desc(desc, model_id), "get_desc")
        inputs, outputs = describe(desc, True), describe(desc, False)
        report["inputs"], report["outputs"] = inputs, outputs
        if not inputs or len(outputs) != 1:
            raise ValueError("Runner requires at least one input and exactly one output")
        if any(row["acl_dtype"] not in DTYPES for row in (*inputs, *outputs)):
            raise ValueError("Runner supports FP32 and FP16 tensors only")
        names = [case_name(row["name"]) for row in inputs]
        output_name = case_name(outputs[0]["name"])
        if len(set(names)) != len(names) or output_name in names:
            raise ValueError("OM tensor names are ambiguous after removing port suffixes")

        def dataset(rows):
            created = acl.mdl.create_dataset()
            datasets.append(created)
            pointers = []
            for row in rows:
                pointer, code = acl.rt.malloc(row["bytes"], 0)
                check(code, "malloc")
                allocations.append(pointer)
                buffer = acl.create_data_buffer(pointer, row["bytes"])
                buffers.append(buffer)
                _, code = acl.mdl.add_dataset_buffer(created, buffer)
                check(code, "add_dataset_buffer")
                pointers.append(pointer)
            return created, pointers

        input_dataset, input_pointers = dataset(inputs)
        output_dataset, output_pointers = dataset(outputs)
        for case_path in cases:
            with np.load(case_path) as case:
                expected_keys = set(names) | {output_name}
                if set(case.files) != expected_keys:
                    raise ValueError(f"{case_path}: expected tensor keys {sorted(expected_keys)}")
                for row, pointer, name in zip(inputs, input_pointers, names):
                    data = np.ascontiguousarray(case[name])
                    if (data.dtype != DTYPES[row["acl_dtype"]]
                            or list(data.shape) != row["shape"]
                            or data.nbytes != row["bytes"]):
                        raise ValueError(f"{case_path}: input {name} differs from OM interface {row}")
                    content = data.tobytes()
                    check(acl.rt.memcpy(pointer, row["bytes"],
                                        acl.util.bytes_to_ptr(content), len(content), 1),
                          "host_to_device")
                expected = case[output_name]
                output = outputs[0]
                if (list(expected.shape) != output["shape"]
                        or not np.isfinite(expected).all()):
                    raise ValueError(f"{case_path}: CPU output shape or values are invalid")
                started = time.perf_counter()
                check(acl.mdl.execute(model_id, input_dataset, output_dataset), "execute")
                elapsed = time.perf_counter() - started
                host, code = acl.rt.malloc_host(output["bytes"])
                check(code, "malloc_host")
                try:
                    check(acl.rt.memcpy(host, output["bytes"], output_pointers[0],
                                        output["bytes"], 2), "device_to_host")
                    actual = np.frombuffer(
                        acl.util.ptr_to_bytes(host, output["bytes"]),
                        dtype=DTYPES[output["acl_dtype"]],
                    ).copy().reshape(output["shape"])
                finally:
                    acl.rt.free_host(host)
                actual_path = output_dir / f"{case_path.stem}-actual.npy"
                if actual_path.exists():
                    raise FileExistsError(f"Output already exists: {actual_path}")
                np.save(actual_path, actual)
                difference = expected.astype(np.float64) - actual.astype(np.float64)
                denominator = max(np.linalg.norm(expected.astype(np.float64).ravel()),
                                  np.finfo(np.float64).tiny)
                max_error = float(np.max(np.abs(difference)))
                relative_rmse = float(np.linalg.norm(difference.ravel()) / denominator)
                report["cases"].append({
                    "case": case_path.name, "actual": str(actual_path),
                    "actual_sha256": sha256(actual_path),
                    "execute_seconds": elapsed, "all_finite": bool(np.isfinite(actual).all()),
                    "max_abs": max_error, "mean_abs": float(np.mean(np.abs(difference))),
                    "relative_rmse": relative_rmse,
                    "within_limits": bool(np.isfinite(actual).all()
                                          and max_error <= max_abs
                                          and relative_rmse <= max_relative_rmse),
                })
        report["status"] = "passed" if all(row["within_limits"] for row in report["cases"]) \
            else "numerical_mismatch"
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        for buffer in buffers:
            acl.destroy_data_buffer(buffer)
        for dataset in datasets:
            acl.mdl.destroy_dataset(dataset)
        for pointer in allocations:
            acl.rt.free(pointer)
        if desc is not None:
            acl.mdl.destroy_desc(desc)
        if model_id is not None:
            acl.mdl.unload(model_id)
        if context is not None:
            acl.rt.destroy_context(context)
        if initialized:
            acl.finalize()
        result_path.write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("om", type=Path)
    parser.add_argument("cases", type=Path, nargs="+")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-abs", type=float, default=0.1)
    parser.add_argument("--max-relative-rmse", type=float, default=0.05)
    args = parser.parse_args()
    if args.max_abs <= 0 or args.max_relative_rmse <= 0:
        parser.error("Numerical limits must be positive")
    report = run(args.om.resolve(), [path.resolve() for path in args.cases],
                 args.output_dir, args.max_abs, args.max_relative_rmse)
    print(json.dumps(report, indent=2))
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
