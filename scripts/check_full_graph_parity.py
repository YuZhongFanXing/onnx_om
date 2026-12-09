#!/usr/bin/env python3
"""Compare extracted ONNX components with their source graph on supplied inputs."""

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.extract_subgraph import parse_shape
from scripts.full_graph import audit


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model, options, providers=["CPUExecutionProvider"])


def compare(source, specification, extracted_dir, inputs):
    audit(source, specification)
    model = onnx.load(str(source))
    graph = model.graph
    values = {value.name: value for value in
              (*graph.input, *graph.value_info, *graph.output)}
    for item in specification["components"]:
        for declared in item.get("boundary_shapes", []):
            name, dtype, shape = parse_shape(declared)
            values.setdefault(name, helper.make_tensor_value_info(name, dtype, shape))
    requested = {name for item in specification["components"]
                 for name in (*item["inputs"], *item["outputs"])}
    original_outputs = {value.name for value in graph.output}
    for name in sorted(requested - original_outputs - set(inputs)):
        if name not in values:
            raise ValueError(f"No type annotation for boundary: {name}")
        graph.output.append(copy.deepcopy(values[name]))
    onnx.checker.check_model(model)
    reference = session(model.SerializeToString())
    required_inputs = {value.name for value in reference.get_inputs()}
    if set(inputs) != required_inputs:
        raise ValueError(f"Inputs differ: supplied={sorted(inputs)}, required={sorted(required_inputs)}")
    outputs = reference.run(None, inputs)
    tensors = {value.name: data for value, data in zip(reference.get_outputs(), outputs)}
    tensors.update(inputs)
    rows = []
    for item in specification["components"]:
        candidate = Path(extracted_dir) / (item["id"] + ".onnx")
        component = session(str(candidate))
        feed = {value.name: tensors[value.name] for value in component.get_inputs()}
        observed = component.run(None, feed)
        for value, actual in zip(component.get_outputs(), observed):
            expected = tensors[value.name]
            equal = (actual.shape == expected.shape and
                     (np.array_equal(actual, expected) if actual.dtype.kind in "iub" else
                      np.allclose(actual, expected, rtol=1e-5, atol=1e-5, equal_nan=False)))
            rows.append({"component": item["id"], "output": value.name,
                         "shape": list(actual.shape), "equal": bool(equal),
                         "max_abs_error": float(np.max(np.abs(
                             actual.astype(np.float64) - expected.astype(np.float64))))
                         if actual.size and actual.shape == expected.shape else None})
    return {"status": "passed" if all(row["equal"] for row in rows) else "failed",
            "outputs": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--extracted-dir", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True, help="NPZ with every original graph input")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    with np.load(args.inputs) as archive:
        inputs = {name: archive[name] for name in archive.files}
    result = compare(args.source, json.loads(args.manifest.read_text()),
                     args.extracted_dir, inputs)
    rendered = json.dumps(result, indent=2) + "\n"
    if args.report:
        args.report.write_text(rendered)
    print(rendered, end="")
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
