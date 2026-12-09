#!/usr/bin/env python3
"""Expose the velocity inside the supported Koko Euler flow-step export."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import onnx
from onnx import helper


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    weights = destination.with_name(destination.name + ".weights")
    if source == destination or destination.exists() or weights.exists():
        raise FileExistsError("Choose a new output path; existing models are never overwritten")
    model = onnx.load(str(source))
    onnx.checker.check_model(model)
    graph = model.graph
    inputs = {value.name: value for value in graph.input}
    if "x" not in inputs or "dt" not in inputs or len(graph.output) != 1:
        raise ValueError("Expected Koko x/dt inputs and one x_next output")
    if graph.output[0].name != "x_next":
        raise ValueError("Expected Koko x_next output")
    x = inputs["x"]
    if x.type.tensor_type.elem_type != onnx.TensorProto.FLOAT or len(x.type.tensor_type.shape.dim) != 3:
        raise ValueError("Expected rank-3 FP32 x input")
    producers = {name: node for node in graph.node for name in node.output if name}
    final = producers.get("x_next")
    if final is None or final.op_type != "Add" or len(final.input) != 2 or final.input[0] != "x":
        raise ValueError("Expected x_next = x + dt * velocity")
    scaled = producers.get(final.input[1])
    if scaled is None or scaled.op_type != "Mul" or len(scaled.input) != 2 or scaled.input[0] != "dt":
        raise ValueError("Expected x_next = x + dt * velocity")
    velocity = scaled.input[1]
    if not velocity or velocity not in producers:
        raise ValueError("Expected computed velocity tensor")
    used_names = {name for node in graph.node for name in [*node.input, *node.output] if name}
    used_names.update(value.name for value in graph.input)
    used_names.update(value.name for value in graph.initializer)
    if "velocity" in used_names:
        raise ValueError("Graph already contains a velocity tensor")

    del graph.output[:]
    output = copy.deepcopy(x)
    output.name = "velocity"
    graph.output.append(output)
    graph.node.append(helper.make_node("Identity", [velocity], ["velocity"], name="ExtractVelocity"))

    needed = {"velocity"}
    kept = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            kept.append(node)
            needed.update(name for name in node.input if name)
    if "dt" in needed:
        raise ValueError("Velocity still depends on dt; unsupported Euler export")
    del graph.node[:]
    graph.node.extend(reversed(kept))
    graph.input.remove(inputs["dt"])
    initializers = [value for value in graph.initializer if value.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    value_info = [value for value in graph.value_info if value.name in needed]
    del graph.value_info[:]
    graph.value_info.extend(value_info)
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(destination), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=weights.name, size_threshold=1024)
    return {
        "source": str(source), "source_sha256": sha256(source),
        "output": str(destination), "output_sha256": sha256(destination),
        "external_weights": str(weights) if weights.exists() else None,
        "velocity_tensor": velocity,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(extract(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
