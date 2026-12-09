#!/usr/bin/env python3
"""Replace a constant, fixed-shape strided Slice with equivalent Gather nodes."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def lower(source, destination, node_name):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    weights = destination.with_name(destination.name + ".weights")
    if source == destination or destination.exists() or weights.exists():
        raise FileExistsError("Choose a new output path; source and existing files are preserved")
    model = onnx.load(str(source))
    graph = model.graph
    selected_index = int(node_name[1:]) if node_name.startswith("#") and node_name[1:].isdigit() else None
    matches = [(index, node) for index, node in enumerate(graph.node)
               if (index == selected_index if selected_index is not None else node.name == node_name)
               and node.op_type == "Slice" and not node.domain]
    if len(matches) != 1:
        raise ValueError(f"Expected one standard Slice named {node_name}; found {len(matches)}")
    index, target = matches[0]
    label = target.name or f"Slice_{index}"
    if len(target.output) != 1 or len(target.input) < 3:
        raise ValueError("Slice must have one output and constant starts/ends")
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    values = {value.name: value for value in (*inferred.graph.input, *inferred.graph.value_info,
                                             *inferred.graph.output)}
    value = values.get(target.input[0])
    if value is None or not value.type.tensor_type.HasField("shape"):
        raise ValueError("Slice input rank and dimensions must be proven")
    dimensions = [dim.dim_value if dim.HasField("dim_value") else 0
                  for dim in value.type.tensor_type.shape.dim]
    if not dimensions or any(size < 1 for size in dimensions):
        raise ValueError("Slice input dimensions must be fixed and positive")
    constants = {item.name: item for item in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            tensors = [attribute.t for attribute in node.attribute
                       if attribute.type == onnx.AttributeProto.TENSOR]
            if len(tensors) == 1:
                constants[node.output[0]] = tensors[0]

    def integers(name):
        if name not in constants:
            raise ValueError(f"Slice parameter is not constant: {name}")
        array = numpy_helper.to_array(constants[name])
        if array.ndim != 1 or array.dtype not in (np.int32, np.int64):
            raise ValueError(f"Slice parameter must be a one-dimensional integer: {name}")
        return [int(item) for item in array]

    starts, ends = integers(target.input[1]), integers(target.input[2])
    axes = integers(target.input[3]) if len(target.input) > 3 and target.input[3] else list(range(len(starts)))
    steps = integers(target.input[4]) if len(target.input) > 4 and target.input[4] else [1] * len(starts)
    if not starts or not (len(starts) == len(ends) == len(axes) == len(steps)):
        raise ValueError("Slice parameter lengths do not match")
    normalized_axes = [axis if axis >= 0 else axis + len(dimensions) for axis in axes]
    if (len(set(normalized_axes)) != len(normalized_axes)
            or any(axis < 0 or axis >= len(dimensions) for axis in normalized_axes)
            or any(step < 1 for step in steps)
            or not any(step > 1 for step in steps)):
        raise ValueError("Only unique axes with positive strides, including a stride > 1, are supported")
    used = {name for node in graph.node for name in (*node.input, *node.output) if name}
    used.update(item.name for item in graph.initializer)

    def fresh(label):
        name = label
        offset = 0
        while name in used:
            offset += 1
            name = f"{label}_{offset}"
        used.add(name)
        return name

    rewritten = []
    current = target.input[0]
    changes = []
    for axis, start, end, step in zip(normalized_axes, starts, ends, steps):
        size = dimensions[axis]
        begin, stop, stride = slice(start, end, step).indices(size)
        indices = list(range(begin, stop, stride))
        if not indices or len(indices) > 1_000_000:
            raise ValueError("Slice result is empty or too large for fixed Gather indices")
        changes.append({"axis": axis, "start": start, "end": end, "step": step,
                        "input_dimension": size, "indices": len(indices)})
        if indices == list(range(size)):
            continue
        index_name = fresh(f"{label}_indices_{axis}")
        graph.initializer.append(numpy_helper.from_array(np.asarray(indices, dtype=np.int64), index_name))
        output = fresh(f"{label}_gather_{axis}")
        rewritten.append(helper.make_node("Gather", [current, index_name], [output], axis=axis,
                                          name=fresh(f"{label}_gather_node_{axis}")))
        current = output
    rewritten.append(helper.make_node("Identity", [current], list(target.output),
                                      name=fresh(f"{label}_result")))
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes[:index] + rewritten + nodes[index + 1:])
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(destination), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=weights.name, size_threshold=1024)
    onnx.checker.check_model(str(destination))
    return {"source": str(source), "destination": str(destination),
            "replaced_node": node_name, "slices": changes,
            "external_weights": str(weights) if weights.exists() else None}


def lower_all(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    weights = destination.with_name(destination.name + ".weights")
    if source == destination or destination.exists() or weights.exists():
        raise FileExistsError("Choose a new output path; source and existing files are preserved")
    model = onnx.load(str(source), load_external_data=False)
    constants = {item.name: item for item in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            tensors = [attribute.t for attribute in node.attribute
                       if attribute.type == onnx.AttributeProto.TENSOR]
            if len(tensors) == 1:
                constants[node.output[0]] = tensors[0]
    selected = []
    for index, node in enumerate(model.graph.node):
        if (node.op_type != "Slice" or node.domain or len(node.input) < 5
                or node.input[4] not in constants):
            continue
        steps = numpy_helper.to_array(constants[node.input[4]])
        if steps.ndim == 1 and steps.dtype in (np.int32, np.int64) and np.any(steps > 1):
            selected.append((index, node.name or f"#{index}"))
    if not selected:
        raise ValueError("No constant positive-stride Slice candidates found")
    destination.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with tempfile.TemporaryDirectory(prefix=".strided-slice-", dir=destination.parent) as temporary:
        current = source
        for step, (_, name) in enumerate(reversed(selected)):
            candidate = Path(temporary) / f"step-{step}.onnx"
            rows.append(lower(current, candidate, name))
            current = candidate
        onnx.save_model(onnx.load(str(current)), str(destination), save_as_external_data=True,
                        all_tensors_to_one_file=True, location=weights.name, size_threshold=1024)
    onnx.checker.check_model(str(destination))
    return {"source": str(source), "destination": str(destination),
            "rewritten": [{"node": row["replaced_node"], "slices": row["slices"]}
                          for row in rows],
            "external_weights": str(weights) if weights.exists() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--node")
    selection.add_argument("--all", action="store_true")
    args = parser.parse_args()
    print(json.dumps(lower_all(args.source, args.destination) if args.all else
                     lower(args.source, args.destination, args.node), indent=2))


if __name__ == "__main__":
    main()
