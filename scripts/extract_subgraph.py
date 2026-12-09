#!/usr/bin/env python3
"""Extract an explicitly bounded component from a complete ONNX graph."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import onnx
from onnx import helper
from onnx.external_data_helper import load_external_data_for_model


# ONNX scans every node per dependency here; its older version also compares protobufs.
class LinearExtractor(onnx.utils.Extractor):
    def _collect_reachable_nodes(self, input_names, output_names):
        nodes = list(self.graph.node)
        producer = {name: index for index, node in enumerate(nodes)
                    for name in node.output if name}
        cuts = set(input_names)
        reachable = set()
        pending = list(output_names)
        while pending:
            name = pending.pop()
            if not name or name in cuts:
                continue
            index = producer.get(name)
            if index is None or index in reachable:
                continue
            reachable.add(index)
            pending.extend(nodes[index].input)
        return [node for index, node in enumerate(nodes) if index in reachable]


def unsqueeze_outputs(model, specs):
    if not specs:
        return model, []
    opset = next((item.version for item in model.opset_import
                  if item.domain in ("", "ai.onnx")), 0)
    if opset < 13:
        raise ValueError("Output Unsqueeze requires ONNX opset 13 or newer")
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
    graph = model.graph
    outputs = {value.name: value for value in graph.output}
    used = {name for node in graph.node for name in (*node.input, *node.output) if name}
    used.update(value.name for value in (*graph.input, *graph.output, *graph.value_info))
    used.update(tensor.name for tensor in graph.initializer)
    applied = []
    for name, requested_axis in specs:
        if name not in outputs or any(item["name"] == name for item in applied):
            raise ValueError(f"Unsqueeze requires a unique selected output: {name}")
        value = outputs[name]
        if not value.type.HasField("tensor_type"):
            raise ValueError(f"Output has no tensor type: {name}")
        tensor = value.type.tensor_type
        dimensions = tensor.shape.dim
        if any(not dim.HasField("dim_value") or dim.dim_value <= 0 for dim in dimensions):
            raise ValueError(f"Output dimensions must be inferred and fixed: {name}")
        shape = [dim.dim_value for dim in dimensions]
        axis = requested_axis + len(shape) + 1 if requested_axis < 0 else requested_axis
        if not 0 <= axis <= len(shape):
            raise ValueError(f"Output Unsqueeze axis is out of range: {name}:{requested_axis}")
        producers = [node for node in graph.node if name in node.output]
        if len(producers) != 1 or any(name in node.input for node in graph.node):
            raise ValueError(f"Output must be a terminal node value: {name}")
        internal = f"__extract_{name}_unwrapped"
        axes_name = f"__extract_{name}_axes"
        if internal in used or axes_name in used:
            raise ValueError(f"Reserved output wrapper name already exists: {name}")
        used.update((internal, axes_name))
        producer = producers[0]
        producer.output[list(producer.output).index(name)] = internal
        graph.value_info.append(helper.make_tensor_value_info(
            internal, tensor.elem_type, shape))
        graph.node.extend([
            helper.make_node("Constant", [], [axes_name],
                             value=helper.make_tensor(axes_name + "_value",
                                                      onnx.TensorProto.INT64, [1], [axis])),
            helper.make_node("Unsqueeze", [internal, axes_name], [name]),
        ])
        wrapped_shape = shape[:axis] + [1] + shape[axis:]
        value.CopyFrom(helper.make_tensor_value_info(name, tensor.elem_type, wrapped_shape))
        applied.append({"name": name, "axis": axis, "shape": wrapped_shape})
    return model, applied


def extract(source, destination, inputs, outputs, boundary_shapes=(), output_unsqueeze=()):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    weights = destination.with_name(destination.name + ".weights")
    if source == destination or destination.exists() or weights.exists():
        raise FileExistsError("Choose a new output path; existing files are never overwritten")
    if not inputs or not outputs or len(set(inputs)) != len(inputs) or len(set(outputs)) != len(outputs):
        raise ValueError("Provide unique input and output tensor names")

    onnx.checker.check_model(str(source))
    model = onnx.load(str(source), load_external_data=False)
    graph = model.graph
    available = {name for node in graph.node for name in node.output if name}
    available.update(value.name for value in graph.input)
    available.update(value.name for value in graph.output)
    unknown = (set(inputs) | set(outputs)) - available
    if unknown:
        raise ValueError(f"Tensor names absent from the graph: {sorted(unknown)}")

    known = {value.name: value for value in (*graph.input, *graph.output, *graph.value_info)}
    for name, elem_type, shape in boundary_shapes:
        if name not in set(inputs) | set(outputs):
            raise ValueError(f"Shape supplied for unused boundary: {name}")
        if name in known:
            original = known[name].type.tensor_type
            if original.elem_type != elem_type or (original.HasField("shape") and
                    (len(original.shape.dim) != len(shape) or any(
                        dim.HasField("dim_value") and dim.dim_value != size
                        for dim, size in zip(original.shape.dim, shape)))):
                raise ValueError(f"Observed boundary conflicts with ONNX type or static shape: {name}")
            known[name].CopyFrom(helper.make_tensor_value_info(name, elem_type, shape))
        else:
            value = helper.make_tensor_value_info(name, elem_type, shape)
            graph.value_info.append(value)
            known[name] = value

    extractor = LinearExtractor(model)
    reachable = extractor._collect_reachable_nodes(list(inputs), list(outputs))
    used_by_component = {name for node in reachable for name in node.input if name}
    initializer_names = {item.name for item in graph.initializer}
    auto_source_inputs = [value.name for value in graph.input
                          if value.name in used_by_component
                          and value.name not in inputs
                          and value.name not in initializer_names]
    selected_inputs = list(inputs) + auto_source_inputs
    extracted = extractor.extract_model(selected_inputs, list(outputs))
    used_inputs = {name for node in extracted.graph.node for name in node.input}
    unused = set(selected_inputs) - used_inputs
    if unused:
        raise ValueError(f"Boundary inputs do not feed the extracted component: {sorted(unused)}")
    extracted, wrapped = unsqueeze_outputs(extracted, output_unsqueeze)
    load_external_data_for_model(extracted, str(source.parent))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".extract-", dir=destination.parent) as temporary:
        candidate = Path(temporary) / destination.name
        candidate_weights = Path(temporary) / weights.name
        onnx.save_model(
            extracted, str(candidate), save_as_external_data=True,
            all_tensors_to_one_file=True, location=weights.name, size_threshold=1024,
        )
        onnx.checker.check_model(str(candidate))
        published_weights = False
        try:
            if candidate_weights.exists():
                os.link(candidate_weights, weights)
                published_weights = True
            os.link(candidate, destination)
        except BaseException:
            if published_weights:
                weights.unlink()
            raise
    return {"source": str(source), "output": str(destination),
            "inputs": selected_inputs, "auto_source_inputs": auto_source_inputs,
            "outputs": list(outputs),
            "nodes": len(extracted.graph.node),
            "unsqueezed_outputs": wrapped,
            "external_weights": str(weights) if weights.exists() else None}


def parse_shape(spec):
    name, dtype, dimensions = spec.split(":", 2)
    types = {"float32": onnx.TensorProto.FLOAT, "float16": onnx.TensorProto.FLOAT16,
             "int64": onnx.TensorProto.INT64, "int32": onnx.TensorProto.INT32,
             "bool": onnx.TensorProto.BOOL}
    if not name or dtype not in types:
        raise ValueError(f"Invalid boundary shape: {spec}")
    shape = ([] if dimensions == "" else
             [int(dim) if dim.isdecimal() else dim for dim in dimensions.split(",")])
    if any(dim == "" or isinstance(dim, int) and dim < 1 for dim in shape):
        raise ValueError(f"Invalid boundary dimensions: {spec}")
    return name, types[dtype], shape


def parse_unsqueeze(spec):
    name, separator, axis = spec.rpartition(":")
    if not separator or not name:
        raise ValueError(f"Invalid output Unsqueeze: {spec}")
    try:
        return name, int(axis)
    except ValueError as exc:
        raise ValueError(f"Invalid output Unsqueeze axis: {spec}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--input", action="append", required=True, dest="inputs")
    parser.add_argument("--output", action="append", required=True, dest="outputs")
    parser.add_argument("--shape", action="append", default=[],
                        help="Missing boundary type/shape, e.g. state:float32:1,80,96")
    parser.add_argument("--probe-inputs", action="append", type=Path, default=[],
                        help="NPZ of valid original graph inputs; repeat to check stable boundary shapes")
    parser.add_argument("--unsqueeze-output", "--expand-output-axis", action="append",
                        default=[], dest="unsqueeze_output",
                        help="Explicitly add an output axis, e.g. mel:0")
    args = parser.parse_args()
    shapes = [parse_shape(spec) for spec in args.shape]
    observation = None
    if args.probe_inputs:
        runtime_python = os.environ.get("ONNX_RUNTIME_PYTHON", sys.executable)
        command = [runtime_python, str(Path(__file__).with_name("probe_boundary_shapes.py")),
                   str(args.source)]
        for path in args.probe_inputs:
            command.extend(("--inputs", str(path)))
        for name in dict.fromkeys((*args.inputs, *args.outputs)):
            command.extend(("--tensor", name))
        checked = subprocess.run(command, capture_output=True, text=True, check=False)
        if checked.returncode:
            parser.exit(checked.returncode, checked.stderr or checked.stdout)
        observation = json.loads(checked.stdout)
        probed = [parse_shape(spec) for spec in observation["boundary_shapes"]]
        explicit = {name: (dtype, dims) for name, dtype, dims in shapes}
        if any(name in explicit and explicit[name] != (dtype, dims)
               for name, dtype, dims in probed):
            parser.error("Explicit boundary shape conflicts with runtime observations")
        shapes = probed + [entry for entry in shapes if entry[0] not in {item[0] for item in probed}]
    result = extract(args.source, args.destination, args.inputs, args.outputs, shapes,
                     [parse_unsqueeze(spec) for spec in args.unsqueeze_output])
    if observation is not None:
        result["shape_observation"] = observation
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
