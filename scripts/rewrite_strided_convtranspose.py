#!/usr/bin/env python3
"""Rewrite one constant-weight 1D ConvTranspose as overlap-added MatMul phases."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def rewrite(source, destination, tensor=None):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    weights_path = destination.with_name(destination.name + ".weights")
    if source == destination or destination.exists() or weights_path.exists():
        raise FileExistsError("Choose a new output path; existing models are never overwritten")
    model = onnx.load(str(source))
    graph = model.graph
    matches = [node for node in graph.node if node.op_type == "ConvTranspose"
               and (tensor is None or tensor in node.output)]
    if len(matches) != 1:
        raise ValueError(f"Expected one ConvTranspose; found {len(matches)}. Select --tensor")
    target = matches[0]
    attributes = {attr.name: helper.get_attribute_value(attr) for attr in target.attribute}
    if (len(target.input) not in (2, 3) or len(target.output) != 1
            or attributes.get("group", 1) != 1
            or attributes.get("dilations", [1]) != [1]
            or attributes.get("pads", [0, 0]) != [0, 0]
            or attributes.get("output_padding", [0]) != [0]
            or attributes.get("auto_pad", b"NOTSET") != b"NOTSET"
            or "output_shape" in attributes):
        raise ValueError("Only unpadded, undilated, group-1 1D ConvTranspose is supported")
    constants = {item.name: item for item in graph.initializer}
    for node in graph.node:
        if node.op_type == "Constant" and not node.input and len(node.output) == 1:
            constant_values = [item.t for item in node.attribute
                               if item.name == "value" and item.type == onnx.AttributeProto.TENSOR]
            if len(constant_values) == 1:
                constants[node.output[0]] = constant_values[0]
    weight = constants.get(target.input[1])
    if weight is None or weight.data_type not in (TensorProto.FLOAT, TensorProto.FLOAT16):
        raise ValueError("ConvTranspose requires a constant FP32/FP16 weight")
    if target.input[1] in {item.name for item in graph.input}:
        raise ValueError("ConvTranspose weight is a graph input and can be overridden")
    if len(weight.dims) != 3:
        raise ValueError("ConvTranspose weight must have three dimensions")
    channels_in, channels_out, kernel = weight.dims
    stride = attributes.get("strides", [1])
    if (len(stride) != 1 or stride[0] < 1 or kernel < stride[0]
            or kernel % stride[0] != 0
            or attributes.get("kernel_shape", [kernel]) != [kernel]):
        raise ValueError("Kernel length must be a positive multiple of the 1D stride")
    stride = stride[0]
    phases = kernel // stride
    values = numpy_helper.to_array(weight)
    used = {name for node in graph.node for name in (*node.input, *node.output) if name}
    used.update(item.name for item in (*graph.input, *graph.output, *graph.value_info,
                                       *graph.initializer))

    def unique(label):
        candidate = label
        index = 1
        while candidate in used:
            candidate = f"{label}_{index}"
            index += 1
        used.add(candidate)
        return candidate

    def integer_initializer(label, data):
        name = unique(label)
        graph.initializer.append(numpy_helper.from_array(np.asarray(data, dtype=np.int64), name))
        return name

    prefix = target.name or target.output[0]
    transposed = unique(prefix + "_channels_last")
    nodes = [helper.make_node("Transpose", [target.input[0]], [transposed], perm=[0, 2, 1])]
    phase_outputs = []
    shape_four = integer_initializer(prefix + "_shape_four", [0, 0, channels_out, stride])
    shape_three = integer_initializer(prefix + "_shape_three", [0, 0, -1])
    for index in range(phases):
        phase_weight = unique(prefix + f"_weight_{index}")
        chunk = np.ascontiguousarray(
            values[:, :, index * stride:(index + 1) * stride].reshape(
                channels_in, channels_out * stride))
        graph.initializer.append(numpy_helper.from_array(chunk, phase_weight))
        product = unique(prefix + f"_product_{index}")
        four = unique(prefix + f"_four_{index}")
        ordered = unique(prefix + f"_ordered_{index}")
        flat = unique(prefix + f"_flat_{index}")
        padded = unique(prefix + f"_padded_{index}")
        pads = integer_initializer(prefix + f"_pads_{index}",
                                   [0, 0, index * stride, 0, 0,
                                    (phases - index - 1) * stride])
        nodes.extend([
            helper.make_node("MatMul", [transposed, phase_weight], [product]),
            helper.make_node("Reshape", [product, shape_four], [four]),
            helper.make_node("Transpose", [four], [ordered], perm=[0, 2, 1, 3]),
            helper.make_node("Reshape", [ordered, shape_three], [flat]),
            helper.make_node("Pad", [flat, pads], [padded]),
        ])
        phase_outputs.append(padded)
    current = phase_outputs[0]
    for index, other in enumerate(phase_outputs[1:], 1):
        summed = unique(prefix + f"_sum_{index}")
        nodes.append(helper.make_node("Add", [current, other], [summed]))
        current = summed
    if len(target.input) == 3 and target.input[2]:
        bias_shape = integer_initializer(prefix + "_bias_shape", [1, channels_out, 1])
        bias = unique(prefix + "_bias")
        nodes.append(helper.make_node("Reshape", [target.input[2], bias_shape], [bias]))
        nodes.append(helper.make_node("Add", [current, bias], list(target.output)))
    else:
        nodes.append(helper.make_node("Identity", [current], list(target.output)))
    rewritten = []
    for node in graph.node:
        rewritten.extend(nodes if node is target else [node])
    del graph.node[:]
    graph.node.extend(rewritten)
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(destination), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=weights_path.name,
                    size_threshold=1024)
    onnx.checker.check_model(str(destination))
    return {"source": str(source), "output": str(destination),
            "rewritten_output": target.output[0], "kernel": kernel,
            "stride": stride, "phases": phases,
            "external_weights": str(weights_path) if weights_path.exists() else None}


def rewrite_all(source, destination):
    """Rewrite every eligible 1D transposed convolution as one published graph."""
    source, destination = Path(source).resolve(), Path(destination).resolve()
    weights_path = destination.with_name(destination.name + ".weights")
    if source == destination or destination.exists() or weights_path.exists():
        raise FileExistsError("Choose a new output path; existing models are never overwritten")
    model = onnx.load(str(source), load_external_data=False)
    outputs = [node.output[0] for node in model.graph.node
               if node.op_type == "ConvTranspose" and len(node.output) == 1]
    if not outputs:
        raise ValueError("No ConvTranspose operators found")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".convtranspose-", dir=destination.parent) as temporary:
        current = source
        changes = []
        for index, output in enumerate(outputs):
            candidate = Path(temporary) / f"step-{index}.onnx"
            changes.append(rewrite(current, candidate, output))
            current = candidate
        rewritten = onnx.load(str(current))
        onnx.save_model(rewritten, str(destination), save_as_external_data=True,
                        all_tensors_to_one_file=True, location=weights_path.name,
                        size_threshold=1024)
    onnx.checker.check_model(str(destination))
    return {"source": str(source), "output": str(destination),
            "rewrites": [{key: row[key] for key in ("rewritten_output", "kernel", "stride", "phases")}
                         for row in changes],
            "external_weights": str(weights_path) if weights_path.exists() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--tensor", help="Output tensor of the ConvTranspose to rewrite")
    selection.add_argument("--all", action="store_true", help="Rewrite every eligible 1D ConvTranspose")
    args = parser.parse_args()
    print(json.dumps(rewrite_all(args.source, args.destination) if args.all else
                     rewrite(args.source, args.destination, args.tensor), indent=2))


if __name__ == "__main__":
    main()
