#!/usr/bin/env python3
"""Replace bounded static sequence and Trilu operations with tensor operations."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def constant_ints(name, producers, initializers, base_dir):
    tensor = initializers.get(name)
    if tensor is None:
        producer = producers.get(name)
        if producer is None or producer.op_type != "Constant":
            raise ValueError(f"Expected a static integer constant: {name}")
        attributes = [attribute.t for attribute in producer.attribute
                      if attribute.name == "value" and attribute.type == attribute.TENSOR]
        if len(attributes) != 1:
            raise ValueError(f"Expected a tensor-valued Constant: {name}")
        tensor = attributes[0]
    if tensor.data_type not in (TensorProto.INT32, TensorProto.INT64):
        raise ValueError(f"Expected an INT32/INT64 constant: {name}")
    if len(tensor.dims) > 1 or (tensor.dims and tensor.dims[0] > 256):
        raise ValueError(f"Static sequence constant is too large: {name}")
    return numpy_helper.to_array(tensor, base_dir=str(base_dir))


def tensor_info(name, value_info):
    value = value_info.get(name)
    if value is None or not value.type.HasField("tensor_type"):
        raise ValueError(f"Input has no tensor type and shape: {name}")
    return value.type.tensor_type


def static_axis_size(name, axis, value_info):
    tensor = tensor_info(name, value_info)
    dimensions = tensor.shape.dim
    if not -len(dimensions) <= axis < len(dimensions):
        raise ValueError(f"Split axis is out of range: {name}")
    dimension = dimensions[axis]
    if not dimension.HasField("dim_value") or dimension.dim_value <= 0:
        raise ValueError(f"Split axis must have a fixed positive size: {name}")
    return dimension.dim_value


def static_trilu_shape(name, value_info):
    tensor = tensor_info(name, value_info)
    dimensions = tensor.shape.dim
    if len(dimensions) < 2:
        raise ValueError(f"Trilu input must have rank at least two: {name}")
    shape = []
    for dimension in dimensions[-2:]:
        if not dimension.HasField("dim_value") or dimension.dim_value <= 0:
            raise ValueError(f"Trilu requires fixed positive last two dimensions: {name}")
        shape.append(dimension.dim_value)
    if shape[0] * shape[1] > 1024 * 1024:
        raise ValueError(f"Trilu mask exceeds one million elements: {name}")
    supported = {
        TensorProto.FLOAT16: np.float16, TensorProto.FLOAT: np.float32,
        TensorProto.DOUBLE: np.float64, TensorProto.BOOL: np.bool_,
        TensorProto.INT8: np.int8, TensorProto.INT16: np.int16,
        TensorProto.INT32: np.int32, TensorProto.INT64: np.int64,
        TensorProto.UINT8: np.uint8, TensorProto.UINT16: np.uint16,
        TensorProto.UINT32: np.uint32, TensorProto.UINT64: np.uint64,
    }
    dtype = supported.get(tensor.elem_type)
    if dtype is None:
        raise ValueError(f"Unsupported Trilu input element type: {name} ({tensor.elem_type})")
    return shape, dtype


def rewrite(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or destination.exists():
        raise FileExistsError("Choose a new ONNX path; source and existing files are never overwritten")
    model = onnx.load(str(source), load_external_data=False)
    onnx.checker.check_model(str(source))
    if any(t.data_location == TensorProto.EXTERNAL for t in model.graph.initializer):
        if destination.parent != source.parent:
            raise ValueError("Keep the rewritten ONNX beside its external weight file")
    opset = next((item.version for item in model.opset_import
                  if item.domain in ("", "ai.onnx")), 0)
    if opset < 13:
        raise ValueError("Tensor Split with a split-size input requires ONNX opset 13 or newer")

    graph = model.graph
    producers = {name: node for node in graph.node for name in node.output if name}
    consumers = defaultdict(list)
    for node in graph.node:
        for name in node.input:
            if name:
                consumers[name].append(node)
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    value_info = {value.name: value for value in
                  [*graph.input, *graph.value_info, *graph.output]}
    used = {name for node in graph.node for name in [*node.input, *node.output] if name}
    used.update(value.name for value in [*graph.input, *graph.output, *graph.value_info])
    used.update(initializers)
    used.update(node.name for node in graph.node if node.name)

    def unique(base):
        name = base
        index = 1
        while name in used:
            name = f"{base}_{index}"
            index += 1
        used.add(name)
        return name

    replacements = {}
    sequence_outputs = {}
    sequence_count = 0
    for node in graph.node:
        if node.op_type != "SplitToSequence":
            continue
        if node.domain not in ("", "ai.onnx") or len(node.input) != 2 or len(node.output) != 1:
            raise ValueError(f"Unsupported SplitToSequence interface: {node.name}")
        attributes = {attribute.name: helper.get_attribute_value(attribute)
                      for attribute in node.attribute}
        if set(attributes) - {"axis", "keepdims"} or attributes.get("keepdims", 1) != 1:
            raise ValueError(f"Only keepdims=1 SplitToSequence is supported: {node.name}")
        axis = attributes.get("axis", 0)
        axis_size = static_axis_size(node.input[0], axis, value_info)
        values = constant_ints(node.input[1], producers, initializers, source.parent)
        if values.ndim == 0:
            chunk = int(values)
            if chunk <= 0 or axis_size % chunk:
                raise ValueError(f"Scalar split size must divide the axis: {node.name}")
            sizes = [chunk] * (axis_size // chunk)
            sizes_name = unique(f"{node.name}_split_sizes")
            constant = helper.make_node(
                "Constant", [], [sizes_name],
                value=numpy_helper.from_array(np.array(sizes, dtype=np.int64)),
                name=unique(f"{node.name}_split_sizes_constant"),
            )
            prefix = [constant]
        elif values.ndim == 1:
            sizes = [int(value) for value in values]
            sizes_name = node.input[1]
            prefix = []
        else:
            raise ValueError(f"Split sizes must be scalar or vector: {node.name}")
        if not sizes or len(sizes) > 256 or any(size <= 0 for size in sizes):
            raise ValueError(f"Invalid split sizes: {node.name}")
        if sum(sizes) != axis_size:
            raise ValueError(f"Split sizes do not cover the input axis: {node.name}")
        handle = node.output[0]
        users = consumers[handle]
        if not users or any(user.op_type != "SequenceAt" or user.input[0] != handle
                            for user in users):
            raise ValueError(f"Sequence output has unsupported consumers: {node.name}")
        outputs = [unique(f"{node.name}_tensor_{index}") for index in range(len(sizes))]
        prefix.append(helper.make_node(
            "Split", [node.input[0], sizes_name], outputs, axis=axis,
            name=unique(f"{node.name}_tensor_split"),
        ))
        replacements[handle] = prefix
        sequence_outputs[handle] = outputs
        sequence_count += 1
    if any(output.name in sequence_outputs for output in graph.output):
        raise ValueError("A graph output cannot be a rewritten sequence handle")

    rewritten = []
    trilu_count = 0
    for node in graph.node:
        if node.op_type == "SplitToSequence" and node.output[0] in sequence_outputs:
            rewritten.extend(replacements[node.output[0]])
        elif node.op_type == "SequenceAt" and node.input[0] in sequence_outputs:
            if len(node.input) != 2 or len(node.output) != 1:
                raise ValueError(f"Unsupported SequenceAt interface: {node.name}")
            index = constant_ints(node.input[1], producers, initializers, source.parent)
            if index.ndim != 0 or not 0 <= int(index) < len(sequence_outputs[node.input[0]]):
                raise ValueError(f"SequenceAt index must be a static in-range scalar: {node.name}")
            rewritten.append(helper.make_node(
                "Identity", [sequence_outputs[node.input[0]][int(index)]], list(node.output),
                name=unique(f"{node.name}_tensor_identity"),
            ))
        elif node.op_type == "Trilu" and node.domain in ("", "ai.onnx"):
            if len(node.input) not in (1, 2) or len(node.output) != 1:
                raise ValueError(f"Unsupported Trilu interface: {node.name}")
            attributes = {attribute.name: helper.get_attribute_value(attribute)
                          for attribute in node.attribute}
            if set(attributes) - {"upper"} or attributes.get("upper", 1) not in (0, 1):
                raise ValueError(f"Unsupported Trilu attributes: {node.name}")
            k = 0
            if len(node.input) == 2:
                diagonal = constant_ints(node.input[1], producers, initializers, source.parent)
                if diagonal.ndim != 0:
                    raise ValueError(f"Trilu diagonal must be a static scalar: {node.name}")
                k = int(diagonal)
            shape, dtype = static_trilu_shape(node.input[0], value_info)
            mask = np.ones(shape, dtype=np.bool_)
            mask = np.triu(mask, k=k) if attributes.get("upper", 1) else np.tril(mask, k=k)
            mask_name = unique(f"{node.name}_mask")
            rewritten.append(helper.make_node(
                "Constant", [], [mask_name], value=numpy_helper.from_array(mask),
                name=unique(f"{node.name}_mask_constant"),
            ))
            if dtype is np.bool_:
                rewritten.append(helper.make_node(
                    "And", [mask_name, node.input[0]], list(node.output),
                    name=unique(f"{node.name}_and"),
                ))
            else:
                zero_name = unique(f"{node.name}_zero")
                rewritten.extend([
                    helper.make_node(
                        "Constant", [], [zero_name],
                        value=numpy_helper.from_array(np.array(0, dtype=dtype)),
                        name=unique(f"{node.name}_zero_constant"),
                    ),
                    helper.make_node(
                        "Where", [mask_name, node.input[0], zero_name], list(node.output),
                        name=unique(f"{node.name}_where"),
                    ),
                ])
            trilu_count += 1
        else:
            rewritten.append(node)
    if not sequence_count and not trilu_count:
        raise ValueError("No supported sequence or Trilu nodes found")
    del graph.node[:]
    graph.node.extend(rewritten)
    retained_value_info = [value for value in graph.value_info
                           if value.name not in sequence_outputs]
    del graph.value_info[:]
    graph.value_info.extend(retained_value_info)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{destination.name}.",
                                              suffix=".tmp", dir=destination.parent)
    os.close(descriptor)
    try:
        onnx.save(model, temporary)
        onnx.checker.check_model(temporary)
        os.link(temporary, destination)
    finally:
        os.unlink(temporary)
    return {"source": str(source), "source_sha256": sha256(source),
            "output": str(destination), "output_sha256": sha256(destination),
            "rewritten_sequences": sequence_count,
            "rewritten_trilu": trilu_count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(rewrite(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
