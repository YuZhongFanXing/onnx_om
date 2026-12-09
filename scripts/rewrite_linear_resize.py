#!/usr/bin/env python3
"""Rewrite supported 1D linear Resize nodes as equivalent singleton-height 2D Resize."""

import argparse
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def constant_ints(name, producers, initializers):
    tensor = initializers.get(name)
    if tensor is None:
        node = producers.get(name)
        if node is None or node.op_type != "Constant":
            return None
        values = [a.t for a in node.attribute if a.name == "value" and a.type == a.TENSOR]
        if len(values) != 1:
            return None
        tensor = values[0]
    if tensor.data_type not in (TensorProto.INT32, TensorProto.INT64) or len(tensor.dims) > 1:
        return None
    if not tensor.dims or tensor.dims[0] > 4:
        return None
    return numpy_helper.to_array(tensor).tolist()


def check_sizes(node, producers, initializers, inferred):
    if len(node.input) != 4 or node.input[1] or node.input[2] or not node.input[3]:
        raise ValueError(f"{node.name}: only sizes-based Resize is supported")
    concat = producers.get(node.input[3])
    if concat is None or concat.op_type != "Concat" or len(concat.input) != 2:
        raise ValueError(f"{node.name}: sizes must concatenate source prefix and target length")
    if next((a.i for a in concat.attribute if a.name == "axis"), None) != 0:
        raise ValueError(f"{node.name}: sizes Concat must use axis 0")
    prefix = producers.get(concat.input[0])
    if prefix is None or prefix.op_type != "Slice" or len(prefix.input) not in (4, 5):
        raise ValueError(f"{node.name}: sizes prefix must be a Slice of Shape(data)")
    shape = producers.get(prefix.input[0])
    if (shape is None or shape.op_type != "Shape" or list(shape.input) != [node.input[0]]
            or shape.attribute):
        raise ValueError(f"{node.name}: sizes prefix must come from this Resize input")
    expected = ([0], [2], [0], [1])
    actual = [constant_ints(name, producers, initializers) for name in prefix.input[1:]]
    if actual != list(expected[: len(actual)]):
        raise ValueError(f"{node.name}: sizes prefix must select the first two dimensions")
    length = inferred.get(concat.input[1])
    if length is None or [d.dim_value for d in length.type.tensor_type.shape.dim] != [1]:
        raise ValueError(f"{node.name}: target length must be a one-element tensor")
    return concat


def rewrite(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    weights = destination.with_name(destination.name + ".weights")
    if source == destination or destination.exists() or weights.exists():
        raise FileExistsError("Choose a new output path; existing models are never overwritten")
    model = onnx.load(str(source))
    onnx.checker.check_model(model)
    opset = next((entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx")), 0)
    if opset < 13:
        raise ValueError("Resize rewrite requires ONNX opset 13 or newer")
    inferred_model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    inferred = {value.name: value for value in
                [*inferred_model.graph.input, *inferred_model.graph.value_info,
                 *inferred_model.graph.output]}
    producers = {name: node for node in model.graph.node for name in node.output if name}
    initializers = {value.name: value for value in model.graph.initializer}
    used = {name for node in model.graph.node for name in [*node.input, *node.output] if name}
    used.update(value.name for value in model.graph.input)
    used.update(value.name for value in model.graph.output)
    used.update(initializers)

    def unique(label):
        candidate = label
        counter = 1
        while candidate in used:
            candidate = f"{label}_{counter}"
            counter += 1
        used.add(candidate)
        return candidate

    rewritten = []
    count = 0
    for node in model.graph.node:
        if node.op_type != "Resize":
            rewritten.append(node)
            continue
        attributes = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if attributes.get("mode") != b"linear" or attributes.get("coordinate_transformation_mode") != b"half_pixel":
            raise ValueError(f"{node.name}: only linear/half_pixel Resize is supported")
        if set(attributes) - {"mode", "coordinate_transformation_mode", "cubic_coeff_a", "nearest_mode"}:
            raise ValueError(f"{node.name}: unsupported Resize attributes")
        data = inferred.get(node.input[0])
        if data is None or len(data.type.tensor_type.shape.dim) != 3 or data.type.tensor_type.elem_type not in (
            TensorProto.FLOAT, TensorProto.FLOAT16
        ):
            raise ValueError(f"{node.name}: Resize input must be rank-3 FP32/FP16")
        concat = check_sizes(node, producers, initializers, inferred)
        tag = unique(f"{node.name or 'resize'}_4d")
        axes, one = unique(tag + "_axes"), unique(tag + "_one")
        expanded, sizes, resized = (unique(tag + suffix) for suffix in
                                    ("_expanded", "_sizes", "_resized"))
        rewritten.extend(
            [
                helper.make_node("Constant", [], [axes], value=helper.make_tensor(axes, TensorProto.INT64, [1], [2])),
                helper.make_node("Constant", [], [one], value=helper.make_tensor(one, TensorProto.INT64, [1], [1])),
                helper.make_node("Unsqueeze", [node.input[0], axes], [expanded]),
                helper.make_node("Concat", [concat.input[0], one, concat.input[1]], [sizes], axis=0),
                helper.make_node("Resize", [expanded, "", "", sizes], [resized], **attributes),
                helper.make_node("Squeeze", [resized, axes], list(node.output)),
            ]
        )
        count += 1
    if count == 0:
        raise ValueError("No supported rank-3 linear Resize nodes found")
    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(destination), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=weights.name, size_threshold=1024)
    return {"source": str(source), "source_sha256": sha256(source),
            "output": str(destination), "output_sha256": sha256(destination),
            "rewritten_resize_nodes": count,
            "external_weights": str(weights) if weights.exists() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(rewrite(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
