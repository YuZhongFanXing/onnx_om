#!/usr/bin/env python3
"""Show the ONNX inputs needed to choose an ATC input_shape."""

import argparse
import sys
from pathlib import Path

import onnx
from google.protobuf.message import DecodeError


def describe_dimension(dimension):
    if dimension.HasField("dim_value"):
        return str(dimension.dim_value), str(dimension.dim_value)
    if dimension.HasField("dim_param"):
        return dimension.dim_param, f"<{dimension.dim_param}>"
    return "?", "<?>"


def validate_input_shape(inputs, value):
    """Check a static ATC shape without changing the ONNX graph."""
    tensors = {item.name: item.type.tensor_type for item in inputs}
    if not value:
        dynamic = [name for name, tensor in tensors.items()
                   if not tensor.HasField("shape") or any(
                       not dim.HasField("dim_value") or dim.dim_value <= 0
                       for dim in tensor.shape.dim)]
        if dynamic:
            raise ValueError(
                "INPUT_SHAPE is required for dynamic inputs: " + ", ".join(dynamic)
                + ". Replace the template placeholders with positive integers."
            )
        return
    shapes = {}
    for entry in value.split(";"):
        name, separator, dimensions = entry.strip().partition(":")
        if not separator or name not in tensors:
            raise ValueError(f"Unknown input name or invalid shape entry: {entry!r}")
        if name in shapes:
            raise ValueError(f"Duplicate input name: {name}")
        try:
            shape = [int(part) for part in dimensions.split(",")]
        except ValueError:
            raise ValueError(f"Input {name}: dimensions must be positive integers") from None
        if any(dim <= 0 for dim in shape):
            raise ValueError(f"Input {name}: dimensions must be positive integers")
        shapes[name] = shape
    required = {name for name, tensor in tensors.items()
                if not tensor.HasField("shape") or tensor.shape.dim}
    missing = required - shapes.keys()
    if missing:
        raise ValueError("Missing input shapes: " + ", ".join(sorted(missing)))
    symbols = {}
    for name, shape in shapes.items():
        tensor = tensors[name]
        if not tensor.HasField("shape"):
            continue
        dimensions = tensor.shape.dim
        if len(shape) != len(dimensions):
            raise ValueError(f"Input {name}: expected {len(dimensions)} dimensions, got {len(shape)}")
        for index, (actual, dimension) in enumerate(zip(shape, dimensions)):
            if dimension.HasField("dim_value") and actual != dimension.dim_value:
                raise ValueError(
                    f"Input {name}, dimension {index}: expected {dimension.dim_value}, got {actual}"
                )
            if dimension.HasField("dim_param") and dimension.dim_param:
                symbol = dimension.dim_param
                if symbol in symbols and symbols[symbol] != actual:
                    raise ValueError(f"Symbolic dimension {symbol}: inconsistent sizes across inputs")
                symbols[symbol] = actual


def default_input_shape(inputs):
    if len(inputs) != 1 or inputs[0].name != "input_ids":
        return ""
    tensor = inputs[0].type.tensor_type
    if tensor.elem_type != onnx.TensorProto.INT64 or not tensor.HasField("shape"):
        return ""
    dimensions = tensor.shape.dim
    if len(dimensions) != 2:
        return ""
    batch, tokens = dimensions
    if batch.HasField("dim_value") and batch.dim_value != 1:
        return ""
    token_count = tokens.dim_value if tokens.HasField("dim_value") else 128
    if token_count <= 0:
        return ""
    return f"input_ids:1,{token_count}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="ONNX model path")
    parser.add_argument(
        "--input-shape", default=None,
        help="Validate a complete static ATC shape; an empty value requires a static ONNX",
    )
    parser.add_argument("--resolve-default-shape", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model-family", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    try:
        model = onnx.load(str(args.model), load_external_data=False)
    except (OSError, DecodeError) as exc:
        parser.exit(1, f"Cannot read ONNX model: {exc}\n")

    initializers = {item.name for item in model.graph.initializer}
    inputs = [item for item in model.graph.input if item.name not in initializers]
    if not inputs:
        parser.exit(1, "ONNX model has no graph inputs.\n")

    if args.model_family:
        names = {v.name for v in inputs}
        signatures = [set('x x_length language text_norm'.split()),
                      set('speech speech_lengths language textnorm'.split()), {'x', 'prompt'}]
        metadata = {p.key: p.value for p in model.metadata_props}
        family = 'sensevoice' if names in signatures or metadata.get('model_type') == 'sense_voice_ctc' else 'generic'
        print(family)
        return 0

    if args.resolve_default_shape:
        shape = default_input_shape(inputs)
        print(shape)
        return 0

    opsets = ", ".join(
        f"{entry.domain or 'ai.onnx'}:{entry.version}"
        for entry in model.opset_import
    )
    print(f"ONNX: {args.model}")
    print(f"Opset: {opsets}")
    print("Inputs:")
    shape_parts = []
    for item in inputs:
        if not item.type.HasField("tensor_type"):
            parser.exit(1, f"Unsupported non-tensor input: {item.name}\n")
        tensor = item.type.tensor_type
        dtype = onnx.TensorProto.DataType.Name(tensor.elem_type)
        dimensions = [describe_dimension(dim) for dim in tensor.shape.dim]
        display = ",".join(dim[0] for dim in dimensions)
        print(f"  {item.name}: {dtype} [{display}]")
        if dimensions:
            shape_parts.append(
                f"{item.name}:{','.join(dim[1] for dim in dimensions)}"
            )
    print("Input shape template: " + ";".join(shape_parts))
    if args.input_shape is not None:
        try:
            validate_input_shape(inputs, args.input_shape)
        except ValueError as exc:
            parser.exit(2, f"Invalid INPUT_SHAPE: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
