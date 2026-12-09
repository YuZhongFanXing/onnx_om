#!/usr/bin/env python3
"""Replace CastLike with Cast when ONNX infers every target tensor type."""

import argparse
import hashlib
import json
import os
import tempfile
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def external_locations(model):
    locations = set()
    for tensor in model.graph.initializer:
        if tensor.data_location == TensorProto.EXTERNAL:
            location = next((item.value for item in tensor.external_data
                             if item.key == "location"), None)
            if not location:
                raise ValueError(f"External tensor has no location: {tensor.name}")
            locations.add(location)
    return sorted(locations)


def rewrite(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or destination.exists():
        raise FileExistsError("Choose a new ONNX path; source and existing files are never overwritten")
    if source.suffix != ".onnx" or destination.suffix != ".onnx":
        raise ValueError("Source and output must be .onnx files")
    onnx.checker.check_model(str(source))
    model = onnx.load(str(source), load_external_data=False)
    locations = external_locations(model)
    if locations and destination.parent != source.parent:
        raise ValueError("Keep the rewritten ONNX beside its external weight files")
    for location in locations:
        if not (source.parent / location).is_file():
            raise FileNotFoundError(source.parent / location)

    opset = next((item.version for item in model.opset_import
                  if item.domain in ("", "ai.onnx")), 0)
    if opset < 15:
        raise ValueError("CastLike requires ONNX opset 15 or newer")
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    types = {value.name: value.type.tensor_type.elem_type
             for value in [*inferred.graph.input, *inferred.graph.value_info,
                           *inferred.graph.output]
             if value.type.HasField("tensor_type") and value.type.tensor_type.elem_type}
    types.update({tensor.name: tensor.data_type for tensor in inferred.graph.initializer})

    count = 0
    target_types = Counter()
    for node in model.graph.node:
        if node.op_type != "CastLike":
            continue
        if (node.domain not in ("", "ai.onnx") or len(node.input) != 2
                or len(node.output) != 1 or node.attribute or not all(node.input)):
            raise ValueError(f"Unsupported CastLike interface: {node.name}")
        target_type = types.get(node.input[1])
        if target_type is None:
            raise ValueError(f"CastLike target type cannot be proven: {node.name}")
        node.op_type = "Cast"
        del node.input[1:]
        node.attribute.append(helper.make_attribute("to", target_type))
        target_types[TensorProto.DataType.Name(target_type)] += 1
        count += 1
    if not count:
        raise ValueError("No CastLike nodes found")

    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=destination.stem + ".", suffix=".onnx",
                                dir=destination.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        onnx.save_model(model, str(temporary))
        onnx.checker.check_model(str(temporary))
        os.link(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {
        "source": str(source), "source_sha256": sha256(source),
        "output": str(destination), "output_sha256": sha256(destination),
        "rewritten_castlike_nodes": count,
        "target_types": dict(sorted(target_types.items())),
        "external_data": [str(source.parent / location) for location in locations],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(rewrite(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
