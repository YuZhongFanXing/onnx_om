#!/usr/bin/env python3
"""Export the fixed-frame decoder from the supported Arabic FastPitch graph."""

import argparse
import copy
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper

EXPANDED = "/MatMul_output_0"
MASK = "/decoder/Unsqueeze_1_output_0"
OUTPUT = "mel_spec"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract(source, destination, frames):
    if frames <= 0:
        raise ValueError("frames must be positive")
    model = onnx.load(str(source), load_external_data=False)
    onnx.checker.check_model(str(source))
    producers = {name: node for node in model.graph.node for name in node.output if name}
    for name in (EXPANDED, MASK, OUTPUT):
        if name not in producers:
            raise ValueError(f"Unsupported FastPitch exporter: missing {name}")
    initializers = {value.name: value for value in model.graph.initializer}
    cuts = {EXPANDED, MASK}
    needed = {OUTPUT}
    kept = []
    for node in reversed(model.graph.node):
        if not needed.intersection(node.output):
            continue
        kept.append(copy.deepcopy(node))
        needed.update(name for name in node.input if name and name not in cuts)
    unknown = needed - set(initializers) - set(producers)
    if unknown:
        raise ValueError(f"Decoder depends on other runtime inputs: {sorted(unknown)}")
    kept.reverse()
    used_cuts = {name for node in kept for name in node.input} & cuts
    if used_cuts != cuts:
        raise ValueError(f"Decoder does not use both cut inputs: {sorted(cuts - used_cuts)}")
    graph = helper.make_graph(
        [
            helper.make_node("Identity", ["expanded_hidden"], [EXPANDED]),
            helper.make_node("Identity", ["valid_mask"], [MASK]),
            *kept,
        ],
        "fastpitch_fixed_mel_decoder",
        [
            helper.make_tensor_value_info("expanded_hidden", TensorProto.FLOAT, [1, frames, 384]),
            helper.make_tensor_value_info("valid_mask", TensorProto.BOOL, [1, frames, 1]),
        ],
        [helper.make_tensor_value_info(OUTPUT, TensorProto.FLOAT, [1, 80, frames])],
        [value for value in model.graph.initializer if value.name in needed],
    )
    extracted = helper.make_model(graph, opset_imports=model.opset_import)
    extracted.ir_version = model.ir_version
    onnx.checker.check_model(extracted)
    onnx.save(extracted, str(destination))
    return {"source": str(source), "source_sha256": sha256(source),
            "output": str(destination), "output_sha256": sha256(destination),
            "input_shapes": {"expanded_hidden": [1, frames, 384],
                             "valid_mask": [1, frames, 1]},
            "output_shape": [1, 80, frames], "boundary": sorted(cuts)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(extract(args.source.resolve(), args.output.resolve(), args.frames), indent=2))


if __name__ == "__main__":
    main()
