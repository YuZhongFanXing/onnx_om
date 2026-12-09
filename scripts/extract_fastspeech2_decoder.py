#!/usr/bin/env python3
"""Export the fixed-frame Mel decoder from the supported Sopho FastSpeech2 graph."""

import argparse
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper
import numpy as np

CUT_NAME = "/Add_1_output_0"
SOURCE_OUTPUT = "mel"
HIDDEN_SIZE = 256
MEL_BINS = 80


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
    if CUT_NAME not in producers or producers[CUT_NAME].op_type != "Add":
        raise ValueError("Unsupported FastSpeech2 exporter: decoder boundary is absent")
    if SOURCE_OUTPUT not in {value.name for value in model.graph.output}:
        raise ValueError("Unsupported FastSpeech2 exporter: mel output is absent")
    initializers = {value.name: value for value in model.graph.initializer}
    needed = {SOURCE_OUTPUT}
    kept = []
    for node in reversed(model.graph.node):
        if not needed.intersection(node.output):
            continue
        kept.append(node)
        needed.update(name for name in node.input if name and name != CUT_NAME)
    unknown = needed - set(initializers) - set(producers)
    if unknown:
        raise ValueError(f"Decoder depends on other runtime inputs: {sorted(unknown)}")
    kept.reverse()
    if CUT_NAME not in {name for node in kept for name in node.input}:
        raise ValueError("Decoder boundary is not connected to mel")
    axes = "__decoder_batch_axis"
    if axes in needed:
        raise ValueError("Reserved decoder axis name already exists")
    inputs = [helper.make_tensor_value_info("decoder_state", TensorProto.FLOAT,
                                            [1, frames, HIDDEN_SIZE])]
    outputs = [helper.make_tensor_value_info("mel", TensorProto.FLOAT,
                                             [1, frames, MEL_BINS])]
    graph = helper.make_graph(
        [helper.make_node("Identity", ["decoder_state"], [CUT_NAME]),
         *kept[:-1],
         onnx.NodeProto().FromString(kept[-1].SerializeToString()),
         helper.make_node("Unsqueeze", ["__decoder_mel", axes], ["mel"])],
        "fastspeech2_fixed_mel_decoder",
        inputs,
        outputs,
        [value for value in model.graph.initializer if value.name in needed]
        + [numpy_helper.from_array(np.array([0], dtype=np.int64), axes)],
    )
    for index, name in enumerate(graph.node[-2].output):
        if name == SOURCE_OUTPUT:
            graph.node[-2].output[index] = "__decoder_mel"
    extracted = helper.make_model(graph, opset_imports=model.opset_import)
    extracted.ir_version = model.ir_version
    onnx.checker.check_model(extracted)
    onnx.save(extracted, str(destination))
    return {"source": str(source), "source_sha256": sha256(source),
            "output": str(destination), "output_sha256": sha256(destination),
            "input_shape": [1, frames, HIDDEN_SIZE], "output_shape": [1, frames, MEL_BINS],
            "boundary": CUT_NAME}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--frames", type=int, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = extract(args.source.resolve(), args.output.resolve(), args.frames)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
