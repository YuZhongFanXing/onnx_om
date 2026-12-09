#!/usr/bin/env python3
"""Wrap the supported Sopho HiFiGAN export with rank-3 Mel and waveform I/O."""

import argparse
import hashlib
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wrap(source, destination):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    weights = destination.with_name(destination.name + ".weights")
    if source == destination or destination.exists() or weights.exists():
        raise FileExistsError("Choose a new output path; existing models are never overwritten")
    model = onnx.load(str(source))
    onnx.checker.check_model(model)
    graph = model.graph
    opset = next((entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx")), 0)
    if not 9 <= opset <= 12:
        raise ValueError("Sopho wrapper requires ONNX opset 9 through 12")
    if len(graph.input) != 1 or len(graph.output) != 1:
        raise ValueError("Expected one Sopho logmel input and one waveform output")
    source_input, source_output = graph.input[0], graph.output[0]
    input_dims = source_input.type.tensor_type.shape.dim
    output_dims = source_output.type.tensor_type.shape.dim
    if (source_input.name != "logmel" or source_input.type.tensor_type.elem_type != TensorProto.FLOAT
            or len(input_dims) != 2 or input_dims[1].dim_value != 80):
        raise ValueError("Expected Sopho FP32 logmel input [frames,80]")
    if (source_output.name != "transpose_103.tmp_0"
            or source_output.type.tensor_type.elem_type != TensorProto.FLOAT
            or len(output_dims) != 2 or output_dims[1].dim_value != 1):
        raise ValueError("Expected Sopho FP32 waveform output [samples,1]")
    producers = {name: node for node in graph.node for name in node.output if name}
    if producers.get(source_output.name) is None or producers[source_output.name].op_type != "Cast":
        raise ValueError("Expected Sopho waveform Cast output")
    used = {name for node in graph.node for name in [*node.input, *node.output] if name}
    used.update(value.name for value in graph.initializer)
    used.update(node.name for node in graph.node if node.name)
    if "mel" in used or "waveform" in used:
        raise ValueError("Public mel/waveform names conflict with the source graph")

    def unique(base):
        name = base
        index = 1
        while name in used:
            name = f"{base}_{index}"
            index += 1
        used.add(name)
        return name

    squeezed, transposed = unique("wrap_mel_2d"), unique("wrap_wave_2d")
    mel_squeeze = helper.make_node("Squeeze", ["mel"], [squeezed], axes=[0],
                                   name=unique("WrapMelSqueeze"))
    mel_transpose = helper.make_node("Transpose", [squeezed], ["logmel"], perm=[1, 0],
                                     name=unique("WrapMelTranspose"))
    wave_transpose = helper.make_node("Transpose", [source_output.name], [transposed],
                                      perm=[1, 0], name=unique("WrapWaveTranspose"))
    wave_unsqueeze = helper.make_node("Unsqueeze", [transposed], ["waveform"], axes=[0],
                                      name=unique("WrapWaveUnsqueeze"))
    nodes = [mel_squeeze, mel_transpose, *graph.node, wave_transpose, wave_unsqueeze]
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.input[:]
    del graph.output[:]
    graph.input.append(helper.make_tensor_value_info("mel", TensorProto.FLOAT, [1, 80, "frames"]))
    graph.output.append(helper.make_tensor_value_info("waveform", TensorProto.FLOAT, [1, 1, "samples"]))
    onnx.checker.check_model(model)
    destination.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(model, str(destination), save_as_external_data=True,
                    all_tensors_to_one_file=True, location=weights.name, size_threshold=1024)
    return {"source": str(source), "source_sha256": sha256(source),
            "output": str(destination), "output_sha256": sha256(destination),
            "external_weights": str(weights) if weights.exists() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(wrap(args.source, args.output), indent=2))


if __name__ == "__main__":
    main()
