"""Make a floating SenseVoice graph from the local quantized ONNX weights.

Weight quantization is inverted using its stored scales and zero points. Dynamic
activation quantization is removed. This does not recover the original FP32
checkpoint, and must be evaluated against the INT8 CPU model before deployment.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

SOURCE = Path("/root/models/sensevoice/model.int8.onnx")
OUTPUT = Path("/root/models/sensevoice-ascend310b1")


def main(source=SOURCE, output=OUTPUT):
    source = Path(source)
    output = Path(output)
    model = onnx.load(source)
    producers = {out: node for node in model.graph.node for out in node.output}
    consumers = {}
    for node in model.graph.node:
        for value in node.input:
            consumers.setdefault(value, []).append(node)
    weights = {tensor.name: tensor for tensor in model.graph.initializer}
    replacements, new_weights = {}, []
    for node in model.graph.node:
        if node.op_type != "MatMulInteger":
            continue
        quant = producers[node.input[0]]
        assert quant.op_type == "DynamicQuantizeLinear"
        (cast,) = consumers[node.output[0]]
        assert cast.op_type == "Cast"
        (scaled,) = consumers[cast.output[0]]
        assert scaled.op_type == "Mul"
        (scale_name,) = [x for x in scaled.input if x != cast.output[0]]
        scales = producers[scale_name]
        assert scales.op_type == "Mul"
        (weight_scale,) = [x for x in scales.input if x != quant.output[1]]
        q = numpy_helper.to_array(weights[node.input[1]]).astype(np.float32)
        zero = numpy_helper.to_array(weights[node.input[3]]).astype(np.float32)
        scale = numpy_helper.to_array(weights[weight_scale]).astype(np.float32)
        restored = (q - zero) * scale
        name = node.input[1] + "_dequantized"
        new_weights.append(numpy_helper.from_array(restored, name))
        replacements[scaled.name] = helper.make_node(
            "MatMul",
            [quant.input[0], name],
            list(scaled.output),
            name=node.name + "_float",
        )
    assert len(replacements) == 281, len(replacements)
    nodes = [replacements.get(n.name, n) for n in model.graph.node]
    # The mask spans the padded tensor, while its comparison uses true lengths.
    mask_max = [n for n in nodes if n.name == "/encoder/ReduceMax"]
    assert len(mask_max) == 1 and mask_max[0].op_type == "ReduceMax"
    extra = [
        helper.make_node("Shape", ["x"], ["padded_shape"]),
        helper.make_node(
            "Constant",
            [],
            ["time_axis"],
            value=numpy_helper.from_array(np.array(1, np.int64)),
        ),
        helper.make_node(
            "Gather", ["padded_shape", "time_axis"], ["padded_frames"], axis=0
        ),
        helper.make_node(
            "Constant",
            [],
            ["prompt_frames"],
            value=numpy_helper.from_array(np.array(4, np.int64)),
        ),
        helper.make_node(
            "Add", ["padded_frames", "prompt_frames"], list(mask_max[0].output)
        ),
    ]
    nodes = [
        part for node in nodes for part in (extra if node is mask_max[0] else [node])
    ]
    needed = {o.name for o in model.graph.output}
    kept = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            kept.append(node)
            needed.update(node.input)
    kept.reverse()
    del model.graph.node[:]
    model.graph.node.extend(kept)
    kept_weights = [
        w for w in [*model.graph.initializer, *new_weights] if w.name in needed
    ]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_weights)
    del model.graph.value_info[:]
    assert not any(
        n.op_type in {"MatMulInteger", "DynamicQuantizeLinear"} for n in kept
    )
    onnx.checker.check_model(model)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "model.dequantized.onnx"
    onnx.save(model, path)
    metadata = {p.key: p.value for p in model.metadata_props}
    (output / "frontend.json").write_text(json.dumps(metadata, indent=2))
    provenance = {
        "source": str(source),
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "transformation": "dequantized INT8 weights, removed activation quantization",
        "recovered_original_fp32": False,
        "mask_extent": "padded x time dimension plus four prompt frames; true length mask retained",
        "converted_matmuls": len(replacements),
        "output": str(path),
        "output_bytes": path.stat().st_size,
    }
    (output / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2), flush=True)


if __name__ == "__main__":
    main()
