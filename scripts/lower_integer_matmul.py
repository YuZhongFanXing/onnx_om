#!/usr/bin/env python3
"""Expand scalar-quantized ONNX integer matmuls into floating arithmetic."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def lower(source, destination):
    source, destination = Path(source), Path(destination)
    weights_file = destination.with_name(destination.name + ".data")
    if destination.exists() or weights_file.exists():
        raise FileExistsError(destination if destination.exists() else weights_file)
    model = onnx.load(str(source))
    constants = {item.name: item for item in model.graph.initializer}
    quant_outputs = {name for node in model.graph.node if node.op_type == "QuantizeLinear"
                     for name in node.output}
    consumers = {name: [] for name in quant_outputs}
    for node in model.graph.node:
        for name in node.input:
            if name in consumers:
                consumers[name].append(node.op_type)
    if any(name == value.name for value in model.graph.output for name in quant_outputs):
        raise ValueError("Quantized graph outputs cannot change type")
    if any(not uses or any(op != "MatMulInteger" for op in uses)
           for uses in consumers.values()):
        raise ValueError("QuantizeLinear outputs must feed only MatMulInteger")
    quant_initializers = {name for node in model.graph.node
                          if node.op_type in ("QuantizeLinear", "MatMulInteger")
                          for name in node.input if name in constants
                          and constants[name].data_type in (TensorProto.INT8, TensorProto.UINT8)}
    for node in model.graph.node:
        if node.op_type not in ("QuantizeLinear", "MatMulInteger") and any(
                name in quant_initializers for name in node.input):
            raise ValueError("Quantized initializers have consumers outside lowered operators")
    names = {name for node in model.graph.node for name in (*node.input, *node.output)}
    names.update(value.name for value in model.graph.input)
    names.update(constants)
    rewritten = []
    counts = {"QuantizeLinear": 0, "MatMulInteger": 0}

    def fresh(base):
        candidate = base
        index = 0
        while candidate in names:
            index += 1
            candidate = f"{base}_{index}"
        names.add(candidate)
        return candidate

    for index, node in enumerate(model.graph.node):
        if node.domain or node.op_type not in counts:
            rewritten.append(node)
            continue
        prefix = f"__lower_quant_{index}"
        if node.op_type == "QuantizeLinear":
            if len(node.input) != 3 or any(name not in constants for name in node.input[1:]):
                raise ValueError("QuantizeLinear needs constant scalar quantization parameters")
            scale = numpy_helper.to_array(constants[node.input[1]])
            zero = numpy_helper.to_array(constants[node.input[2]])
            if scale.size != 1 or zero.size != 1 or zero.dtype not in (np.uint8, np.int8):
                raise ValueError("Only scalar INT8/UINT8 QuantizeLinear is supported")
            if any(attribute.name == "axis" for attribute in node.attribute):
                raise ValueError("Per-axis QuantizeLinear is not supported")
            bounds = (0, 255) if zero.dtype == np.uint8 else (-128, 127)
            low = fresh(prefix + "_low")
            high = fresh(prefix + "_high")
            constants[low] = numpy_helper.from_array(np.array(bounds[0], np.float32), low)
            constants[high] = numpy_helper.from_array(np.array(bounds[1], np.float32), high)
            divided, rounded, zero_float, shifted, clipped = [
                fresh(prefix + "_" + suffix) for suffix in
                ("divided", "rounded", "zero_float", "shifted", "clipped")]
            rewritten.extend((
                helper.make_node("Div", [node.input[0], node.input[1]], [divided]),
                helper.make_node("Round", [divided], [rounded]),
                helper.make_node("Cast", [node.input[2]], [zero_float], to=TensorProto.FLOAT),
                helper.make_node("Add", [rounded, zero_float], [shifted]),
                helper.make_node("Clip", [shifted, low, high], [clipped]),
                helper.make_node("Identity", [clipped], list(node.output)),
            ))
        else:
            if not 2 <= len(node.input) <= 4:
                raise ValueError("MatMulInteger must have two to four inputs")
            for name in node.input[2:]:
                if name and (name not in constants or
                             numpy_helper.to_array(constants[name]).size != 1):
                    raise ValueError("MatMulInteger needs constant scalar zero points")
            centered = []
            for position in (0, 1):
                value = fresh(prefix + f"_input_{position}")
                rewritten.append(helper.make_node("Cast", [node.input[position]], [value],
                                                  to=TensorProto.FLOAT))
                if len(node.input) > position + 2 and node.input[position + 2]:
                    zero = fresh(prefix + f"_zero_{position}")
                    result = fresh(prefix + f"_centered_{position}")
                    rewritten.append(helper.make_node("Cast", [node.input[position + 2]], [zero],
                                                      to=TensorProto.FLOAT))
                    rewritten.append(helper.make_node("Sub", [value, zero], [result]))
                    value = result
                centered.append(value)
            product = fresh(prefix + "_product")
            rounded = fresh(prefix + "_rounded")
            rewritten.extend((
                helper.make_node("MatMul", centered, [product]),
                helper.make_node("Round", [product], [rounded]),
                helper.make_node("Cast", [rounded], list(node.output), to=TensorProto.INT32),
            ))
        counts[node.op_type] += 1
    if not any(counts.values()):
        raise ValueError("No QuantizeLinear or MatMulInteger nodes found")
    if any(node.op_type in counts for node in rewritten):
        raise ValueError("Quantized operators remain in the graph")
    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    for name in quant_initializers:
        array = numpy_helper.to_array(constants[name]).astype(np.float32)
        constants[name] = numpy_helper.from_array(array, name)
    del model.graph.initializer[:]
    model.graph.initializer.extend(constants.values())
    for value in (*model.graph.value_info, *model.graph.input):
        if value.name in quant_outputs:
            value.type.tensor_type.elem_type = TensorProto.FLOAT
    try:
        onnx.save_model(model, str(destination), save_as_external_data=True,
                        all_tensors_to_one_file=True, location=weights_file.name,
                        size_threshold=0)
        onnx.checker.check_model(str(destination))
    except BaseException:
        destination.unlink(missing_ok=True)
        weights_file.unlink(missing_ok=True)
        raise
    return {"source": str(source), "destination": str(destination), "lowered": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(lower(args.source, args.destination), indent=2))


if __name__ == "__main__":
    main()
