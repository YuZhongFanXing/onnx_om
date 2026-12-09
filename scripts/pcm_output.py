"""Move a terminal float-to-INT16 PCM conversion outside a waveform OM."""

import math
from pathlib import Path

import onnx
from onnx import TensorProto, numpy_helper

from scripts.extract_subgraph import extract


WAVE_NAMES = {"audio", "output_audio", "wave", "waveform", "wav"}


def _scalar(node):
    if node is None or node.op_type != "Constant":
        return None
    attributes = [attribute for attribute in node.attribute if attribute.name == "value"
                  and attribute.type == onnx.AttributeProto.TENSOR]
    if len(attributes) != 1:
        return None
    value = numpy_helper.to_array(attributes[0].t)
    return float(value.item()) if value.size == 1 else None


def analyze(model):
    """Identify an unambiguous terminal PCM conversion, or return None."""
    if len(model.graph.output) != 1:
        return None
    output = model.graph.output[0]
    if (output.name.lower() not in WAVE_NAMES or not output.type.HasField("tensor_type")
            or output.type.tensor_type.elem_type != TensorProto.INT16):
        return None
    dims = output.type.tensor_type.shape.dim
    if len(dims) not in (2, 3) or (len(dims) == 3 and
            (not dims[1].HasField("dim_value") or dims[1].dim_value != 1)):
        return None
    producers = {name: node for node in model.graph.node for name in node.output if name}
    cast = producers.get(output.name)
    if (cast is None or cast.op_type != "Cast" or len(cast.input) != 1
            or len(cast.output) != 1 or
            not any(attribute.name == "to" and attribute.i == TensorProto.INT16
                    for attribute in cast.attribute)):
        return None
    cut = cast.input[0]
    scale = None
    multiply = producers.get(cut)
    if multiply is not None and multiply.op_type == "Mul" and len(multiply.input) == 2:
        constants = {value.name: numpy_helper.to_array(value)
                     for value in model.graph.initializer if value.name in multiply.input
                     and value.data_location != TensorProto.EXTERNAL}
        options = []
        for position, name in enumerate(multiply.input):
            value = (_scalar(producers.get(name)) if name in producers else
                     float(constants[name].item()) if name in constants
                     and constants[name].size == 1 else None)
            if value is not None and math.isfinite(value) and value > 0:
                options.append((position, value))
        if len(options) == 1:
            position, scale = options[0]
            cut = multiply.input[1 - position]
    try:
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    except (ValueError, RuntimeError, onnx.shape_inference.InferenceError):
        return None
    types = {value.name: value.type.tensor_type.elem_type
             for value in (*inferred.graph.input, *inferred.graph.value_info,
                           *inferred.graph.output)
             if value.type.HasField("tensor_type")}
    if types.get(cut) != TensorProto.FLOAT:
        return None
    return {"source_output": output.name, "float_output": cut,
            "scale": scale, "cast": "int16"}


def split(source, destination):
    source, destination = Path(source), Path(destination)
    model = onnx.load(str(source), load_external_data=False)
    adapter = analyze(model)
    if adapter is None:
        raise ValueError("No supported terminal float-to-INT16 waveform conversion")
    weights = {value.name for value in model.graph.initializer}
    inputs = [value.name for value in model.graph.input if value.name not in weights]
    extraction = extract(source, destination, inputs, [adapter["float_output"]])
    return {**adapter, "extraction": extraction}
