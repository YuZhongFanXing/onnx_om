#!/usr/bin/env python3
"""Propose audited component boundaries for a recognizable parallel TTS export."""

import argparse
import json
import sys
from pathlib import Path

import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.full_graph import HOST_OPS, HOST_STAGE_OPS, audit, component_nodes, sha256


def _unique(nodes, predicate, description):
    found = [(index, node) for index, node in enumerate(nodes) if predicate(node)]
    if len(found) != 1:
        raise ValueError(f"Expected one {description}; found {len(found)}")
    return found[0]


def _shape_if_missing(model, name, kind, dimensions):
    known = {value.name for value in (*model.graph.input, *model.graph.value_info,
                                      *model.graph.output)}
    return [] if name in known else [f"{name}:{kind}:{','.join(map(str, dimensions))}"]


def _runs(indices):
    runs = []
    for index in sorted(indices):
        if runs and runs[-1][-1] == index - 1:
            runs[-1].append(index)
        else:
            runs.append([index])
    return runs


def _landmarks(nodes, weights):
    producers = {name: index for index, node in enumerate(nodes)
                 for name in node.output if name}
    consumers = {}
    for index, node in enumerate(nodes):
        for name in node.input:
            consumers.setdefault(name, []).append(index)

    expanded = [(index, node) for index, node in enumerate(nodes)
                if node.op_type == "MatMul" and len(node.input) == 2
                and node.input[0] in producers
                and nodes[producers[node.input[0]]].op_type == "Softmax"]
    if not expanded:
        expanded = [(index, node) for index, node in enumerate(nodes)
                    if node.op_type == "MatMul" and len(node.input) == 2
                    and node.input[1] in producers
                    and any(nodes[child].op_type == "Transpose"
                            for child in consumers.get(node.output[0], []))]
    if len(expanded) != 1:
        raise ValueError(f"Expected one feature expansion MatMul; found {len(expanded)}")
    expanded_index, expanded_node = expanded[0]

    wave = [(index, node) for index, node in enumerate(nodes)
            if index > expanded_index and node.op_type == "Conv"
            and len(node.input) >= 2 and node.input[0] in producers
            and nodes[producers[node.input[0]]].op_type == "Transpose"
            and node.input[1] in weights
            and len(weights[node.input[1]].dims) >= 2
            and weights[node.input[1]].dims[1] > 1]
    if len(wave) != 1:
        raise ValueError(f"Expected one wave generator input Conv; found {len(wave)}")
    wave_index, wave_node = wave[0]
    mel_index = producers[wave_node.input[0]]

    constants = set(weights)
    constants.update(name for node in nodes
                     if node.op_type in {"Constant", "ConstantOfShape"}
                     for name in node.output)
    masks = [(index, node) for index, node in enumerate(nodes)
             if expanded_index < index < mel_index and node.op_type == "Sub"
             and any(name in constants for name in node.input)
             and any(child < mel_index for child in consumers.get(node.output[0], []))]
    if len(masks) != 1:
        raise ValueError(f"Expected one decoder mask Sub; found {len(masks)}")
    mask_index, mask_node = masks[0]
    return (expanded_index, expanded_node, mask_index, mask_node,
            mel_index, nodes[mel_index], wave_index, wave_node, producers, consumers)


def _shared_boolean_mask(nodes, mask_node, producers, consumers, expanded_index, mel_index):
    for name in mask_node.input:
        current = name
        while current in producers:
            node = nodes[producers[current]]
            if node.op_type == "Not":
                return current
            if node.op_type not in {"Cast", "Unsqueeze"} or not node.input:
                break
            current = node.input[0]
    candidates = [node.output[0] for node in nodes[:mel_index]
                  if node.op_type == "Not" and len(node.output) == 1
                  and any(expanded_index < child < mel_index
                          for child in consumers.get(node.output[0], []))]
    if len(candidates) != 1:
        raise ValueError(f"Expected one shared decoder mask; found {len(candidates)}")
    return candidates[0]


def _interface_roles(graph, initializers):
    inputs = [value for value in graph.input if value.name not in initializers]
    outputs = list(graph.output)
    if len(inputs) != 3 or len(outputs) != 3:
        raise ValueError("Expected three text-side inputs and three waveform-side outputs")

    def unique(values, dtype, rank, description):
        matches = [value.name for value in values if value.type.HasField("tensor_type")
                   and value.type.tensor_type.elem_type == dtype
                   and len(value.type.tensor_type.shape.dim) == rank]
        if len(matches) != 1:
            raise ValueError(f"Expected one {description}; found {len(matches)}")
        return matches[0]

    roles = {
        "tokens": unique(inputs, onnx.TensorProto.INT64, 2, "token input"),
        "lengths": unique(inputs, onnx.TensorProto.INT64, 1, "token length input"),
        "scales": unique(inputs, onnx.TensorProto.FLOAT, 1, "scale input"),
        "wave": unique(outputs, onnx.TensorProto.FLOAT, 2, "waveform output"),
        "wave_lengths": unique(outputs, onnx.TensorProto.INT64, 1, "waveform length output"),
        "durations": unique(outputs, onnx.TensorProto.INT64, 2, "duration output"),
    }
    scale = next(value for value in inputs if value.name == roles["scales"])
    dimensions = scale.type.tensor_type.shape.dim
    if dimensions[0].HasField("dim_value") and dimensions[0].dim_value != 3:
        raise ValueError("Scale input must have three values at the selected profile")
    return roles


def propose(source, tokens=128, frames=128):
    """Return a graph-derived candidate; reject other decoder layouts."""
    source = Path(source).resolve()
    if tokens < 1 or frames < 1:
        raise ValueError("Token and frame lengths must be positive")
    onnx.checker.check_model(str(source))
    model = onnx.load(str(source), load_external_data=False)
    graph = model.graph
    nodes = list(graph.node)
    initializers = {weight.name: weight for weight in graph.initializer}
    weights = dict(initializers)
    for node in nodes:
        if node.op_type == "Constant" and len(node.output) == 1:
            tensors = [attribute.t for attribute in node.attribute
                       if attribute.name == "value" and
                       attribute.type == onnx.AttributeProto.TENSOR]
            if len(tensors) == 1:
                weights[node.output[0]] = tensors[0]
    roles = _interface_roles(graph, initializers)
    if any(attribute.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
           for node in nodes for attribute in node.attribute):
        raise ValueError("Nested control flow needs a separate boundary strategy")
    (expanded_index, expanded_node, mask_index, mask_node, mel_index, mel_node,
     wave_index, wave_node, producers, consumers) = _landmarks(nodes, weights)
    if len(expanded_node.input) != 2 or len(expanded_node.output) != 1:
        raise ValueError("Unexpected feature upsampler interface")
    expanded = expanded_node.output[0]
    hidden = expanded_node.input[1]
    hidden_index, _ = _unique(nodes, lambda node: hidden in node.output,
                             "text encoder boundary")
    duration_nodes = [(index, node) for index, node in enumerate(nodes)
                      if hidden_index < index < expanded_index and node.op_type == "ReduceSum"]
    if len(duration_nodes) != 1 or not duration_nodes[0][1].input:
        raise ValueError("Could not identify the duration boundary")
    duration = duration_nodes[0][1].input[0]
    if len(mask_node.output) != 1:
        raise ValueError("Unexpected decoder mask interface")
    mask = mask_node.output[0]
    if len(wave_node.input) < 2 or wave_node.input[1] not in weights:
        raise ValueError("Wave generator channel width is not available")
    mel = wave_node.input[0]
    if (mel_node.op_type != "Transpose" or len(mel_node.attribute) != 1
            or mel_node.attribute[0].name != "perm"
            or list(mel_node.attribute[0].ints) not in ([0, 2, 1], [1, 2, 0])):
        raise ValueError("Decoder output layout differs from the supported parallel graph")
    transformer_layout = list(mel_node.attribute[0].ints) == [1, 2, 0]
    not_mask = None
    if transformer_layout:
        not_mask = _shared_boolean_mask(nodes, mask_node, producers, consumers,
                                        expanded_index, mel_index)
    if not (hidden_index < expanded_index < mask_index < mel_index < wave_index):
        raise ValueError("Component boundaries are not in the expected dataflow order")
    try:
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    except (ValueError, RuntimeError, onnx.shape_inference.InferenceError) as exc:
        raise ValueError("Could not infer the parallel component boundary types") from exc
    values = {value.name: value for value in (*inferred.graph.input, *inferred.graph.value_info,
                                             *inferred.graph.output)}
    if hidden not in values or duration not in values:
        raise ValueError("Text hidden or duration boundary has no inferred type")
    hidden_dims = values[hidden].type.tensor_type.shape.dim
    if (len(hidden_dims) != 3 or not hidden_dims[2].HasField("dim_value")
            or values[duration].type.tensor_type.elem_type != onnx.TensorProto.INT64):
        raise ValueError("Text hidden width or duration type cannot be proven")
    width = hidden_dims[2].dim_value
    wave_weight = weights[wave_node.input[1]]
    if len(wave_weight.dims) < 2:
        raise ValueError("Wave generator embedding has no input-channel dimension")
    mel_channels = wave_weight.dims[1]
    if width < 1 or mel_channels < 1:
        raise ValueError("Component channel widths must be positive")
    text = {"id": "text_and_duration", "group": "text-encoder",
            "inputs": [roles["tokens"], roles["lengths"], roles["scales"]],
            "outputs": [hidden, duration],
            "boundary_shapes": _shape_if_missing(model, hidden, "float32", [1, tokens, width])
            + _shape_if_missing(model, duration, "int64", [1, tokens]),
            "input_shape": f"{roles['tokens']}:1,{tokens};{roles['lengths']}:1;"
                           f"{roles['scales']}:3",
            "token_input": roles["tokens"], "primary_output": hidden,
            "allow_unproven_shapes": True}
    decoder_inputs = [expanded, mask, not_mask] if transformer_layout else [expanded, mask]
    decoder = {"id": "acoustic_decoder", "group": "parallel-acoustic",
               "inputs": decoder_inputs, "outputs": [mel],
               "boundary_shapes": _shape_if_missing(model, expanded, "float32",
                                                     [1, frames, width])
               + _shape_if_missing(model, mask, "float32",
                                   [1, frames] if transformer_layout else [1, 1, frames])
               + (_shape_if_missing(model, not_mask, "bool", [1, frames])
                  if transformer_layout else [])
               + _shape_if_missing(model, mel, "float32", [1, mel_channels, frames]),
               "input_shape": f"{expanded}:1,{frames},{width};{mask}:"
                              + (f"1,{frames}" if transformer_layout else f"1,1,{frames}")
                              + (f";{not_mask}:1,{frames}" if transformer_layout else ""),
               "feature_input": expanded, "primary_output": mel,
               "allow_unproven_shapes": True}
    vocoder_inputs = [mel, not_mask] if transformer_layout else [mel, mask]
    vocoder = {"id": "wave_generator", "group": "hifigan",
               "inputs": vocoder_inputs, "outputs": [roles["wave"]],
               "boundary_shapes": _shape_if_missing(model, mel, "float32",
                                                     [1, mel_channels, frames])
               + (_shape_if_missing(model, not_mask, "bool", [1, frames])
                  if transformer_layout else
                  _shape_if_missing(model, mask, "float32", [1, 1, frames])),
               "input_shape": f"{mel}:1,{mel_channels},{frames};"
                              + (f"{not_mask}:1,{frames}" if transformer_layout
                                 else f"{mask}:1,1,{frames}"),
               "feature_input": mel, "primary_output": roles["wave"],
               "allow_unproven_shapes": True}
    components = [text, decoder, vocoder]
    sets = [component_nodes(graph, item["inputs"], item["outputs"])
            for item in components]
    shared = set().union(*(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)))
    if any(nodes[index].op_type != "Constant" for index in shared):
        raise ValueError("Neural component operators overlap outside pure constants")
    host_indices = []
    host_stages = []
    missing_runs = _runs(set(range(len(nodes))) - set.union(*sets))
    partitioned = []
    for run in missing_runs:
        before = [index for index in run if index <= expanded_index]
        after = [index for index in run if index > expanded_index]
        partitioned.extend(part for part in (before, after) if part)
    for run in partitioned:
        types = {nodes[index].op_type for index in run}
        if types <= HOST_OPS:
            host_indices.extend(run)
        elif run[-1] <= expanded_index and types <= HOST_STAGE_OPS["length_regulation"]:
            host_stages.append({"reason": "length_regulation",
                                "ranges": [[run[0], run[-1]]],
                                "review": "Graph-derived duration alignment and feature expansion; CPU parity required."})
        elif types <= HOST_STAGE_OPS["postprocess"]:
            host_stages.append({"reason": "postprocess",
                                "ranges": [[run[0], run[-1]]],
                                "review": "Graph-derived mask or output bookkeeping; CPU parity required."})
        else:
            raise ValueError(f"Unclassified host operators at {run[0]}..{run[-1]}")
    specification = {"source_sha256": sha256(source), "interface_roles": roles,
                     "components": components,
                     "host_node_indices": host_indices, "host_stages": host_stages,
                     "generation": "graph-derived-candidate; validate CPU parity before deployment"}
    audit(source, specification)
    return specification


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--frames", type=int, default=128)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = propose(args.source, args.tokens, args.frames)
    rendered = json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    else:
        print(rendered, end="")


if __name__ == "__main__":
    main()
