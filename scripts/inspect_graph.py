#!/usr/bin/env python3
"""Find tensor boundaries and their immediate neighbors in an ONNX graph."""

import argparse
import json
from pathlib import Path

import onnx


def tensor_shape(value):
    if value is None or not value.type.HasField("tensor_type"):
        return None
    tensor = value.type.tensor_type
    return {
        "dtype": onnx.TensorProto.DataType.Name(tensor.elem_type),
        "shape": [dim.dim_value if dim.HasField("dim_value") else
                  dim.dim_param if dim.HasField("dim_param") else None
                  for dim in tensor.shape.dim],
    }


def node_summary(index, node):
    return {"index": index, "name": node.name, "op_type": node.op_type}


def inspect(path, tensors=(), searches=(), limit=20, infer_shapes=False):
    if not tensors and not searches:
        raise ValueError("Specify --tensor or --find")
    if any(not term for term in (*tensors, *searches)):
        raise ValueError("Tensor names and search terms must not be empty")
    if limit < 1:
        raise ValueError("--limit must be positive")
    model = onnx.load(str(path), load_external_data=False)
    if infer_shapes:
        model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    graph = model.graph
    names = dict.fromkeys(value.name for value in graph.output)
    names.update(dict.fromkeys(value.name for value in graph.input))
    producers = {}
    consumers = {}
    for index, node in enumerate(graph.node):
        for name in node.output:
            if name:
                names[name] = None
                producers[name] = (index, node)
        for name in node.input:
            if name:
                names[name] = None
                consumers.setdefault(name, []).append((index, node))
    names.update(dict.fromkeys(value.name for value in graph.value_info))
    names.update(dict.fromkeys(value.name for value in graph.initializer))
    missing = sorted(set(tensors) - names.keys())
    if missing:
        raise ValueError(f"Tensors absent from the graph: {missing}")

    values = {value.name: value for value in
              (*graph.input, *graph.output, *graph.value_info)}
    initializers = {value.name: value for value in graph.initializer}
    input_names = {value.name for value in graph.input}
    output_names = {value.name for value in graph.output}
    terms = [term.casefold() for term in searches]
    matched = [name for name in names
               if name in tensors or any(term in name.casefold() for term in terms)]

    def describe(name):
        shape = tensor_shape(values.get(name))
        if shape is None and name in initializers:
            tensor = initializers[name]
            shape = {"dtype": onnx.TensorProto.DataType.Name(tensor.data_type),
                     "shape": list(tensor.dims)}
        related = consumers.get(name, [])
        origin = producers.get(name)
        return {
            "name": name,
            "type": shape,
            "role": [role for role, present in
                     (("input", name in input_names), ("output", name in output_names),
                      ("initializer", name in initializers)) if present],
            "producer": node_summary(*origin) if origin else None,
            "producer_inputs": list(origin[1].input[:limit]) if origin else [],
            "producer_input_count": len(origin[1].input) if origin else 0,
            "consumers": [node_summary(*item) for item in related[:limit]],
            "consumer_count": len(related),
        }

    runtime_inputs = [value for value in graph.input if value.name not in initializers]
    return {
        "model": str(Path(path).resolve()),
        "node_count": len(graph.node),
        "input_count": len(runtime_inputs),
        "inputs": [describe(value.name) for value in runtime_inputs[:limit]],
        "output_count": len(graph.output),
        "outputs": [describe(value.name) for value in graph.output[:limit]],
        "match_count": len(matched),
        "matches": [describe(name) for name in matched[:limit]],
        "truncated": len(matched) > limit,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--tensor", action="append", default=[],
                        help="Find an exact tensor name; can be repeated")
    parser.add_argument("--find", action="append", default=[],
                        help="Case-insensitive tensor-name substring; can be repeated")
    parser.add_argument("--limit", type=int, default=20,
                        help="Maximum matching tensors and consumers shown (default: 20)")
    parser.add_argument("--infer-shapes", action="store_true",
                        help="Run ONNX shape inference without loading external weights")
    args = parser.parse_args()
    try:
        report = inspect(args.model, args.tensor, args.find, args.limit, args.infer_shapes)
    except (OSError, ValueError, onnx.shape_inference.InferenceError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
