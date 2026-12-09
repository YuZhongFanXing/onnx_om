#!/usr/bin/env python3
"""Experimentally expand deterministic tensor-valued If branches into Select nodes.

The caller must check numerical parity and compiler support before using the result.
"""

import argparse
import copy
import json
from pathlib import Path

import onnx
from onnx import TensorProto, helper


UNSAFE = {"If", "Loop", "Scan", "RandomNormal", "RandomNormalLike",
          "RandomUniform", "RandomUniformLike", "Dropout"}


def lower(source, destination):
    source, destination = Path(source), Path(destination)
    weights_file = destination.with_name(destination.name + ".data")
    if destination.exists() or weights_file.exists():
        raise FileExistsError(destination if destination.exists() else weights_file)
    model = onnx.load(str(source))
    used = {name for node in model.graph.node for name in (*node.input, *node.output)}
    used.update(value.name for value in model.graph.input)
    used.update(item.name for item in model.graph.initializer)
    additions = []
    rewritten = []
    count = 0

    def fresh(base):
        name = base
        offset = 0
        while name in used:
            offset += 1
            name = f"{base}_{offset}"
        used.add(name)
        return name

    for index, node in enumerate(model.graph.node):
        if node.op_type != "If" or node.domain:
            rewritten.append(node)
            continue
        branches = {attr.name: attr.g for attr in node.attribute
                    if attr.type == onnx.AttributeProto.GRAPH}
        if set(branches) != {"then_branch", "else_branch"} or len(node.input) != 1:
            raise ValueError("If requires two graph branches and one condition")
        if len(branches["then_branch"].output) != len(node.output) or len(
                branches["else_branch"].output) != len(node.output):
            raise ValueError("If branch output counts differ")
        for branch in branches.values():
            if any(not value.type.HasField("tensor_type") for value in branch.output):
                raise ValueError("Only tensor-valued If branches can be expanded")
            if any(inner.op_type in UNSAFE or inner.domain for inner in branch.node):
                raise ValueError("If branch contains nested or nondeterministic operations")

        def inline(branch, suffix):
            mapping = {}
            prefix = f"__if_{index}_{suffix}"
            for item in branch.initializer:
                renamed = fresh(prefix + "_initializer")
                mapping[item.name] = renamed
                copy_item = copy.deepcopy(item)
                copy_item.name = renamed
                additions.append(copy_item)
            for inner_index, inner in enumerate(branch.node):
                for name in inner.output:
                    if name:
                        mapping[name] = fresh(prefix + f"_value_{inner_index}")
            nodes = []
            for inner_index, inner in enumerate(branch.node):
                copy_node = copy.deepcopy(inner)
                copy_node.name = prefix + f"_node_{inner_index}"
                copy_node.input[:] = [mapping.get(name, name) for name in inner.input]
                copy_node.output[:] = [mapping.get(name, name) for name in inner.output]
                nodes.append(copy_node)
            return nodes, [mapping.get(value.name, value.name) for value in branch.output]

        then_nodes, then_outputs = inline(branches["then_branch"], "then")
        else_nodes, else_outputs = inline(branches["else_branch"], "else")
        rewritten.extend(then_nodes)
        rewritten.extend(else_nodes)
        for output_index, (then_value, else_value, output) in enumerate(
                zip(then_outputs, else_outputs, node.output)):
            scalar = all(branches[name].output[output_index].type.tensor_type.HasField("shape")
                         and len(branches[name].output[output_index].type.tensor_type.shape.dim) == 0
                         for name in ("then_branch", "else_branch"))
            selected = fresh(f"__if_{index}_selected_{output_index}") if scalar else output
            rewritten.append(helper.make_node("Where", [node.input[0], then_value, else_value],
                                              [selected], name=f"__if_{index}_select_{output_index}"))
            if scalar:
                shape_name = fresh(f"__if_{index}_scalar_shape_{output_index}")
                additions.append(helper.make_tensor(shape_name, TensorProto.INT64, [0], []))
                rewritten.append(helper.make_node("Reshape", [selected, shape_name], [output],
                                                  name=f"__if_{index}_scalar_{output_index}"))
        count += 1
    if not count:
        raise ValueError("No If nodes found")
    if any(node.op_type in {"If", "Loop", "Scan"} for node in rewritten):
        raise ValueError("Control flow remains in the graph")
    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    model.graph.initializer.extend(additions)
    try:
        onnx.save_model(model, str(destination), save_as_external_data=True,
                        all_tensors_to_one_file=True, location=weights_file.name,
                        size_threshold=0)
        onnx.checker.check_model(str(destination))
    except BaseException:
        destination.unlink(missing_ok=True)
        weights_file.unlink(missing_ok=True)
        raise
    return {"source": str(source), "destination": str(destination), "expanded_if": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print(json.dumps(lower(args.source, args.destination), indent=2))


if __name__ == "__main__":
    main()
