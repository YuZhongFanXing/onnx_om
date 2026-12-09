#!/usr/bin/env python3
"""Build a checked lower-opset candidate for a limited set of standard ONNX graphs."""

import argparse
import json
from pathlib import Path

import onnx
import onnx.inliner
from onnx import TensorProto, helper


SCHEMA_COMPATIBLE = {"Cast", "CastLike", "Constant", "ConstantOfShape", "Shape", "Split"}


def normalize(source, destination, target=17):
    source, destination = Path(source), Path(destination)
    weights_file = destination.with_name(destination.name + ".data")
    if destination.exists() or weights_file.exists():
        raise FileExistsError(destination if destination.exists() else weights_file)
    model = onnx.load(str(source))
    imports = [item for item in model.opset_import if item.domain in ("", "ai.onnx")]
    if len(imports) != 1 or imports[0].version <= target or imports[0].version > 20:
        raise ValueError("Expected one default-domain opset above the requested target, at most 20")
    source_version = imports[0].version
    gelu_nodes = [node for node in model.graph.node if not node.domain and node.op_type == "Gelu"]
    expanded = 0
    if gelu_nodes:
        inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
        types = {value.name: value.type.tensor_type.elem_type
                 for value in (*inferred.graph.input, *inferred.graph.value_info,
                               *inferred.graph.output)
                 if value.type.HasField("tensor_type")}
        functions = []
        schema = onnx.defs.get_schema("Gelu", source_version)
        for node in gelu_nodes:
            data_type = types.get(node.input[0])
            if data_type not in (TensorProto.FLOAT, TensorProto.FLOAT16):
                raise ValueError("Gelu input type must be proven FP32 or FP16")
            tensor_type = helper.make_tensor_type_proto(data_type, None)
            function = onnx.FunctionProto()
            function.ParseFromString(schema.get_context_dependent_function(
                node.SerializeToString(), [tensor_type.SerializeToString()]))
            functions.append(function.SerializeToString())
        if len(set(functions)) != 1:
            raise ValueError("Different Gelu functions require separate lowering")
        function = onnx.FunctionProto()
        function.ParseFromString(functions[0])
        model.functions.append(function)
        model = onnx.inliner.inline_selected_functions(model, [("", "Gelu")])
        expanded = len(gelu_nodes)
    binary_sums = 0
    for node in model.graph.node:
        if not node.domain and node.op_type == "Sum" and len(node.input) == 2:
            node.op_type = "Add"
            binary_sums += 1
    changed = set()
    for node in model.graph.node:
        if node.domain:
            continue
        try:
            source_schema = onnx.defs.get_schema(node.op_type, source_version)
            onnx.defs.get_schema(node.op_type, target)
        except onnx.defs.SchemaError as exc:
            raise ValueError(f"No target opset schema for {node.op_type}") from exc
        if source_schema.since_version > target:
            if node.op_type not in SCHEMA_COMPATIBLE:
                raise ValueError(f"No reviewed opset downgrade for {node.op_type}")
            changed.add(node.op_type)
    next(item for item in model.opset_import if item.domain in ("", "ai.onnx")).version = target
    try:
        onnx.save_model(model, str(destination), save_as_external_data=True,
                        all_tensors_to_one_file=True, location=weights_file.name,
                        size_threshold=0)
        onnx.checker.check_model(str(destination))
    except BaseException:
        destination.unlink(missing_ok=True)
        weights_file.unlink(missing_ok=True)
        raise
    return {"source": str(source), "destination": str(destination),
            "source_opset": source_version, "target_opset": target,
            "expanded_gelu": expanded, "binary_sums": binary_sums,
            "schema_relabels": sorted(changed)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--target", type=int, default=17)
    args = parser.parse_args()
    print(json.dumps(normalize(args.source, args.destination, args.target), indent=2))


if __name__ == "__main__":
    main()
