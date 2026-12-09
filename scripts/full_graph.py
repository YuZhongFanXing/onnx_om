#!/usr/bin/env python3
"""Audit and compile every declared neural component of a complete ONNX graph."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model_groups import execute, plan  # noqa: E402
from scripts.extract_subgraph import extract, parse_shape, parse_unsqueeze  # noqa: E402


# These operators may implement host-side shape, scheduling or random control.
# Arithmetic and data transforms are deliberately excluded: they can be learned compute.
HOST_OPS = {
    "Constant", "ConstantOfShape", "Shape", "Size", "Range", "Gather",
    "GatherElements", "Slice", "Concat", "Unsqueeze", "Squeeze", "Cast",
    "Reshape", "Expand", "Tile", "Where", "Equal", "Less", "Greater",
    "And", "Or", "Not", "RandomNormal", "RandomNormalLike", "RandomUniform",
    "RandomUniformLike", "NonZero", "TopK", "ArgMax", "ArgMin",
}
HOST_STAGE_OPS = {
    "length_regulation": HOST_OPS | {"ReduceSum", "ReduceMax", "CumSum", "Mul",
                                            "Sub", "Div", "Pow", "Softmax", "MatMul"},
    "postprocess": HOST_OPS | {"Mul", "Sub", "Div"},
}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def component_nodes(graph, inputs, outputs):
    producers = {name: index for index, node in enumerate(graph.node)
                 for name in node.output if name}
    cuts = set(inputs)
    seen = set()
    pending = list(outputs)
    while pending:
        name = pending.pop()
        if not name or name in cuts:
            continue
        index = producers.get(name)
        if index is None or index in seen:
            continue
        seen.add(index)
        pending.extend(graph.node[index].input)
    return seen


def audit(source, specification):
    source = Path(source).resolve()
    model = onnx.load(str(source), load_external_data=False)
    onnx.checker.check_model(str(source))
    if specification.get("source_sha256") != sha256(source):
        raise ValueError("source_sha256 does not match the ONNX file")
    if not specification.get("components"):
        raise ValueError("At least one neural component is required")
    graph = model.graph
    if any(attr.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
           for node in graph.node for attr in node.attribute):
        raise ValueError("Nested control-flow graphs require explicit flattening before coverage audit")
    available = {name for node in graph.node for name in node.output if name}
    available.update(value.name for value in graph.input)
    available.update(value.name for value in graph.output)
    initializers = {value.name for value in graph.initializer}
    covered = set()
    rows = []
    names = set()
    for item in specification["components"]:
        name = item["id"]
        if name in names or not name or "/" in name or name in (".", ".."):
            raise ValueError(f"Invalid or duplicate component id: {name}")
        names.add(name)
        inputs, outputs = item["inputs"], item["outputs"]
        if not inputs or not outputs or len(set(inputs)) != len(inputs) or len(set(outputs)) != len(outputs):
            raise ValueError(f"Component {name} needs unique input and output tensors")
        if (set(inputs) | set(outputs)) - available:
            raise ValueError(f"Component {name} references unknown tensors")
        indices = component_nodes(graph, inputs, outputs)
        if not indices:
            raise ValueError(f"Component {name} has no operators")
        used = {v for index in indices for v in graph.node[index].input if v}
        unresolved = used - {v for index in indices for v in graph.node[index].output} - set(inputs) - initializers
        if unresolved:
            raise ValueError(f"Component {name} has undeclared boundary inputs: {sorted(unresolved)}")
        if set(inputs) - used:
            raise ValueError(f"Component {name} has unused boundary inputs")
        covered.update(indices)
        rows.append({"id": name, "operators": len(indices), "group": item["group"]})
    host = set(specification.get("host_node_indices", []))
    if any(not isinstance(index, int) or isinstance(index, bool) or index < 0 or
           index >= len(graph.node) for index in host):
        raise ValueError("host_node_indices must contain valid operator indices")
    if host & covered:
        raise ValueError("Host operators must not overlap neural components")
    bad_host = [(index, graph.node[index].op_type) for index in host
                if graph.node[index].op_type not in HOST_OPS]
    if bad_host:
        raise ValueError(f"Host partition contains non-control operators: {bad_host[:10]}")
    stage_rows = []
    for stage in specification.get("host_stages", []):
        reason = stage.get("reason")
        if reason not in HOST_STAGE_OPS or len(stage.get("review", "")) < 20:
            raise ValueError("Host stages need a supported reason and a concrete review note")
        indices = set()
        for first, last in stage.get("ranges", []):
            if not isinstance(first, int) or not isinstance(last, int) or first < 0 or last < first or last >= len(graph.node):
                raise ValueError("Host stage range is invalid")
            indices.update(range(first, last + 1))
        if not indices or indices & covered or indices & host:
            raise ValueError("Host stages must cover distinct operators outside neural components")
        bad = [(index, graph.node[index].op_type) for index in indices
               if graph.node[index].op_type not in HOST_STAGE_OPS[reason]]
        if bad:
            raise ValueError(f"Host stage contains operators outside {reason}: {bad[:10]}")
        host.update(indices)
        stage_rows.append({"reason": reason, "operators": len(indices),
                           "review": stage["review"]})
    float_types = (
        onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE,
        onnx.TensorProto.BFLOAT16)
    float_initializers = {value.name: value for value in graph.initializer
                          if value.data_type in float_types}
    float_constants = {name: attribute.t for node in graph.node if node.op_type == "Constant"
                       for attribute in node.attribute
                       if attribute.type == onnx.AttributeProto.TENSOR
                       and attribute.t.data_type in float_types
                       for name in node.output}
    float_sources = float_initializers | float_constants
    def scalar_constant(name):
        tensor = float_sources[name]
        return not tensor.dims or all(dimension == 1 for dimension in tensor.dims)

    host_weights = [(index, graph.node[index].op_type) for index in host
                    if graph.node[index].op_type != "Constant"
                    and any(name in float_sources and not scalar_constant(name)
                            for name in graph.node[index].input)]
    if host_weights:
        raise ValueError(f"Host partition consumes floating model weights: {host_weights[:10]}")
    missing = set(range(len(graph.node))) - covered - host
    if missing:
        examples = [(index, graph.node[index].op_type) for index in sorted(missing)[:12]]
        raise ValueError(f"Unassigned ONNX operators ({len(missing)}): {examples}")
    outputs = {value.name for value in graph.output}
    produced = {v for item in specification["components"] for v in item["outputs"]}
    host_outputs = {v for index in host for v in graph.node[index].output}
    if outputs - produced - host_outputs:
        raise ValueError(f"Graph outputs are not covered: {sorted(outputs - produced - host_outputs)}")
    return {"source": str(source), "source_sha256": sha256(source),
            "nodes": len(graph.node), "covered_neural_nodes": len(covered),
            "host_nodes": len(host), "host_stages": stage_rows, "components": rows}


def candidates(source):
    model = onnx.load(str(source), load_external_data=False)
    try:
        model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    except (ValueError, RuntimeError, onnx.shape_inference.InferenceError):
        pass
    graph = model.graph
    tensors = list(graph.input) + list(graph.value_info) + list(graph.output)
    producers = {name: node for node in graph.node for name in node.output if name}
    consumers = {}
    for node in graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    def section(node):
        if node is None:
            return ""
        return node.name.lstrip("/").split("/")[0].split(".")[0]

    rows = []
    for value in tensors:
        tensor = value.type.tensor_type
        if tensor.elem_type not in (onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16):
            continue
        dimensions = [dim.dim_value if dim.HasField("dim_value") and dim.dim_value > 0
                      else None for dim in tensor.shape.dim]
        if len(dimensions) >= 3:
            producer = producers.get(value.name)
            fanout = len(consumers.get(value.name, []))
            transition = bool(producer and any(
                section(node) != section(producer) for node in consumers.get(value.name, [])))
            rows.append({"name": value.name, "shape": dimensions,
                         "dtype": tensor.elem_type, "fanout": fanout,
                         "cross_section": transition})
    rows.sort(key=lambda row: (row["cross_section"], row["fanout"],
                               sum(dim is not None for dim in row["shape"])), reverse=True)
    return rows[:30]


def run(source, specification, prefix, compile_model=False):
    report = audit(source, specification)
    root = Path(prefix).resolve()
    if root.exists():
        raise FileExistsError(f"Output directory already exists: {root}")
    root.mkdir(parents=True)
    results = []
    try:
        for item in specification["components"]:
            target = root / item["id"]
            candidate = target.with_suffix(".onnx")
            extracted = extract(source, candidate, item["inputs"], item["outputs"],
                                [parse_shape(value) for value in item.get("boundary_shapes", [])],
                                [parse_unsqueeze(value) for value in item.get("unsqueeze_outputs", [])])
            options = {key: item[key] for key in ("feature_input", "token_input", "primary_output")
                       if key in item}
            component = plan(candidate, group=item["group"], shape=item.get("input_shape"),
                             output=target, allow_unproven_shapes=item.get("allow_unproven_shapes", False),
                             **options)
            code = execute(component, target, compile_model=compile_model)
            results.append({"id": item["id"], "exit_code": code, "extraction": extracted,
                            "result": str(target) + ".group/result.json"})
            if code:
                break
    except Exception as exc:
        report.update(status="failed", reason=str(exc), results=results)
        (root / "full-graph-report.json").write_text(json.dumps(report, indent=2) + "\n")
        raise
    report.update(status="compiled" if compile_model and len(results) == len(specification["components"])
                  and all(row["exit_code"] == 0 for row in results) else
                  "prepared" if not compile_model and len(results) == len(specification["components"])
                  and all(row["exit_code"] == 0 for row in results) else "failed",
                  results=results)
    (root / "full-graph-report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "prepare", "compile"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--group", default="auto", help="Direct component group for plan mode")
    parser.add_argument("--input-shape", help="Concrete input shape for direct component planning")
    parser.add_argument("--feature-input")
    parser.add_argument("--token-input")
    parser.add_argument("--primary-output")
    args = parser.parse_args()
    if args.mode != "plan" and (args.manifest is None or args.output is None):
        parser.error("prepare and compile require --manifest and --output")
    try:
        if args.manifest:
            specification = json.loads(args.manifest.read_text())
            result = audit(args.source, specification) if args.mode == "plan" else run(
                args.source, specification, args.output, args.mode == "compile")
        else:
            try:
                result = {"direct_component": plan(
                    args.source, group=args.group, shape=args.input_shape,
                    feature_input=args.feature_input, token_input=args.token_input,
                    primary_output=args.primary_output)}
            except Exception as exc:
                result = {"direct_component_error": str(exc),
                          "candidate_boundaries": candidates(args.source),
                          "status": "requires_boundary_review"}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("status") != "failed" else 1
    except (OSError, ValueError, KeyError, onnx.checker.ValidationError) as exc:
        print(json.dumps({"status": "rejected", "reason": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
