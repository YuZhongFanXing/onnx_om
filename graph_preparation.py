"""Normalize deterministic ONNX components without model-specific graph rewrites."""

import hashlib
import math
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from export_contract import (
    INTERNAL_TENSOR_TYPES,
    MAX_SHAPE_ELEMENTS,
    SHAPE_OPERATIONS,
    ContractViolation,
)
from inspect_onnx import validate_input_shape


def sha256(path):
    """Hash a model asset without loading its entire contents into memory."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensors(message):
    """Visit tensor attributes, initializers and function bodies recursively."""
    if isinstance(message, onnx.TensorProto):
        yield message
        return
    for field, value in message.ListFields():
        if field.type == field.TYPE_MESSAGE:
            repeated = getattr(field, "is_repeated", None)
            if repeated is None:
                repeated = field.label == field.LABEL_REPEATED
            if repeated:
                for item in value:
                    yield from tensors(item)
            else:
                yield from tensors(value)


def source_assets(path, model):
    """Fingerprint the protobuf and every referenced external tensor file."""
    path = Path(path).resolve()
    assets = {path}
    for tensor in tensors(model):
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        location = dict((entry.key, entry.value) for entry in tensor.external_data).get("location")
        if not location:
            raise ValueError("External tensor has no location")
        asset = (path.parent / location).resolve()
        if Path(location).is_absolute() or not asset.is_relative_to(path.parent):
            raise ValueError("External tensor files must reside within the model directory")
        assets.add(asset)
    return [{"path": str(asset), "sha256": sha256(asset)} for asset in sorted(assets)]


def verify_assets(assets):
    """Reject sources changed since read-only planning."""
    for asset in assets:
        if sha256(asset["path"]) != asset["sha256"]:
            raise ValueError(f"Model asset changed since planning: {asset['path']}")


def inline_functions(model):
    """Expand standard ONNX function bodies before component validation."""
    if not model.functions:
        return model, []
    names = [f"{function.domain}::{function.name}" for function in model.functions]
    from onnx import inliner

    model = inliner.inline_local_functions(model)
    if model.functions:
        raise ValueError("ONNX inliner left unresolved model-local functions")
    return model, names


def prune_unreachable(model):
    """Remove dead computations without dropping or renaming graph inputs."""
    needed = {value.name for value in model.graph.output}
    retained = []
    removed = []
    for node in reversed(model.graph.node):
        if needed.intersection(node.output):
            retained.append(node)
            needed.update(value for value in node.input if value)
        else:
            removed.append(node.op_type)
    del model.graph.node[:]
    model.graph.node.extend(reversed(retained))
    input_names = {value.name for value in model.graph.input}
    weights = [value for value in model.graph.initializer if value.name in needed | input_names]
    del model.graph.initializer[:]
    model.graph.initializer.extend(weights)
    descriptions = [value for value in model.graph.value_info if value.name in needed]
    del model.graph.value_info[:]
    model.graph.value_info.extend(descriptions)
    return dict(sorted(Counter(removed).items()))


def validate_dropout_mode(model, base_dir):
    """Require Dropout to use a provable inference mode without evaluating inputs."""
    constants = {value.name: value for value in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Constant":
            for attribute in node.attribute:
                if attribute.name == "value" and attribute.type == onnx.AttributeProto.TENSOR:
                    constants[node.output[0]] = attribute.t
        if node.op_type != "Dropout":
            continue
        version = next(
            entry.version for entry in model.opset_import if entry.domain in ("", "ai.onnx")
        )
        inference = True
        if version < 7:
            inference = any(
                attribute.name == "is_test" and attribute.i for attribute in node.attribute
            )
        elif version >= 12 and len(node.input) > 2 and node.input[2]:
            value = constants.get(node.input[2])
            inference = False
            if value is not None and value.data_type == onnx.TensorProto.BOOL and not value.dims:
                inference = not onnx.numpy_helper.to_array(value, base_dir=str(base_dir)).item()
        if not inference:
            raise ContractViolation(
                "INFERENCE_MODE",
                "Export Dropout in inference mode; training or runtime mode is unsupported",
            )


def shape_tensor(tensor):
    """Identify bounded scalar/vector constants without loading tensor data."""
    return (
        len(tensor.dims) <= 1
        and math.prod(tensor.dims) <= MAX_SHAPE_ELEMENTS
        and tensor.data_type
        in (onnx.TensorProto.INT32, onnx.TensorProto.INT64, onnx.TensorProto.BOOL)
    )


def bounded_expression(node, known):
    """Bound expanding integer expressions before allocating their results."""
    if node.op_type == "Range":
        values = [known[name] for name in node.input]
        if any(value.size != 1 or value.dtype.kind != "i" for value in values):
            return False
        start, stop, step = (int(value.item()) for value in values)
        if not step:
            raise ContractViolation("SHAPE_EVALUATION", "Range has a zero step")
        count = max(0, (stop - start + step - (1 if step > 0 else -1)) // step)
        return count <= MAX_SHAPE_ELEMENTS
    if node.op_type == "Concat":
        return sum(known[name].size for name in node.input) <= MAX_SHAPE_ELEMENTS
    return True


def fold_shape_constants(model, base_dir):
    """Evaluate scalar/vector integer shape algebra with the ONNX reference engine.

    Floating computation and unbounded tensor expansion are excluded. Shape
    values originate only from inferred static metadata or immutable constants,
    never from runtime samples, lengths, masks or token IDs.
    """
    from onnx.reference import ReferenceEvaluator

    known = {}
    for tensor in model.graph.initializer:
        if shape_tensor(tensor):
            known[tensor.name] = onnx.numpy_helper.to_array(tensor, base_dir=str(base_dir))
    metadata = {
        value.name: value.type.tensor_type
        for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]
    }
    opsets = {entry.domain: entry.version for entry in model.opset_import}
    folded = Counter()
    nodes = []
    for node in model.graph.node:
        values = None
        if node.op_type == "Constant":
            # Inspect the attribute before asking the evaluator to load it.
            eligible = all(
                (
                    attribute.type in (onnx.AttributeProto.INT, onnx.AttributeProto.INTS)
                    or (attribute.type == onnx.AttributeProto.TENSOR and shape_tensor(attribute.t))
                )
                and (
                    attribute.type != onnx.AttributeProto.INTS
                    or len(attribute.ints) <= MAX_SHAPE_ELEMENTS
                )
                for attribute in node.attribute
            )
            if eligible:
                values = ReferenceEvaluator(node, opsets=opsets).run(None, {})
        elif node.op_type in ("Shape", "Size") and node.input[0] in metadata:
            tensor = metadata[node.input[0]]
            if tensor.HasField("shape") and all(
                dimension.HasField("dim_value") and dimension.dim_value > 0
                for dimension in tensor.shape.dim
            ):
                dimensions = [dimension.dim_value for dimension in tensor.shape.dim]
                attributes = {attribute.name: attribute.i for attribute in node.attribute}
                if node.op_type == "Size":
                    count = math.prod(dimensions)
                    if count <= np.iinfo(np.int64).max:
                        values = [np.array(count, dtype=np.int64)]
                elif len(dimensions) <= MAX_SHAPE_ELEMENTS:
                    values = [
                        np.array(dimensions, dtype=np.int64)[
                            attributes.get("start", 0) : attributes.get("end", len(dimensions))
                        ]
                    ]
        elif (
            node.op_type in SHAPE_OPERATIONS
            and all(name in known for name in node.input if name)
            and bounded_expression(node, known)
        ):
            axes = next((attribute for attribute in node.attribute if attribute.name == "axes"), None)
            if node.op_type == "Unsqueeze" and axes is not None:
                source = known[node.input[0]]
                if source.ndim + len(axes.ints) <= 1:
                    values = [np.expand_dims(source, axis=tuple(axes.ints))]
            else:
                values = ReferenceEvaluator(node, opsets=opsets).run(
                    None, {name: known[name] for name in node.input if name}
                )
        if values is not None and all(
            isinstance(value, np.ndarray)
            and value.ndim <= 1
            and value.dtype.kind in "ib"
            and value.size <= MAX_SHAPE_ELEMENTS
            for value in values
        ):
            for name, value in zip(node.output, values):
                known[name] = value
                nodes.append(
                    onnx.helper.make_node(
                        "Constant", [], [name], value=onnx.numpy_helper.from_array(value)
                    )
                )
            if node.op_type != "Constant":
                folded[node.op_type] += 1
        else:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    return dict(sorted(folded.items()))


def specialize(model, shape, base_dir=""):
    """Bind validated input dimensions and infer output shapes on a private model."""
    initializers = {value.name for value in model.graph.initializer}
    inputs = [value for value in model.graph.input if value.name not in initializers]
    validate_input_shape(inputs, shape)
    embedded = 0
    for value in tensors(model):
        if shape_tensor(value) and value.data_location == onnx.TensorProto.EXTERNAL:
            value.CopyFrom(
                onnx.numpy_helper.from_array(
                    onnx.numpy_helper.to_array(value, base_dir=str(base_dir)), name=value.name
                )
            )
            embedded += 1
    shapes = {}
    for part in shape.split(";"):
        if part:
            name, dimensions = part.split(":", 1)
            shapes[name] = [int(value) for value in dimensions.split(",")]
    # Exporter annotations cannot prove cardinality determined by runtime values.
    del model.graph.value_info[:]
    for value in model.graph.output:
        value.type.tensor_type.ClearField("shape")
    for value in inputs:
        if value.name in shapes:
            for dimension, size in zip(value.type.tensor_type.shape.dim, shapes[value.name]):
                dimension.dim_value = size
    removed = [
        entry.domain
        for entry in model.opset_import
        if entry.domain and entry.domain not in {node.domain for node in model.graph.node}
    ]
    imports = [entry for entry in model.opset_import if entry.domain not in removed]
    del model.opset_import[:]
    model.opset_import.extend(imports)
    folded = Counter()
    while True:
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True, data_prop=True)
        changes = fold_shape_constants(model, base_dir)
        if not changes:
            break
        folded.update(changes)
        # Inferred unknowns must not override newly provable dimensions.
        del model.graph.value_info[:]
        for value in model.graph.output:
            value.type.tensor_type.ClearField("shape")
    outputs = {}
    unresolved = []
    for value in model.graph.output:
        tensor = value.type.tensor_type
        if not tensor.HasField("shape") or any(
            not dimension.HasField("dim_value") or dimension.dim_value <= 0
            for dimension in tensor.shape.dim
        ):
            unresolved.append(value.name)
        outputs[value.name] = [
            dimension.dim_value if dimension.HasField("dim_value") else None
            for dimension in tensor.shape.dim
        ]
    if unresolved:
        raise ContractViolation(
            "OUTPUT_SHAPE_UNPROVEN",
            "Output shapes remain data-dependent or unresolved after fixed-input inference: "
            + ", ".join(unresolved)
            + ". Provide an exporter with fixed component outputs; no ATC was started",
        )
    metadata = {
        value.name: value.type.tensor_type
        for value in [*model.graph.input, *model.graph.value_info, *model.graph.output]
    }
    unknown = []
    for node in model.graph.node:
        for name in filter(None, node.output):
            tensor = metadata.get(name)
            if (
                tensor is None
                or not tensor.HasField("shape")
                or any(not dimension.HasField("dim_value") for dimension in tensor.shape.dim)
            ):
                unknown.append(name)
            elif tensor.elem_type not in INTERNAL_TENSOR_TYPES:
                raise ContractViolation("TENSOR_TYPE", f"Unsupported inferred tensor type: {name}")
    if unknown:
        raise ContractViolation(
            "INTERNAL_SHAPE_UNPROVEN",
            "Live intermediate shapes remain unresolved: " + ", ".join(unknown),
        )
    renamed, assigned = unique_node_names(model)
    return model, {
        "remove_unused_opset_domains": removed,
        "output_shapes": outputs,
        "folded_shape_operators": dict(sorted(folded.items())),
        "embedded_external_shape_constants": embedded,
        "renamed_duplicate_nodes": renamed,
        "assigned_unnamed_nodes": assigned,
    }


def unique_node_names(model):
    """Make optional ONNX node labels unique for ATC without changing tensor names."""
    reserved = {node.name for node in model.graph.node if node.name}
    reserved.update(value.name for value in (*model.graph.input, *model.graph.output,
                                              *model.graph.value_info))
    reserved.update(value.name for value in model.graph.initializer)
    reserved.update(name for node in model.graph.node for name in (*node.input, *node.output)
                    if name)
    seen = set()
    renamed = 0
    assigned = 0
    for index, node in enumerate(model.graph.node):
        if not node.name:
            stem = f"__onnx_om_node_{index}"
            serial = 0
            candidate = stem
            while candidate in reserved:
                serial += 1
                candidate = f"{stem}_{serial}"
            node.name = candidate
            reserved.add(node.name)
            seen.add(node.name)
            assigned += 1
            continue
        if node.name not in seen:
            seen.add(node.name)
            continue
        stem = node.name
        serial = 1
        while f"{stem}__onnx_om_{serial}" in reserved:
            serial += 1
        node.name = f"{stem}__onnx_om_{serial}"
        reserved.add(node.name)
        seen.add(node.name)
        renamed += 1
    return renamed, assigned


def materialize(report, directory):
    """Save a self-contained candidate, preserving and rechecking original assets."""
    verify_assets(report["source_assets"])
    source = Path(report["model"])
    model = onnx.load(str(source), load_external_data=False)
    model, functions = inline_functions(model)
    removed = prune_unreachable(model)
    model, details = specialize(model, report["input_shape"], source.parent)
    details["inline_local_functions"] = functions
    details["remove_unreachable_operators"] = removed
    if details != report["preparation"]:
        raise ValueError("Prepared graph no longer agrees with the inspected plan")
    onnx.external_data_helper.load_external_data_for_model(model, str(source.parent))
    destination = directory / "model.onnx"
    onnx.save_model(
        model,
        str(destination),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="weights.bin",
        size_threshold=1024,
    )
    onnx.checker.check_model(str(destination))
    verify_assets(report["source_assets"])
    return destination, source_assets(destination, model)
