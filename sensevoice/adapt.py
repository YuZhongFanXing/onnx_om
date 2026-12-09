"""Structural generalization of the supplied sensevoice-310b1/export.py case.

Uses ONNX APIs; removing activation quantization changes numerical behavior.
Unknown patterns are rejected, never partially published.
"""
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


QUANT = {"MatMulInteger", "DynamicQuantizeLinear", "QuantizeLinear", "DequantizeLinear",
         "QLinearMatMul", "QLinearConv", "ConvInteger", "MatMulNBits"}
REFERENCE_SOURCE_SHA256 = "c71f0ce00bec95b07744e116345e33d8cbbe08cef896382cf907bf4b51a2cd51"


def tensors(values):
    return [{"name": v.name, "type": helper.printable_type(v.type)} for v in values]


def profile(model):
    ops = Counter(f"{n.domain or 'ai.onnx'}::{n.op_type}" for n in model.graph.node)
    return {"opsets": {p.domain or 'ai.onnx': p.version for p in model.opset_import},
            "inputs": tensors(model.graph.input), "outputs": tensors(model.graph.output),
            "operators": dict(ops), "metadata": {p.key: p.value for p in model.metadata_props},
            "quantized": any(n.op_type in QUANT for n in model.graph.node),
            "mask_candidates": [{"name": n.name, "op": n.op_type, "inputs": list(n.input)}
                                for n in model.graph.node if n.op_type in {"ReduceMax", "Range", "Less"}]}


def input_shape(model, frames):
    initializers = {v.name for v in model.graph.initializer}
    inputs = {v.name: v for v in model.graph.input if v.name not in initializers}
    signatures = [({"x", "x_length", "language", "text_norm"}, "x"),
                  ({"speech", "speech_lengths", "language", "textnorm"}, "speech"),
                  ({"x", "prompt"}, "x")]
    feature = next((f for names, f in signatures if set(inputs) == names), None)
    if feature is None:
        raise ValueError(f"Unrecognized SenseVoice interface: {sorted(inputs)}; see model-profile.json")
    result = []
    symbols = {}
    feature_dims = inputs[feature].type.tensor_type.shape.dim
    if len(feature_dims) != 3 or not feature_dims[2].HasField('dim_value') or feature_dims[2].dim_value <= 0:
        raise ValueError('Feature width must be recorded in the ONNX; cannot infer frontend semantics')
    feature_width = feature_dims[2].dim_value
    for name, value in inputs.items():
        tensor = value.type.tensor_type
        expected = [1, frames, feature_width] if name == feature else ([4] if name == "prompt" else [1])
        if name == 'prompt' and (len(tensor.shape.dim) != 1 or not tensor.shape.dim[0].HasField('dim_value')):
            raise ValueError('Prompt width must be recorded in the ONNX')
        if name == "prompt" and len(tensor.shape.dim) == 1 and tensor.shape.dim[0].HasField("dim_value"):
            expected = [tensor.shape.dim[0].dim_value]
        allowed = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16} if name == feature else {onnx.TensorProto.INT32, onnx.TensorProto.INT64}
        if tensor.elem_type not in allowed or len(tensor.shape.dim) != len(expected):
            raise ValueError(f"Unexpected type/rank for {name}")
        for d, size in zip(tensor.shape.dim, expected):
            if size <= 0 or (d.HasField("dim_value") and d.dim_value != size):
                raise ValueError(f"{name}: selected shape {expected} conflicts with ONNX")
            if d.dim_param:
                if d.dim_param in symbols and symbols[d.dim_param] != size:
                    raise ValueError(f"Conflicting symbolic dimension {d.dim_param}")
                symbols[d.dim_param] = size
        result.append(name + ":" + ",".join(map(str, expected)))
    return ";".join(result), feature


def adapt(model, feature, expect_matmuls=None):
    if any(n.domain for n in model.graph.node) or model.functions:
        raise ValueError("Custom domains/functions require a dedicated adapter")
    if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS)
           for n in model.graph.node for a in n.attribute):
        raise ValueError("Control-flow subgraphs require a dedicated adapter")
    # Safe subset of ModelZoo's domain cleanup: never rename a live custom op.
    unused_domains = [p.domain for p in model.opset_import if p.domain]
    imports = [p for p in model.opset_import if not p.domain]
    del model.opset_import[:]; model.opset_import.extend(imports)
    nodes = list(model.graph.node)
    prod = {v: n for n in nodes for v in n.output}
    consumers = {}
    for n in nodes:
        for v in n.input:
            consumers.setdefault(v, []).append(n)
    weights = {v.name: v for v in model.graph.initializer}
    names = set(prod) | set(weights) | {v.name for v in model.graph.input}

    def fresh(stem):
        name = "sv_" + stem
        while name in names:
            name += "_"
        names.add(name)
        return name

    def constant(value):
        if value in weights:
            return numpy_helper.to_array(weights[value])
        n = prod.get(value)
        if n and n.op_type == "Constant":
            attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}
            if "value" in attrs:
                return numpy_helper.to_array(attrs["value"])
        raise ValueError(f"Expected constant tensor: {value}")

    def sole(value, op):
        found = consumers.get(value, [])
        if len(found) != 1 or found[0].op_type != op:
            raise ValueError(f"Expected a single {op} consumer of {value}")
        return found[0]

    replacements = {}
    count = 0
    for n in nodes:
        if n.op_type != "MatMulInteger":
            continue
        try:
            q = prod.get(n.input[0])
            if q is None or q.op_type != "DynamicQuantizeLinear" or len(n.input) != 4 or n.input[2] != q.output[2]:
                raise ValueError("Expected dynamic activation quantization and matching zero point")
            cast = sole(n.output[0], "Cast")
            if next(a.i for a in cast.attribute if a.name == "to") != onnx.TensorProto.FLOAT:
                raise ValueError("Expected FLOAT accumulation cast")
            scaled = sole(cast.output[0], "Mul")
            scale_name = next(v for v in scaled.input if v != cast.output[0])
            scales = prod.get(scale_name)
            if scales is None or scales.op_type != "Mul" or q.output[1] not in scales.input:
                raise ValueError("Expected activation scale multiplied by constant weight scale")
            weight_scale = next(v for v in scales.input if v != q.output[1])
            w = constant(n.input[1]); z = constant(n.input[3]); s = constant(weight_scale)
            if w.ndim != 2 or w.dtype not in (np.dtype('int8'), np.dtype('uint8')):
                raise ValueError("Expected constant 2-D INT8/UINT8 weights")
            if z.shape not in ((), (1,), (w.shape[1],)) or s.shape not in ((), (1,), (w.shape[1],)):
                raise ValueError("Unsupported quantization axis/broadcast")
            if not np.isfinite(s).all() or not (s > 0).all():
                raise ValueError("Invalid weight scales")
            restored = (w.astype(np.float32) - z.astype(np.float32)) * s.astype(np.float32)
            name = fresh("weight")
            model.graph.initializer.append(numpy_helper.from_array(restored, name))
            replacements[scaled.output[0]] = [helper.make_node("MatMul", [q.input[0], name], list(scaled.output), name=fresh("matmul"))]
            count += 1
        except (ValueError, IndexError, StopIteration) as exc:
            raise ValueError(f"Cannot adapt MatMulInteger {n.name or n.output[0]}: {exc}") from exc
    if expect_matmuls is not None and count != expect_matmuls:
        raise ValueError(f"Expected {expect_matmuls} MatMulInteger nodes, matched {count}")

    # Reference case: Range limit = Cast(ReduceMax(length + prompt_count)).
    # Match connectivity and constant offset, never node names or a fixed count.
    lengths = "x_length" if feature == "x" else "speech_lengths"
    masks = []
    for n in nodes:
        if n.op_type != "ReduceMax":
            continue
        add = prod.get(n.input[0])
        if add is None or add.op_type != "Add" or lengths not in add.input:
            continue
        cast = sole(n.output[0], "Cast")
        ranges = consumers.get(cast.output[0], [])
        if len(ranges) != 1 or ranges[0].op_type != "Range" or ranges[0].input[1] != cast.output[0]:
            raise ValueError(f"Unrecognized length-dependent mask around {n.name}")
        offset = constant(next(v for v in add.input if v != lengths))
        if offset.size != 1 or offset.dtype.kind not in 'iu' or int(offset.item()) < 0:
            raise ValueError("Mask prompt offset must be a nonnegative constant integer")
        if constant(ranges[0].input[0]).item() != 0 or constant(ranges[0].input[2]).item() != 1:
            raise ValueError("Unsupported mask Range")
        keepdims = next((a.i for a in n.attribute if a.name == "keepdims"), 1)
        shape, axis, time, extra = [fresh(x) for x in ("shape", "axis", "time", "prompt")]
        # Gather scalar or length-one vector to preserve ReduceMax's output rank.
        index = np.array(1 if keepdims == 0 else [1], dtype=np.int64)
        replacements[n.output[0]] = [helper.make_node("Shape", [feature], [shape]),
            helper.make_node("Constant", [], [axis], value=numpy_helper.from_array(index)),
            helper.make_node("Gather", [shape, axis], [time], axis=0),
            helper.make_node("Constant", [], [extra], value=numpy_helper.from_array(np.array(int(offset.item()), dtype=np.int64))),
            helper.make_node("Add", [time, extra], list(n.output))]
        # Shape produces INT64; preserve the original length datatype.
        length_type = next(v.type.tensor_type.elem_type for v in model.graph.input if v.name == lengths)
        if length_type != onnx.TensorProto.INT64:
            interim = fresh("extent")
            replacements[n.output[0]][-1].output[0] = interim
            replacements[n.output[0]].append(helper.make_node("Cast", [interim], list(n.output), to=length_type))
        masks.append({"node": n.name, "prompt_frames": int(offset.item())})
    expanded = [part for n in nodes for part in replacements.get(n.output[0], [n])]
    needed = {v.name for v in model.graph.output}; kept = []
    for n in reversed(expanded):
        if needed.intersection(n.output):
            kept.append(n); needed.update(v for v in n.input if v)
    remaining = [n.op_type for n in kept if n.op_type in QUANT]
    if remaining:
        raise ValueError(f"Unrecognized live quantization remains: {dict(Counter(remaining))}")
    del model.graph.node[:]; model.graph.node.extend(reversed(kept))
    retained = [w for w in model.graph.initializer if w.name in needed]
    del model.graph.initializer[:]; model.graph.initializer.extend(retained)
    del model.graph.value_info[:]
    return {"converted_matmuls": count, "mask_repairs": masks,
            "removed_unused_opset_domains": unused_domains,
            "activation_quantization_removed": count > 0, "recovered_original_fp32": False}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def prepare(source, directory, frames, expect_matmuls=None):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    model = onnx.load(str(source))
    report = profile(model)
    (directory / 'model-profile.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    shape, feature = input_shape(model, frames)
    source_sha256 = digest(source)
    # Preserve the exact graph construction used by the recorded board success.
    if source_sha256 == REFERENCE_SOURCE_SHA256 and frames == 256:
        if expect_matmuls is not None and expect_matmuls != 281:
            raise ValueError(f'Expected {expect_matmuls} MatMulInteger nodes, reference case has 281')
        del model
        reference = Path(__file__).resolve().parents[1] / 'sensevoice-310b1' / 'export.py'
        spec = importlib.util.spec_from_file_location('sensevoice_reference_export', reference)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.main(source, directory)
        output = directory / 'model.dequantized.onnx'
        changes = json.loads((directory / 'provenance.json').read_text())
        changes.update(adapter='historical_reference', input_shape=shape,
                       numerical_equivalence_checked=False)
        (directory / 'provenance.json').write_text(json.dumps(changes, indent=2))
        return output, shape, changes
    inlined_functions = len(model.functions)
    if inlined_functions:
        from onnx import inliner
        model = inliner.inline_local_functions(model)
        if model.functions:
            raise ValueError('ONNX inliner left unresolved model-local functions')
    changes = adapt(model, feature, expect_matmuls)
    changes['inlined_functions'] = inlined_functions
    output = directory / 'model.float.onnx'
    if not inlined_functions and not changes['converted_matmuls'] and not changes['mask_repairs'] and not changes['removed_unused_opset_domains']:
        output = Path(source).resolve()
    else:
        onnx.save_model(model, str(output), save_as_external_data=True,
                        all_tensors_to_one_file=True, location='weights.bin', size_threshold=1024)
    onnx.checker.check_model(str(output))
    (directory / 'frontend.json').write_text(json.dumps(report['metadata'], ensure_ascii=False, indent=2))
    changes.update(source=str(source), source_sha256=source_sha256, input_shape=shape,
                   output=str(output), numerical_equivalence_checked=False)
    (directory / 'provenance.json').write_text(json.dumps(changes, indent=2))
    return output, shape, changes
