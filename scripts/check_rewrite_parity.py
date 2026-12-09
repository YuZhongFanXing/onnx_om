#!/usr/bin/env python3
"""Check a deterministic ONNX rewrite with two fixed-shape CPU probes."""

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper


RANDOM_OPS = {"RandomNormal", "RandomNormalLike", "RandomUniform", "RandomUniformLike"}


def seeded_random_models(source, candidate, directory):
    """Seed identical random nodes only in temporary CPU comparison models."""
    paths = (source, candidate)
    models = [onnx.load(str(path), load_external_data=False) for path in paths]
    signatures = [[(node.name, node.op_type, tuple(node.input), tuple(node.output))
                   for node in model.graph.node if node.op_type in RANDOM_OPS]
                  for model in models]
    if signatures[0] != signatures[1]:
        raise ValueError("Rewrite changed random operators; stochastic parity is unavailable")
    if not signatures[0]:
        return source, candidate, False
    models = [onnx.load(str(path)) for path in paths]
    seeded_paths = []
    for index, model in enumerate(models):
        for random_index, node in enumerate(node for node in model.graph.node
                                            if node.op_type in RANDOM_OPS):
            retained = [attribute for attribute in node.attribute if attribute.name != "seed"]
            del node.attribute[:]
            node.attribute.extend(retained)
            node.attribute.append(helper.make_attribute("seed", float(100 + random_index)))
        path = directory / f"seeded-{index}.onnx"
        onnx.save_model(model, str(path), save_as_external_data=True,
                        all_tensors_to_one_file=True, location=f"weights-{index}.bin",
                        size_threshold=1024)
        onnx.checker.check_model(str(path))
        seeded_paths.append(path)
    return *seeded_paths, True


def parse_shapes(specification):
    shapes = {}
    for field in specification.split(";"):
        if field:
            name, dimensions = field.split(":", 1)
            shapes[name] = [int(value) for value in dimensions.split(",")]
    return shapes


def token_bounds(source):
    model = onnx.load(str(source), load_external_data=False)
    sizes = {item.name: item.dims[0] for item in model.graph.initializer if item.dims}
    return {node.input[1]: min(sizes[node.input[0]], 256)
            for node in model.graph.node
            if node.op_type == "Gather" and len(node.input) >= 2
            and node.input[0] in sizes and sizes[node.input[0]] > 1}


def probe(inputs, seed, shapes, bounds=None):
    rng = np.random.default_rng(seed)
    values = {}
    times = [shapes.get(item.name, item.shape)[1] for item in inputs
             if item.type in ("tensor(float)", "tensor(float16)", "tensor(double)")
             and len(shapes.get(item.name, item.shape)) >= 3
             and isinstance(shapes.get(item.name, item.shape)[1], int)]
    time_length = times[0] if times else None
    for item in inputs:
        shape = shapes.get(item.name, item.shape)
        if any(not isinstance(dim, int) or dim < 1 for dim in shape):
            raise ValueError(f"CPU parity requires fixed input dimensions: {item.name}")
        kind = item.type
        name = item.name.lower()
        if kind in ("tensor(float)", "tensor(float16)", "tensor(double)"):
            dtype = {"tensor(float)": np.float32, "tensor(float16)": np.float16,
                     "tensor(double)": np.float64}[kind]
            values[item.name] = (rng.normal(size=shape) * 0.25).astype(dtype)
        elif kind in ("tensor(int32)", "tensor(int64)"):
            dtype = np.int32 if kind == "tensor(int32)" else np.int64
            value = np.zeros(shape, dtype=dtype)
            if "mask" in name:
                value.fill(1)
            elif "length" in name or "lens" in name:
                length = time_length or max(shape[-1], 1)
                value.fill(length if seed == 7 else max(length // 2, 1))
            elif bounds and item.name in bounds:
                value[:] = rng.integers(0, bounds[item.name], size=shape, dtype=dtype)
            values[item.name] = value
        elif kind == "tensor(bool)":
            values[item.name] = np.ones(shape, dtype=np.bool_)
        else:
            raise ValueError(f"Unsupported CPU parity input type: {item.name} {kind}")
    return values


def compatible_inputs(original, rewritten, shapes):
    if len(original) != len(rewritten):
        return False
    for before, after in zip(original, rewritten):
        if before.name != after.name or before.type != after.type:
            return False
        if len(before.shape) != len(after.shape):
            return False
        selected = shapes.get(before.name)
        if selected is None:
            if before.shape != after.shape:
                return False
            continue
        if len(selected) != len(before.shape):
            return False
        for dimensions in (before.shape, after.shape):
            if any(isinstance(dim, int) and dim > 0 and dim != chosen
                   for dim, chosen in zip(dimensions, selected)):
                return False
    return True


def compare(source, candidate, input_shape="", probe_inputs=()):
    if probe_inputs and len(probe_inputs) != 2:
        raise ValueError("Provide exactly two --probe-input NPZ files")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    with tempfile.TemporaryDirectory(prefix="onnx-parity-") as temporary:
        original_path, rewritten_path, stochastic = seeded_random_models(
            source, candidate, Path(temporary))
        if stochastic and len(probe_inputs) < 2:
            raise ValueError("Stochastic parity requires two valid --probe-input NPZ files")
        original = ort.InferenceSession(str(original_path), options,
                                        providers=["CPUExecutionProvider"])
        rewritten = ort.InferenceSession(str(rewritten_path), options,
                                         providers=["CPUExecutionProvider"])
        shapes = parse_shapes(input_shape)
        if not compatible_inputs(original.get_inputs(), rewritten.get_inputs(), shapes):
            raise ValueError("Rewrite changed the model input interface")
        if [item.name for item in original.get_outputs()] != [
                item.name for item in rewritten.get_outputs()]:
            raise ValueError("Rewrite changed the model output interface")
        rows = []
        bounds = token_bounds(source)
        for seed, input_path in zip((7, 19), probe_inputs or (None, None)):
            if input_path is None:
                feed = probe(original.get_inputs(), seed, shapes, bounds)
            else:
                with np.load(input_path, allow_pickle=False) as archive:
                    feed = {name: archive[name] for name in archive.files}
                if set(feed) != {item.name for item in original.get_inputs()}:
                    raise ValueError(f"Probe inputs differ from model interface: {input_path}")
            expected = original.run(None, feed)
            actual = rewritten.run(None, feed)
            for item, before, after in zip(original.get_outputs(), expected, actual):
                same_shape = before.shape == after.shape
                finite = np.isfinite(before).all() and np.isfinite(after).all()
                equal = bool(same_shape and finite and np.allclose(
                    before, after, rtol=1e-4, atol=1e-4))
                error = np.abs(before.astype(np.float64) - after.astype(np.float64)) if same_shape else None
                rows.append({"seed": seed, "output": item.name, "shape": list(after.shape),
                             "equal": equal,
                             "max_abs_error": float(error.max()) if error is not None and error.size else None})
        return {"status": "passed" if all(row["equal"] for row in rows) else "failed",
                "stochastic_probe_seeded": stochastic, "checks": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--input-shape", default="", help="Fixed dimensions used for ATC")
    parser.add_argument("--probe-input", action="append", type=Path, default=[],
                        help="Valid input NPZ; repeat for two stochastic probes")
    args = parser.parse_args()
    result = compare(args.source, args.candidate, args.input_shape, args.probe_input)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
