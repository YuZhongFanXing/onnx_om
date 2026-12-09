#!/usr/bin/env python3
"""Find two executable, shape-matched inputs for a fixed ONNX profile."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspect_onnx import validate_input_shape


def _inputs(model):
    initializers = {value.name for value in model.graph.initializer}
    return [value for value in model.graph.input if value.name not in initializers]


def _dimensions(inputs, shape):
    validate_input_shape(inputs, shape)
    declared = dict(part.strip().split(":", 1) for part in shape.split(";") if part.strip())
    return {value.name: tuple(int(part) for part in declared[value.name].split(","))
            if value.name in declared else tuple(dim.dim_value for dim in
                                                 value.type.tensor_type.shape.dim)
            for value in inputs}


def _candidate(inputs, dimensions, index):
    tokens = [value for value in inputs
              if value.type.tensor_type.elem_type in (onnx.TensorProto.INT32,
                                                      onnx.TensorProto.INT64)
              and len(dimensions[value.name]) == 2]
    sequence = dimensions[tokens[0].name][-1] if len(tokens) == 1 else None
    feed = {}
    for value in inputs:
        name = value.name
        shape = dimensions[name]
        dtype = np.dtype(onnx.helper.tensor_dtype_to_np_dtype(
            value.type.tensor_type.elem_type))
        if dtype.kind in "iu" and len(shape) == 2:
            array = np.full(shape, index // 3, dtype=dtype)
        elif dtype.kind in "iu" and len(shape) == 1 and sequence is not None \
                and "length" in name.lower():
            array = np.full(shape, sequence, dtype=dtype)
        elif dtype.kind == "f" and len(shape) == 1 and "scale" in name.lower():
            array = np.ones(shape, dtype=dtype)
            array[0] = 0.667
        elif dtype.kind == "f":
            array = np.full(shape, (0.01 * (index % 3)) if tokens else
                            (1.0 + 0.01 * index), dtype=dtype)
        elif dtype.kind in "iub":
            array = np.zeros(shape, dtype=dtype)
        else:
            raise ValueError(f"Cannot generate input dtype {dtype} for {name}")
        feed[name] = array
    return feed


def generate(source, shape, output_dir):
    source = Path(source).resolve()
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    model = onnx.load(str(source), load_external_data=False)
    inputs = _inputs(model)
    dimensions = _dimensions(inputs, shape)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(source), options,
                                   providers=["CPUExecutionProvider"])
    selected = None
    signature = None
    by_signature = {}
    failures = []
    for index in range(6):
        feed = _candidate(inputs, dimensions, index)
        try:
            outputs = session.run(None, feed)
        except Exception as exc:
            failures.append(f"candidate {index}: {type(exc).__name__}: {exc}")
            continue
        current = [(str(array.dtype), tuple(array.shape)) for array in outputs]
        if not all(np.isfinite(array).all() for array in outputs
                   if np.issubdtype(array.dtype, np.number)):
            failures.append(f"candidate {index}: non-finite output")
            continue
        key = tuple(current)
        previous = by_signature.get(key)
        if previous is None:
            by_signature[key] = feed
        elif any(not np.array_equal(feed[name], previous[name]) for name in feed):
            signature = current
            selected = (previous, feed)
            break
    if selected is None:
        raise ValueError("Could not find two executable inputs with matching output shapes: "
                         + "; ".join(failures[-3:]))
    output_dir.mkdir(parents=True, exist_ok=False)
    paths = [output_dir / f"probe-{index}.npz" for index in (1, 2)]
    for path, feed in zip(paths, selected):
        np.savez(path, **feed)
    return {"status": "validated", "inputs": [str(path) for path in paths],
            "output_signature": signature, "candidates_tried": index + 1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--input-shape", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(generate(args.source, args.input_shape, args.output_dir), indent=2))


if __name__ == "__main__":
    main()
