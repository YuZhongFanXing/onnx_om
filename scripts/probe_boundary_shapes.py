#!/usr/bin/env python3
"""Observe ONNX intermediate tensor shapes on supplied, valid model inputs."""

import argparse
import copy
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_preparation import tensors  # noqa: E402


DTYPES = {
    np.dtype("float32"): "float32",
    np.dtype("float16"): "float16",
    np.dtype("int64"): "int64",
    np.dtype("int32"): "int32",
    np.dtype("bool"): "bool",
}


def _link_external_data(source, model, directory):
    for tensor in tensors(model):
        if tensor.data_location != onnx.TensorProto.EXTERNAL:
            continue
        location = dict((item.key, item.value) for item in tensor.external_data).get("location")
        if not location or Path(location).is_absolute():
            raise ValueError("External weight location must be relative to the ONNX file")
        target = (source.parent / location).resolve()
        if not target.is_relative_to(source.parent) or not target.is_file():
            raise ValueError(f"External weight is missing or outside the source directory: {location}")
        link = directory / location
        if link.exists():
            continue
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(target)


def probe(source, input_files, names):
    source = Path(source).resolve()
    if not input_files or not names or len(set(names)) != len(names):
        raise ValueError("Provide input NPZ files and unique boundary tensor names")
    onnx.checker.check_model(str(source))
    model = onnx.load(str(source), load_external_data=False)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    values = {value.name: value for value in (*inferred.graph.input, *inferred.graph.value_info,
                                             *inferred.graph.output)}
    available = {name for node in model.graph.node for name in node.output if name}
    available.update(value.name for value in model.graph.input)
    missing = set(names) - available
    if missing:
        raise ValueError(f"Unknown boundary tensors: {sorted(missing)}")
    for name in names:
        value = values.get(name)
        if (value is None or not value.type.HasField("tensor_type")
                or not value.type.tensor_type.elem_type):
            raise ValueError(f"Boundary type cannot be inferred: {name}")
    feeds = []
    for path in input_files:
        with np.load(path, allow_pickle=False) as archive:
            feeds.append({name: archive[name] for name in archive.files})
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    baseline = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    required = {item.name for item in baseline.get_inputs()}
    if set(feeds[0]) != required:
        raise ValueError("Input NPZ fields differ from graph inputs")
    baseline.run(None, feeds[0])
    observed = None
    with tempfile.TemporaryDirectory(prefix="onnx-boundary-") as temporary:
        directory = Path(temporary)
        _link_external_data(source, model, directory)
        candidate = directory / "probe.onnx"
        originals = {item.name for item in model.graph.output}
        for index, name in enumerate(names):
            if name in originals:
                continue
            value = values[name]
            if value.type.tensor_type.HasField("shape"):
                model.graph.output.append(copy.deepcopy(value))
                continue
            last_error = None
            for rank in (3, 2, 1, 4, 0, 5, 6):
                dimensions = [f"__probe_{index}_{axis}" for axis in range(rank)]
                model.graph.output.append(helper.make_tensor_value_info(
                    name, value.type.tensor_type.elem_type, dimensions))
                onnx.save_model(model, str(candidate))
                try:
                    session = ort.InferenceSession(str(candidate), options,
                                                   providers=["CPUExecutionProvider"])
                    observed_rank = session.run([name], feeds[0])[0].ndim
                except Exception as exc:
                    last_error = exc
                    observed_rank = -1
                if observed_rank == rank:
                    break
                model.graph.output.pop()
            else:
                raise ValueError(f"Boundary rank could not be observed: {name}: {last_error}")
        onnx.save_model(model, str(candidate))
        onnx.checker.check_model(str(candidate))
        session = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
        required = {item.name for item in session.get_inputs()}
        for path, feed in zip(input_files, feeds):
            if set(feed) != required:
                raise ValueError(f"Input NPZ fields differ from graph inputs: {path}")
            outputs = session.run(list(names), feed)
            current = []
            for name, array in zip(names, outputs):
                dtype = DTYPES.get(array.dtype)
                if dtype is None or any(size < 1 for size in array.shape):
                    raise ValueError(f"Unsupported dtype or empty boundary dimension: {name}")
                current.append({"name": name, "dtype": dtype, "shape": list(array.shape)})
            if observed is not None and current != observed:
                raise ValueError(f"Boundary shape or dtype differs across input probes: {path}")
            observed = current
    return {"status": "observed", "source": str(source), "inputs": [str(path) for path in input_files],
            "boundaries": observed,
            "boundary_shapes": [f"{item['name']}:{item['dtype']}:{','.join(map(str, item['shape']))}"
                                for item in observed]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--inputs", action="append", type=Path, required=True)
    parser.add_argument("--tensor", action="append", required=True, dest="tensors")
    args = parser.parse_args()
    print(json.dumps(probe(args.source, args.inputs, args.tensors), indent=2))


if __name__ == "__main__":
    main()
