#!/usr/bin/env python3
"""Extract and verify estimator steps from a recognizable sampled ONNX graph."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from graph_preparation import source_assets
from scripts.extract_subgraph import extract, parse_shape
from scripts.probe_boundary_shapes import _link_external_data, probe


ROOT = Path(__file__).resolve().parents[1]


def propose(source, scope="first"):
    if scope not in {"first", "all"}:
        raise ValueError(f"Unknown flow scope: {scope}")
    source = Path(source).resolve()
    model = onnx.load(str(source), load_external_data=False)
    onnx.checker.check_model(str(source))
    nodes = list(model.graph.node)
    producers = {name: index for index, node in enumerate(nodes)
                 for name in node.output if name}
    randoms = [(index, node) for index, node in enumerate(nodes)
               if node.op_type == "RandomNormalLike" and not node.domain]
    if len(randoms) != 1 or len(randoms[0][1].input) != 1:
        raise ValueError("Expected one standard RandomNormalLike before the first estimator step")
    random_index, random_node = randoms[0]
    consumers = [(index, node) for index, node in enumerate(nodes)
                 if random_node.output[0] in node.input]
    if (len(consumers) != 1 or consumers[0][1].op_type != "Mul"
            or len(consumers[0][1].output) != 1):
        raise ValueError("Noise must feed one initial-state Mul")
    state_index, state_node = consumers[0]
    state = state_node.output[0]
    updates = [(index, node) for index, node in enumerate(nodes)
               if index > state_index and node.op_type == "Add" and state in node.input]
    if len(updates) != 1:
        raise ValueError("Expected one direct first-step state update")
    update_index, update = updates[0]
    scaled = next(name for name in update.input if name != state)
    scaled_node = nodes[producers[scaled]]
    if scaled_node.op_type != "Mul" or len(scaled_node.input) != 2:
        raise ValueError("First-step update must scale one estimator output")
    constants = {item.name for item in model.graph.initializer}
    constants.update(node.output[0] for node in nodes
                     if node.op_type == "Constant" and not node.input and len(node.output) == 1)
    estimator_inputs = [name for name in scaled_node.input if name not in constants]
    if len(estimator_inputs) != 1:
        raise ValueError("First-step scale must be a constant and an estimator output")
    estimator_output = estimator_inputs[0]
    end_index = producers.get(estimator_output, -1)
    if not state_index < end_index < update_index:
        raise ValueError("Estimator output is outside the first state update")
    if any(node.op_type.startswith("Random") or node.op_type in {"If", "Loop", "Scan"}
           for node in nodes[state_index + 1:end_index + 1]):
        raise ValueError("First estimator step still contains random or control-flow operators")
    state_updates = [update.output[0]]
    if scope == "all":
        current_state = update.output[0]
        current_index = update_index
        while True:
            later = [(index, node) for index, node in enumerate(nodes)
                     if index > current_index and node.op_type == "Add"
                     and current_state in node.input]
            if not later:
                break
            if len(later) != 1:
                raise ValueError("State update branches into multiple later steps")
            next_index, next_update = later[0]
            if len(next_update.input) != 2 or len(next_update.output) != 1:
                raise ValueError("Later state update has an unexpected interface")
            scaled_name = next(name for name in next_update.input if name != current_state)
            scaled_index = producers.get(scaled_name, -1)
            if not current_index < scaled_index < next_index:
                raise ValueError("Later state update does not follow the current state")
            scaled_node = nodes[scaled_index]
            if scaled_node.op_type != "Mul" or len(scaled_node.input) != 2:
                raise ValueError("Later state update must scale an estimator output")
            estimator_names = [name for name in scaled_node.input if name not in constants]
            if len(estimator_names) != 1:
                raise ValueError("Later step scale must have one constant and one estimate")
            if any(node.op_type.startswith("Random") or node.op_type in {"If", "Loop", "Scan"}
                   for node in nodes[current_index + 1:next_index + 1]):
                raise ValueError("Later flow step contains random or control-flow operators")
            current_state = next_update.output[0]
            current_index = next_index
            state_updates.append(current_state)
    graph_inputs = {item.name for item in model.graph.input}
    frontier = []
    for node in nodes[state_index + 1:end_index + 1]:
        for name in node.input:
            if (name and name not in constants and producers.get(name, -1) <= state_index
                    and name not in frontier):
                frontier.append(name)
    condition = random_node.input[0]
    if state not in frontier or condition not in frontier:
        raise ValueError("State and conditioning tensors do not bound the estimator")
    boundary_inputs = [state, condition] + [name for name in frontier
                                            if name not in {state, condition}
                                            and name not in graph_inputs]
    if len(boundary_inputs) < 2 or len(boundary_inputs) > 12:
        raise ValueError("Estimator has too many unresolved boundary inputs")
    return {"source": str(source), "source_assets": source_assets(source, model),
            "inputs": boundary_inputs,
            "output": state_updates[-1] if scope == "all" else estimator_output,
            "state": state, "source_inputs": [name for name in frontier
                                              if name in graph_inputs and name not in boundary_inputs],
            "nodes_between_state_and_output": end_index - state_index,
            "detection": "first-random-state-update", "scope": scope,
            "state_updates": state_updates}


def compare(source, candidate, probes, names, shapes):
    model = onnx.load(str(source), load_external_data=False)
    original_outputs = {item.name for item in model.graph.output}
    for name in names:
        if name not in original_outputs:
            dtype, shape = shapes[name]
            model.graph.output.append(helper.make_tensor_value_info(name, dtype, shape))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    with tempfile.TemporaryDirectory(prefix="onnx-flow-parity-") as temporary:
        directory = Path(temporary)
        _link_external_data(Path(source).resolve(), model, directory)
        reference_path = directory / "source.onnx"
        onnx.save_model(model, str(reference_path))
        reference = ort.InferenceSession(str(reference_path), options,
                                         providers=["CPUExecutionProvider"])
        component = ort.InferenceSession(str(candidate), options,
                                         providers=["CPUExecutionProvider"])
        rows = []
        for path in probes:
            with np.load(path, allow_pickle=False) as archive:
                feed = {name: archive[name] for name in archive.files}
            if set(feed) != {item.name for item in reference.get_inputs()}:
                raise ValueError(f"Probe fields differ from original inputs: {path}")
            observed = dict(zip(names, reference.run(names, feed)))
            component_feed = {item.name: observed.get(item.name, feed.get(item.name))
                              for item in component.get_inputs()}
            if any(value is None for value in component_feed.values()):
                raise ValueError("Extracted component has an unobserved input")
            output = component.run(None, component_feed)[0]
            expected = observed[names[-1]]
            equal = bool(output.shape == expected.shape and
                         np.isfinite(output).all() and np.isfinite(expected).all() and
                         np.allclose(output, expected, rtol=1e-5, atol=1e-5))
            rows.append({"inputs": str(path), "shape": list(output.shape), "equal": equal,
                         "max_abs_error": float(np.max(np.abs(output - expected)))
                         if output.size and output.shape == expected.shape else None})
    return {"status": "passed" if all(row["equal"] for row in rows) else "failed",
            "checks": rows}


def pipeline(source, output, mode, input_files=(), scope="first"):
    proposal = propose(source, scope)
    if mode == "plan":
        return {"status": "boundary_candidate", "proposal": proposal}
    if len(input_files) != 2:
        raise ValueError("Prepare and compile require two valid --inputs NPZ files")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    report = {"status": "preparing", "proposal": proposal,
              "inputs": [str(Path(path).resolve()) for path in input_files],
              "compiled": False, "board_status": "not_run"}
    started = time.monotonic()
    try:
        requested = list(dict.fromkeys((*proposal["inputs"], *proposal["source_inputs"],
                                         proposal["output"])))
        observation = probe(Path(source), input_files, requested)
        observed = {item["name"]: (parse_shape(spec)[1], item["shape"])
                    for item, spec in zip(observation["boundaries"],
                                          observation["boundary_shapes"])}
        report["shape_observation"] = observation
        stem = "estimator" if scope == "first" else "sampler"
        candidate = output / f"{stem}.onnx"
        shapes = [(name, *observed[name]) for name in
                  (*proposal["inputs"], proposal["output"])]
        report["extraction"] = extract(source, candidate, proposal["inputs"],
                                       [proposal["output"]], shapes)
        report["cpu_parity"] = compare(source, candidate, input_files, requested, observed)
        if report["cpu_parity"]["status"] != "passed":
            raise RuntimeError("Extracted flow component differs from the original graph")
        current_assets = source_assets(Path(source).resolve(), onnx.load(
            str(source), load_external_data=False))
        if current_assets != proposal["source_assets"]:
            raise RuntimeError("Original ONNX or external weights changed during preparation")
        input_shape = ";".join(
            f"{name}:{','.join(map(str, observed[name][1]))}"
            for name in report["extraction"]["inputs"])
        report["input_shape"] = input_shape
        if mode == "prepare":
            report["status"] = "prepared"
            return report
        prefix = output / stem
        if scope == "first":
            command = ["bash", str(ROOT / "onnx_to_om.sh"), "--compile", str(candidate),
                       "--group", "flow-estimator", "--feature-input", proposal["state"],
                       "--primary-output", proposal["output"], "--input-shape", input_shape,
                       "--output", str(prefix)]
        else:
            command = ["bash", str(ROOT / "onnx_to_om.sh"), str(candidate), str(prefix),
                       input_shape]
        report["compile_command"] = command
        with (output / "compile.log").open("w") as log:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                                    check=False)
        report["compile_returncode"] = result.returncode
        artifact = Path(str(prefix) + ".om")
        if result.returncode or not artifact.is_file() or artifact.stat().st_size == 0:
            raise RuntimeError("ATC failed; inspect compile.log and the group result")
        report.update(status="compiled", compiled=True, om=str(artifact),
                      om_bytes=artifact.stat().st_size)
        return report
    except BaseException as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        report["elapsed_seconds"] = time.monotonic() - started
        (output / "auto-report.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "prepare", "compile"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--inputs", action="append", type=Path, default=[])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--scope", choices=("first", "all"), default="first",
                        help="First estimator or all recognized fixed flow steps")
    args = parser.parse_args()
    if args.mode != "plan" and args.output is None:
        parser.error("Prepare and compile require --output")
    print(json.dumps(pipeline(args.source, args.output, args.mode, args.inputs,
                              args.scope), indent=2))


if __name__ == "__main__":
    main()
