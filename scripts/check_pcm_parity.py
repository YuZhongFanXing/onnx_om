#!/usr/bin/env python3
"""Compare a float waveform boundary plus host PCM conversion to the source."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.check_rewrite_parity import parse_shapes, probe


def compare(source, candidate, adapter, input_shape):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    original = ort.InferenceSession(str(source), options, providers=["CPUExecutionProvider"])
    extracted = ort.InferenceSession(str(candidate), options, providers=["CPUExecutionProvider"])
    if [(item.name, item.shape, item.type) for item in original.get_inputs()] != [
            (item.name, item.shape, item.type) for item in extracted.get_inputs()]:
        raise ValueError("PCM extraction changed the input interface")
    if ([item.name for item in original.get_outputs()] != [adapter["source_output"]]
            or [item.name for item in extracted.get_outputs()] != [adapter["float_output"]]):
        raise ValueError("PCM extraction changed the expected output boundary")
    checks = []
    for seed in (7, 19):
        feed = probe(original.get_inputs(), seed, parse_shapes(input_shape))
        expected = original.run(None, feed)[0]
        floating = extracted.run(None, feed)[0]
        if adapter["scale"] is not None:
            floating = floating * np.float32(adapter["scale"])
        actual = floating.astype(np.int16)
        equal = bool(expected.shape == actual.shape and np.isfinite(floating).all()
                     and np.array_equal(expected, actual))
        checks.append({"seed": seed, "shape": list(actual.shape), "equal": equal,
                       "differing_samples": int(np.count_nonzero(expected != actual))
                       if expected.shape == actual.shape else None})
    return {"status": "passed" if all(row["equal"] for row in checks) else "failed",
            "checks": checks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("--input-shape", required=True)
    args = parser.parse_args()
    report = compare(args.source, args.candidate, json.loads(args.adapter.read_text()),
                     args.input_shape)
    print(json.dumps(report, indent=2))
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
