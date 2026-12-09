#!/usr/bin/env python3
"""Find two text inputs whose predicted duration matches a fixed frame profile."""

import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort


def find(component, duration_output, tokens, frames, output_dir,
         token_input="x", length_input="x_lengths", scale_input="scales"):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(component), options, providers=["CPUExecutionProvider"])
    if {value.name for value in session.get_inputs()} != {
            token_input, length_input, scale_input}:
        raise ValueError("Text component input roles do not match its interface")
    if duration_output not in {value.name for value in session.get_outputs()}:
        raise ValueError("Duration boundary is missing from the extracted component")
    paths = []
    for token in (0, 1):
        for power in range(15):
            scale = 2.0 ** -power
            feed = {token_input: np.full((1, tokens), token, dtype=np.int64),
                    length_input: np.array([tokens], dtype=np.int64),
                    scale_input: np.array([scale, 1.0, 1.0], dtype=np.float32)}
            durations = session.run([duration_output], feed)[0]
            if (durations.shape == (1, tokens) and np.isfinite(durations).all()
                    and np.all(durations >= 0) and int(durations.sum()) == frames):
                path = output_dir / f"parity-token-{token}.npz"
                np.savez(path, **feed)
                paths.append({"path": str(path), "token": token,
                              "duration_scale": scale, "frames": frames})
                break
        else:
            raise ValueError(f"No bounded duration scale produced {frames} frames for token {token}")
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", type=Path)
    parser.add_argument("--duration-output", required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--token-input", default="x")
    parser.add_argument("--length-input", default="x_lengths")
    parser.add_argument("--scale-input", default="scales")
    args = parser.parse_args()
    if args.tokens < 1 or args.frames < 1:
        parser.error("Token and frame lengths must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(json.dumps(find(args.component, args.duration_output, args.tokens, args.frames,
                          args.output_dir, args.token_input, args.length_input,
                          args.scale_input), indent=2))


if __name__ == "__main__":
    main()
