#!/usr/bin/env python3
"""Generate reviewed structural profiles from installed reference ONNX graphs."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from model_groups import graph_signature


def generate(model_root):
    """Derive profiles and input shapes from installed reference files."""
    profiles = []
    for frames in (96, 512, 1024):
        relative = f"matcha-acoustic-split-ascend310b1/estimator_{'96' if frames == 96 else 'bucket_' + str(frames)}_opt.onnx"
        profiles.append(
            {
                "group": "matcha-estimator",
                "reference": relative,
                "runtime_boundary": "Prepared estimator only; text frontend, prefix, noise and Euler scheduling remain on CPU",
            }
        )
    profiles.append(
        {
            "group": "vocos",
            "reference": "vocos/vocos-16khz-univ.onnx",
            "input_shape": "mels:1,80,256",
            "runtime_boundary": "16 kHz mag/x/y network only; inverse STFT and chunk assembly remain on CPU",
        }
    )
    for profile in profiles:
        source = model_root / profile["reference"]
        model = onnx.load(str(source), load_external_data=False)
        if profile["group"] == "matcha-estimator":
            profile["input_shape"] = ";".join(
                value.name
                + ":"
                + ",".join(str(d.dim_value) for d in value.type.tensor_type.shape.dim)
                for value in model.graph.input
                if value.type.tensor_type.shape.dim
            )
        profile["required_metadata"] = {
            p.key: p.value for p in model.metadata_props if p.key == "sample_rate"
        }
        profile["feature_input"] = (
            "state" if profile["group"] == "matcha-estimator" else model.graph.input[0].name
        )
        if profile["feature_input"] not in {value.name for value in model.graph.input}:
            raise ValueError("Reference component's declared input role is missing")
        profile["primary_output"] = model.graph.output[0].name
        profile["graph_signature"] = graph_signature(model, source.parent)
        digest = hashlib.sha256()
        with source.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        profile["reference_sha256"] = digest.hexdigest()
    return json.dumps({"schema_version": 1, "profiles": profiles}, indent=2) + "\n"


def main():
    """Generate or check the reference registry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = generate(args.model_root)
    target = ROOT / "model-groups.json"
    if args.check:
        if not target.exists() or target.read_text() != content:
            parser.exit(
                1, "Model group profiles differ; regenerate from the reviewed reference files\n"
            )
    else:
        target.write_text(content)


if __name__ == "__main__":
    main()
