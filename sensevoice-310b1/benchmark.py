"""Compare a compiled SenseVoice graph against saved CPU references."""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parents[1]
OUT = BASE / "results/sensevoice_npu"
MODEL = Path("/root/models/sensevoice-ascend310b1")


def decode(logits, length, tokens):
    ids = logits[0, : length + 4].argmax(axis=-1)
    ids = ids[np.r_[True, ids[1:] != ids[:-1]]]
    text = "".join(tokens[int(i)] for i in ids if i != 0)
    return re.sub(r"<\|.*?\|>", "", text).replace("▁", " ").strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["npu", "onnx"], default="npu")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    tokens = {}
    for line in Path("/root/models/sensevoice/tokens.txt").read_text().splitlines():
        token, index = line.rsplit(" ", 1)
        tokens[int(index)] = token
    reference = json.loads((OUT / "reference.json").read_text())
    arena = graph = None
    start = time.perf_counter()
    if args.backend == "npu":
        import acl

        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from acl_runtime import Arena, Graph, check

        check(acl.init(), "init")
        check(acl.rt.set_device(0), "device")
        arena = Arena()
        graph = Graph(MODEL / "model_frames256.om", arena)
    else:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        graph = ort.InferenceSession(
            str(MODEL / "model.dequantized.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
    result = {
        "backend": args.backend,
        "load_s": time.perf_counter() - start,
        "samples": [],
    }
    try:
        for sample in reference["samples"]:
            output = {
                "audio": sample["audio"],
                "duration_s": sample["duration_s"],
                "segments": [],
            }
            for entry in sample["segments"]:
                data = dict(np.load(OUT / entry["features"]))
                times, execute, texts = [], [], []
                for _ in range(args.repeats):
                    start = time.perf_counter()
                    if args.backend == "npu":
                        for key, value in data.items():
                            graph.put(key, value)
                        execute.append(graph.run())
                        logits = graph.read(0)
                    else:
                        logits = graph.run(None, data)[0]
                    if not np.isfinite(logits).all():
                        raise ValueError("Non-finite logits")
                    texts.append(decode(logits, int(data["x_length"][0]), tokens))
                    times.append(time.perf_counter() - start)
                name = entry["features"].replace(".npz", f".{args.backend}.npy")
                np.save(OUT / name, logits)
                row = {
                    "features": entry["features"],
                    "seconds": times,
                    "execute_s": execute,
                    "text": texts,
                    "cpu_text": entry["cpu_text"],
                    "frontend_s": entry["frontend_s"],
                }
                output["segments"].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
            result["samples"].append(output)
            (OUT / f"{args.backend}.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2)
            )
    finally:
        if args.backend == "npu":
            if graph is not None:
                graph.close()
            if arena is not None:
                arena.close()
            acl.rt.reset_device(0)
            acl.finalize()


if __name__ == "__main__":
    main()
