# SenseVoice → OM on Orange Pi AI Pro 20T (Ascend310B1)

Historical reference: for current day-to-day conversion, run
`bash onnx_to_om.sh /path/to/model.onnx` from the repository root.
The unified entry automatically uses the generalized adapter based on this case.

The original, working compilation path used to produce
`/root/models/sensevoice-ascend310b1/model_frames256.om`. It is kept here as a
self-contained record so that the same graph can be reproduced without the
surrounding test tree.

This is **not** the generic `onnx_to_om.sh` workflow. The generic wrapper compiles
an arbitrary ONNX and stops there. This path exists because the deployed
SenseVoice ONNX is an INT8 graph, and because the compiled `.om` is unusable
without the matching frontend metadata and a numerical check against the CPU
reference.

## What the compiled graph is

| Item | Value |
|---|---|
| Source ONNX | `model.int8.onnx`, SHA256 `c71f0ce0…cd51` (239,233,841 bytes) |
| Graph produced | `model.dequantized.onnx` (937,634,389 bytes) |
| Compiled OM | `model_frames256.om` (490,835,552 bytes) |
| Target | `Ascend310B1`, `--input_format=ND`, `--precision_mode=allow_fp32_to_fp16` |
| Inputs | `x` FP32 `[1,256,560]`, `x_length` INT32 `[1]`, `language` INT32 `[1]`, `text_norm` INT32 `[1]` |
| Output | `logits` FP32 `[1,256,25055]` |
| Opset | 13 |

## Pipeline

```
model.int8.onnx  (INT8 quantized graph)
      │
      │ export.py      dequantize weights, drop dynamic activation quantization,
      │                widen the padding mask, emit frontend.json
      ▼
model.dequantized.onnx  (float graph)
      │
      │ prepare.py     fbank + LFR + CMVN, pad to 256 frames, save per-segment
      │                input npz and the INT8 CPU reference text
      ▼
reference.json + <sample>_<n>.npz
      │
      │ compile.sh     source CANN, call atc
      ▼
model_frames256.om
      │
      │ benchmark.py   run the OM through ACL, decode CTC, compare with the
      │                CPU reference
      ▼
npu.json / onnx.json / numerical_check.json
```

`export.py` inverts the stored INT8 weight quantization and removes dynamic
activation quantization. It does **not** recover the original FP32 checkpoint:
the restored weights are `(q - zero_point) * scale` over the INT8 values that
were published. Accuracy must therefore be checked against the INT8 CPU
reference, which `numerical_check.json` records.

The frontend follows the sherpa-onnx C++ SenseVoice frontend: 16 kHz audio,
80-bin Hamming fbank with snip edges and high frequency 0, 7-frame LFR with
shift 6 and repeated edge context, then embedded CMVN. The compiled graph is
fixed at 256 padded LFR frames; the true length travels separately in
`x_length`. Greedy CTC decoding drops blanks, repeats and metadata tokens.

## Files

| File | Purpose |
|---|---|
| `export.py` | INT8 graph → float graph, writes `frontend.json` and `provenance.json` |
| `prepare.py` | Audio → padded input tensors and INT8 CPU reference |
| `compile.sh` | `atc` invocation for `Ascend310B1` |
| `benchmark.py` | Run OM (ACL) or ONNX (ORT) and compare against the reference |
| `acl_runtime.py` | **Missing**: `Arena`/`Graph`/`check` ACL wrapper used by `--backend npu` |
| `segments.py` | Split audio at quiet intervals under the 15 s encoder limit |
| `reference/` | Recorded logs and measured results from the original run |

## Reproduce

Paths are absolute in the original scripts and are reproduced unchanged; adjust
them if the model directories move.

```sh
# 1. dequantize (writes model.dequantized.onnx and frontend.json)
python3 export.py

# 2. CPU reference (needs sherpa_onnx, kaldi_native_fbank, soundfile)
python3 prepare.py

# 3. compile
source /usr/local/Ascend/ascend-toolkit/set_env.sh
bash compile.sh

# 4. compare OM against the CPU reference
python3 benchmark.py --backend npu
python3 benchmark.py --backend onnx --repeats 1
```

`compile.sh` pins the values that mattered on this board:

```sh
export OMP_NUM_THREADS=2
export TE_PARALLEL_COMPILER=2
export CPLUS_INCLUDE_PATH='/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11:/usr/include/c++/11/backward'
```

Three cores with roughly 11 GB available is not enough headroom to compile a
937 MB graph at full parallelism.

## Recorded result

`reference/compile.log`:

```
ATC start working now, please wait for a moment.
.............................................................................................
ATC run success, welcome to the next use.
```

The original graph compiled on the first attempt. No operator rejection, no
shape-inference retry, no opset downgrade.

`reference/numerical_check.json`:

```json
{
  "valid_logits_shape": [1, 87, 25055],
  "finite": true,
  "cosine": 0.9999914765357971,
  "argmax_frame_agreement": 1.0,
  "max_abs_difference": 0.028657913208007812
}
```

Compilation took roughly 40 minutes wall clock from export start (09:59) to
`ATC run success` (10:40), including preparation and validation steps.

## Assumptions that do not generalise

The scripts carry assertions that hold for this specific published graph and
make them stop on any other SenseVoice export:

| Location | Assumption |
|---|---|
| `export.py` | exactly 281 `MatMulInteger` nodes |
| `export.py` | one node named `/encoder/ReduceMax` |
| `export.py` | mask extends by 4 prompt frames |
| `prepare.py` | 256 padded frames is sufficient for every segment |
| `prepare.py` | `language=0` (auto), `text_norm=14` (with ITN) |

A differently exported SenseVoice (float graph, fine-tuned weights, MLT
checkpoint, or a graph without quantization) will fail these assertions rather
than silently produce a mismatched OM.

## Requirements

Python with `onnx`, `numpy`, `sherpa_onnx`, `kaldi_native_fbank` and
`soundfile`. NPU execution additionally needs `acl`, an `acl_runtime` module
providing `Arena`, `Graph` and `check`, and access to `/dev/davinci*`. The
`acl_runtime` module was not captured here; `benchmark.py --backend onnx`
works without it. Compilation needs write access to the model variant directory
and the CANN toolkit on `PATH`.

Sources: [sherpa-onnx SenseVoice implementation](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/offline-recognizer-sense-voice-impl.h),
[LFR](https://github.com/k2-fsa/sherpa-onnx/blob/master/sherpa-onnx/csrc/lfr.cc),
[Ascend models](https://k2-fsa.github.io/sherpa/onnx/ascend/models.html).
