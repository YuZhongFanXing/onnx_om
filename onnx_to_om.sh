#!/usr/bin/env bash
set -euo pipefail

# Set a default model here or pass its path on the command line.
MODEL_PATH=""

usage() {
  cat <<'EOF'
Usage: onnx_to_om.sh [MODEL.onnx [OUTPUT_PREFIX] [INPUT_SHAPE]]
       onnx_to_om.sh --check-env
       onnx_to_om.sh --plan MODEL.onnx --group GROUP [--input-shape SHAPES]
       onnx_to_om.sh --prepare MODEL.onnx --group GROUP --output PREFIX [OPTIONS]
       onnx_to_om.sh --compile MODEL.onnx --group GROUP --output PREFIX [OPTIONS]
       onnx_to_om.sh --list-groups
       onnx_to_om.sh --describe-contract GROUP
       onnx_to_om.sh --full-plan MODEL.onnx [--manifest BOUNDARIES.json]
       onnx_to_om.sh --full-prepare MODEL.onnx --manifest BOUNDARIES.json --output DIR
       onnx_to_om.sh --full-compile MODEL.onnx --manifest BOUNDARIES.json --output DIR
       onnx_to_om.sh --auto-parallel-compile MODEL.onnx --output DIR [--tokens N --frames N]
       onnx_to_om.sh --auto-flow-compile MODEL.onnx --inputs A.npz --inputs B.npz --output DIR [--scope first|all]
       onnx_to_om.sh --auto-plan MODEL.onnx [--inputs A.npz --inputs B.npz | --generate-inputs]
       onnx_to_om.sh --auto-compile MODEL.onnx --output DIR [--inputs A.npz --inputs B.npz | --generate-inputs]

Convert ONNX to OM with Huawei CANN ATC for Ascend310B1.
Grouped text backbones: --group text-encoder --token-input NAME --primary-output NAME.
Grouped dynamic inputs require all fixed dimensions; no default token length is assumed.
Eligible groups automatically retry unresolved shape proofs with direct ATC validation.
--allow-unproven-shapes opts into that route immediately; --prepare remains strict.
OUTPUT_PREFIX defaults to MODEL without .onnx; ATC appends .om.
Without MODEL.onnx, use MODEL_PATH at the top of this script.
SenseVoice is detected and prepared automatically (default 256 feature frames).
The exact historical SenseVoice ONNX at 256 frames uses its proven export graph
and skips automatic fallback unless AUTO_FALLBACK=1 is set explicitly.
SENSEVOICE_FRAMES overrides its default frame count.
An explicit INPUT_SHAPE selects the advanced ATC path without model adaptation.
INPUT_SHAPE is optional for static models and single-input INT64 input_ids
models (default batch 1, 128 tokens). Other dynamic models need concrete
dimensions for every input. Example:
  'x:1,256,560;x_length:1;language:1;text_norm:1'

Environment overrides: SOC_VERSION, ATC_INPUT_FORMAT, ONNX_PYTHON, ATC_PRECISION_MODE.
For cross-architecture compilation, set ATC_HOST_ENV_OS and ATC_HOST_ENV_CPU together.
ATC_FUSION_SWITCH_FILE applies from the first attempt and persists across graph retries.
After ATC failure: ONNX Simplifier and shape inference are tried automatically
(AUTO_FALLBACK=0 disables).
Optional later retries: FALLBACK_OPSET and FALLBACK_FUSION_SWITCH_FILE.
Model-specific MSIT EmptySliceFix: FALLBACK_MSIT_EMPTY_SLICE=1 (opt-in).
EOF
}

case ${1:-} in
  --auto-plan|--auto-compile)
    mode=${1#--auto-}
    shift
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    exec "${ONNX_RUNTIME_PYTHON:-${ONNX_PYTHON:-python3}}" "$script_dir/scripts/auto_compile.py" "$mode" "$@"
    ;;
  --auto-flow-plan|--auto-flow-prepare|--auto-flow-compile)
    mode=${1#--auto-flow-}
    shift
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    exec "${ONNX_RUNTIME_PYTHON:-${ONNX_PYTHON:-python3}}" "$script_dir/scripts/auto_flow_step.py" "$mode" "$@"
    ;;
  --auto-parallel-plan|--auto-parallel-prepare|--auto-parallel-compile)
    mode=${1#--auto-parallel-}
    shift
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    exec "${ONNX_PYTHON:-python3}" "$script_dir/scripts/auto_parallel_pipeline.py" "$mode" "$@"
    ;;
  --full-plan|--full-prepare|--full-compile)
    mode=${1#--full-}
    shift
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    exec "${ONNX_PYTHON:-python3}" "$script_dir/scripts/full_graph.py" "$mode" "$@"
    ;;
  --plan|--prepare|--compile|--group|--describe-contract|--recognize)
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    exec "${ONNX_PYTHON:-python3}" "$script_dir/model_groups.py" "$@"
    ;;
  --list-groups)
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
    shift
    exec "${ONNX_PYTHON:-python3}" "$script_dir/model_groups.py" --list "$@"
    ;;
esac

if [[ ${1:-} == -h || ${1:-} == --help ]]; then
  usage
  exit 0
fi
if [[ ${1:-} == --check-env ]]; then
  script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
  exec python3 -B "$script_dir/check_dependencies.py"
fi
if (( $# == 0 )) && [[ -n $MODEL_PATH ]]; then
  set -- "$MODEL_PATH"
fi
if (( $# < 1 || $# > 3 )); then
  usage >&2
  exit 2
fi

model=$1
output=${2:-${model%.onnx}}
input_shape=${3:-}
soc_version=${SOC_VERSION:-Ascend310B1}
input_format=${ATC_INPUT_FORMAT:-}
onnx_python=${ONNX_PYTHON:-python3}
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)

if [[ ! -f $model || $model != *.onnx ]]; then
  echo "Expected an existing .onnx file: $model" >&2
  exit 2
fi
if [[ $output == *.om ]]; then
  echo "OUTPUT_PREFIX must not include the .om extension: $output" >&2
  exit 2
fi
if [[ -e ${output}.om ]]; then
  echo "Output already exists: ${output}.om (choose another prefix)" >&2
  exit 2
fi
if [[ -e ${output}.atc.log ]]; then
  echo "Compilation log already exists: ${output}.atc.log (choose another prefix)" >&2
  exit 2
fi
if [[ -e ${output}.work || -e ${output}.report.json ]]; then
  echo "Previous compilation artifacts exist for $output (choose another prefix)." >&2
  exit 2
fi
if ! command -v "$onnx_python" >/dev/null 2>&1; then
  echo "Python not found: $onnx_python (install Python and the onnx package)." >&2
  exit 2
fi
if ! "$onnx_python" -c 'import onnx' >/dev/null 2>&1; then
  echo "Cannot import 'onnx' with $onnx_python. Run: bash onnx_to_om.sh --check-env" >&2
  exit 2
fi
# ATC invokes Python helpers through PATH; keep them in the same environment
# as the requested ONNX interpreter (notably CANN's NumPy 1.x dependency).
onnx_python_path=$(command -v "$onnx_python")
onnx_python_dir=$(cd -- "$(dirname -- "$onnx_python_path")" && pwd)
export PATH="$onnx_python_dir:$PATH"
if ! command -v atc >/dev/null 2>&1; then
  env_script=/usr/local/Ascend/ascend-toolkit/set_env.sh
  if [[ ! -f $env_script ]]; then
    echo "ATC not found; source the CANN set_env.sh first." >&2
    exit 2
  fi
  set +u
  source "$env_script"
  set -u
fi
if ! command -v atc >/dev/null 2>&1; then
  echo "ATC is still unavailable after loading CANN environment." >&2
  exit 2
fi

# The specialized entry calls back with an explicit shape, so it cannot recurse.
if [[ -z $input_shape ]]; then
  if family=$("$onnx_python" "$script_dir/inspect_onnx.py" "$model" --model-family 2>/dev/null); then
    if [[ $family == sensevoice ]]; then
      options=()
      if [[ -n ${SENSEVOICE_FRAMES:-} ]]; then
        options+=(--frames "$SENSEVOICE_FRAMES")
      fi
      exec "$onnx_python" "$script_dir/sensevoice/compile.py" --compile "$model" --output "$output" "${options[@]}"
    fi
  fi
fi

mkdir -p -- "$(dirname -- "$output")"
log=${output}.atc.log
if [[ -z $input_shape ]]; then
  if input_shape=$("$onnx_python" "$script_dir/inspect_onnx.py" "$model" --resolve-default-shape 2>&1); then
    :
  else
    echo "$input_shape" | tee "$log" >&2
    echo "Could not choose a default input shape. Inspect the ONNX and specify INPUT_SHAPE." | tee -a "$log" >&2
    exit 2
  fi
fi

toolkit_root=$(dirname -- "$(dirname -- "$(command -v atc)")")
version_info=$toolkit_root/$(uname -m)-linux/ascend_toolkit_install.info
cann_version=unknown
if [[ -f $version_info ]]; then
  cann_version=$(sed -n 's/^version=//p' "$version_info")
  cann_version=${cann_version:-unknown}
fi

preflight() {
  printf 'Model SHA256: '
  sha256sum -- "$model" || return $?
  printf 'CANN version: %s\nSoC version: %s\n' "$cann_version" "$soc_version"
  "$onnx_python" -u "$script_dir/inspect_onnx.py" "$model" \
    --input-shape "$input_shape" || return $?
  printf 'Selected input shape: %s\n' "${input_shape:-<ONNX static shape>}"
}
if preflight 2>&1 | tee "$log"; then
  :
else
  status=$?
  echo "Preflight failed (exit $status). ATC was not started. Log: $log" | tee -a "$log"
  exit "$status"
fi
if "$onnx_python" -u "$script_dir/compile_with_fallback.py" "$model" "$output" \
    --shape "$input_shape" --soc "$soc_version" --input-format "$input_format" \
    2>&1 | tee -a "$log"; then
  :
else
  status=$?
  echo "Compilation workflow failed (exit $status). Log: $log" | tee -a "$log"
  exit "$status"
fi

if [[ ! -s ${output}.om ]]; then
  echo "ATC exited successfully, but ${output}.om is missing or empty. Check $log." | tee -a "$log" >&2
  exit 1
fi
echo "Created ${output}.om; log: $log" | tee -a "$log"
