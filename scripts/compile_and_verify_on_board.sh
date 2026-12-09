#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
output=""
for ((index = 1; index <= $#; index++)); do
  if [[ ${!index} == --output ]]; then
    next=$((index + 1))
    if (( next > $# )); then
      echo "--output needs a prefix" >&2
      exit 2
    fi
    output=${!next}
  fi
done
if [[ ${1:-} != --compile || -z $output ]]; then
  echo "Usage: bash scripts/compile_and_verify_on_board.sh --compile MODEL.onnx --group GROUP --output PREFIX [OPTIONS]" >&2
  exit 2
fi

bash "$script_dir/../onnx_to_om.sh" "$@"
if [[ ! -s ${output}.om ]]; then
  echo "Compilation returned without a nonempty OM: ${output}.om" >&2
  exit 1
fi
bash "$script_dir/verify_om_on_board.sh" "${output}.om"
