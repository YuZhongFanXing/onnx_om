#!/bin/bash
set -euo pipefail
base=$(cd -- "$(dirname -- "$0")/.." && pwd)
set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
set -u
export PATH="$base/.venv-atc/bin:$PATH"
export ASCEND_WORK_PATH="$base/npu/cache"
export ASCEND_PROCESS_LOG_PATH="$base/results/sensevoice_npu/ascend_logs"
export ASCEND_GLOBAL_LOG_LEVEL=3
export OMP_NUM_THREADS=2
export TE_PARALLEL_COMPILER=2
export CPLUS_INCLUDE_PATH='/usr/include/c++/11:/usr/include/aarch64-linux-gnu/c++/11:/usr/include/c++/11/backward'
export CPATH="$CPLUS_INCLUDE_PATH"
mkdir -p "$ASCEND_PROCESS_LOG_PATH"
exec atc --framework=5 --model=/root/models/sensevoice-ascend310b1/model.dequantized.onnx \
  --output=/root/models/sensevoice-ascend310b1/model_frames256 \
  --soc_version=Ascend310B1 --input_format=ND \
  --input_shape='x:1,256,560;x_length:1;language:1;text_norm:1' \
  --precision_mode=allow_fp32_to_fp16 --log=error
