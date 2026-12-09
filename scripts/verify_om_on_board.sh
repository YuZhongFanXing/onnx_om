#!/usr/bin/env bash
set -euo pipefail

if (( $# != 1 )) || [[ ! -s $1 || $1 != *.om ]]; then
  echo "Usage: bash scripts/verify_om_on_board.sh /path/to/model.om" >&2
  exit 2
fi

om=$(realpath -- "$1")
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
target=${BOARD_SSH_TARGET:-root@127.0.0.1}
port=${BOARD_SSH_PORT:-22221}
key=${BOARD_SSH_KEY:-/root/.ssh/id_ed25519_orangepi_transfer}
remote_root=${BOARD_SMOKE_ROOT:-/root/pipecat/test/onnx_om/om-smoke}
if [[ ! -r $key || ! $port =~ ^[0-9]+$ || ! $remote_root =~ ^/[A-Za-z0-9_./-]+$ ]]; then
  echo "Check BOARD_SSH_KEY, BOARD_SSH_PORT and BOARD_SMOKE_ROOT" >&2
  exit 2
fi

sha=$(sha256sum "$om")
sha=${sha%% *}
remote_dir="$remote_root/$sha"
ssh_args=(-i "$key" -p "$port" -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes)
scp_args=(-i "$key" -P "$port" -o BatchMode=yes -o ConnectTimeout=8 -o StrictHostKeyChecking=yes)

ssh "${ssh_args[@]}" "$target" "mkdir -p '$remote_dir'"
remote_sha=$(ssh "${ssh_args[@]}" "$target" "sha256sum '$remote_dir/model.om' 2>/dev/null | cut -d ' ' -f 1")
if [[ $sha != "$remote_sha" ]]; then
  scp "${scp_args[@]}" "$om" "$target:$remote_dir/model.om.part"
  remote_sha=$(ssh "${ssh_args[@]}" "$target" "sha256sum '$remote_dir/model.om.part' | cut -d ' ' -f 1")
  if [[ $sha != "$remote_sha" ]]; then
    echo "Transferred OM SHA256 mismatch: local=$sha remote=$remote_sha" >&2
    exit 1
  fi
  ssh "${ssh_args[@]}" "$target" "mv '$remote_dir/model.om.part' '$remote_dir/model.om'"
fi
scp "${scp_args[@]}" "$script_dir/smoke_board_om.py" "$target:$remote_dir/smoke_board_om.py"
ssh "${ssh_args[@]}" "$target" \
  "source /usr/local/Ascend/ascend-toolkit/set_env.sh && timeout 180 python3 '$remote_dir/smoke_board_om.py' '$remote_dir/model.om'"
