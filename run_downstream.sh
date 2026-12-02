#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${FM_PYTHON:-$PWD/.venv/bin/python}"
gpu="${CUDA_VISIBLE_DEVICES:-0}"
args=()
while (($#)); do
  case "$1" in
    --gpu)
      [[ $# -ge 2 ]] || { echo '--gpu needs an index' >&2; exit 2; }
      gpu="$2"; shift 2 ;;
    --gpu=*) gpu="${1#*=}"; shift ;;
    *) args+=("$1"); shift ;;
  esac
done
# Select visibility before Python imports torch; visible device is always cuda:0.
export CUDA_VISIBLE_DEVICES="$gpu"
exec "$PYTHON" downstream.py --scan-memory --device cuda:0 \
  --data-seed 42 --init-seed 42 --noise-snr-db none \
  --scan-round both --train-budgets 128,512,2048,8192 \
  --max-cache-gb 32 "${args[@]}"
