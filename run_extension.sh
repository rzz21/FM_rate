#!/usr/bin/env bash
# New probes on old cities; six probes indoors; original three on QuaDRiGa.
# Each GPU must use a distinct job-shard with otherwise identical job selection.
set -euo pipefail
cd "$(dirname "$0")"
exec ./run_downstream.sh \
  --datasets rome,cairo,munich,indoor,quadrigaumi,quadrigauma \
  --task-profile extension --lwma-preprocess native \
  --scan-round both --train-budgets 128,512,2048,8192 \
  --max-cache-gb 128 --host-reserve-gb 64 --feature-strategy auto \
  --output-dir "$PWD/outputs/downstream_extension_DL4" "$@"
