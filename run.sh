#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${FM_PYTHON:-$PWD/.venv/bin/python}"
# GPU0 for both PyTorch and the pipe-connected Sionna worker.
export CUDA_VISIBLE_DEVICES=0
# One process retains one dataset in RAM across all checkpoints/configurations.
# Never generates path/CSI caches on SSD. Only IDs, split metadata, logs/results persist.
# Default noise: none; outputs/representation_scan_clean (old 20dB results retained).
# Defaults: Rome+Cairo+Munich, 30k mother links/source, exact shared 2k TEST links.
# N={32,64}, K={32,64,128}; all checkpoints; incompatible configurations omitted.
# Reads raw once/config; preprocessed, embedding, block_input, every layer: all;
# LWM/LWM1.1/LWMa additionally cls. No channel_all/mean_pool sweep.
# ./run.sh --plan-only                 # inspect without generating/running
# ./run.sh                            # full analysis scan, no probes
# ./run.sh --datasets rome             # one source, same test-set selection
exec "$PYTHON" representation_analysis.py --scan-memory --device cuda:0 "$@"
