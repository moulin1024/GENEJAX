#!/bin/bash
# Optional benchmark wrapper for allocators without JAX peak-byte statistics.
set -euo pipefail
nvidia-smi --query-gpu=timestamp,index,memory.used --format=csv,noheader,nounits \
    --loop-ms=100 > "gpu-memory.${SLURM_JOB_ID:?}.${SLURM_PROCID:-0}.csv" &
watcher_pid=$!
trap 'kill "$watcher_pid" 2>/dev/null || true' EXIT
python "$@"
