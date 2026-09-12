#!/bin/bash
# Whole-node physical samples are not JAX allocator live-byte counters.
set -euo pipefail
stem="grace-memory.${SLURM_JOB_ID:?}.${SLURM_PROCID:-0}"
lscpu > "$stem.topology.txt"
numactl --hardware >> "$stem.topology.txt"
numastat -m > "$stem.before.txt"
python "${GENEJAX_REPO_DIR:?}/tools/watch_numa_memory.py" > "$stem.numa.jsonl" &
watcher_pid=$!
trap 'kill "$watcher_pid" 2>/dev/null || true; numastat -m > "$stem.after.txt"' EXIT
bash "${GENEJAX_REPO_DIR:?}/tools/watch_gpu_memory.sh" "$@"
