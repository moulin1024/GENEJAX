#!/bin/bash
# GENEJAX_TRACE_WRAPPER for benchmark_mu_scaling.py. Diagnostic, not a rate run.
# Experimental: installed profilers crashed with this case's command buffers.
# See docs/parallelism/fe_lsrk54.md; no successful timeline is claimed.
set -euo pipefail
module load Nsight-Systems/2025.3.1
nsys --version
export GENEJAX_CAPTURE_STEP="${GENEJAX_CAPTURE_STEP:-6}"
if [[ "$GENEJAX_CAPTURE_STEP" -le 0 ]]; then
    echo 'one-step profiling requires a positive GENEJAX_CAPTURE_STEP' >&2
    exit 2
fi
exec nsys profile --sample=none --cpuctxsw=none --trace=cuda \
    --cuda-graph-trace="${GENEJAX_NSYS_GRAPH_TRACE:-graph}" --capture-range=cudaProfilerApi \
    --capture-range-end=stop --export=sqlite \
    -o "lsrk-step.${SLURM_JOB_ID:?}.${SLURM_PROCID:-0}" python "$@"
