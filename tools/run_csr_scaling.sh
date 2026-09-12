#!/bin/bash
# Resource sizes are supplied by submit_csr_scaling.sh.
#SBATCH --job-name=genejax-csr-scaling
#SBATCH --output=csr-scaling.%j.out
#SBATCH --error=csr-scaling.%j.err
#SBATCH --account=e-ben-2026b09-034
#SBATCH --partition=booster
#SBATCH --time=00:20:00
set -euo pipefail
ulimit -c 0
CASE_DIR="${1:?case directory required}"
PHI_PARTS="${2:?phi partitions required}"
MU_PARTS="${3:?mu partitions required}"
SPECIES_PARTS="${4:?species partitions required}"
STEPS="${5:-10}"
VP_PARTS="${6:-1}"
RZ_PARTS="${7:-1}"
REPO_DIR="${GENEJAX_REPO_DIR:?repository required}"
test -f "$CASE_DIR/mesh.nc"
# The JAX module sets XLA_FLAGS (CUDA data directory). Preserve explicit
# submission flags as well, otherwise compiler experiments silently vanish.
REQUESTED_XLA_FLAGS="${XLA_FLAGS:-}"
module purge
module load Stages/2025 GCC/13.3.0 OpenMPI/5.0.5 Python/3.12.3 netcdf4-python/1.7.1.post2-serial jax/0.4.34-CUDA-12
export PYTHONPATH="$REPO_DIR/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true PYTHONUNBUFFERED=1
export GENEJAX_STATIC_LAX_MAP_AXES=phi,species GENEJAX_TIMING="${GENEJAX_TIMING:-1}"
export GENEJAX_MAP_BACKEND=csr GENEJAX_MAP_BATCH_ROWS=4096
export GENEJAX_FIELD_OWNERS=phi GENEJAX_MU_MESH_ORDER="${GENEJAX_MU_MESH_ORDER:-mu_phi_species}"
export GENEJAX_PHI_HALO_SCHEDULE="${GENEJAX_PHI_HALO_SCHEDULE:-paired}" GENEJAX_PHI_HALO_SELECT="${GENEJAX_PHI_HALO_SELECT:-conditional}"
export GENEJAX_OVERLAP_PLANES="${GENEJAX_OVERLAP_PLANES:-2}" GENEJAX_OVERLAP_ALLOW_PARTIAL="${GENEJAX_OVERLAP_ALLOW_PARTIAL:-0}"
export GENEJAX_LOCAL_PREFIX_UNROLL="${GENEJAX_LOCAL_PREFIX_UNROLL:-0}" GENEJAX_FUSE_Y_MAPS=0
export GENEJAX_GMG_SMOOTHER_UNROLL="${GENEJAX_GMG_SMOOTHER_UNROLL:-1}" GENEJAX_PACK_FIELD_BRIDGE=1
export NCCL_NCHANNELS_PER_NET_PEER="${NCCL_NCHANNELS_PER_NET_PEER:-8}" NCCL_P2P_NET_CHUNKSIZE="${NCCL_P2P_NET_CHUNKSIZE:-524288}"
export XLA_FLAGS="${XLA_FLAGS:-} ${REQUESTED_XLA_FLAGS} --xla_gpu_enable_latency_hiding_scheduler=true"
source "$REPO_DIR/tools/configure_memory_allocator.sh"
if [[ "${GENEJAX_LSRK_RESIDUAL_STORAGE:-device}" == pinned_host ]]; then
    if [[ "${GENEJAX_TIME_SCHEME:-ferk4}" != fe-lsrk54 || "${GENEJAX_MEMORY_ALLOCATOR:-default}" == unified ]]; then
        echo 'pinned_host residual requires fe-lsrk54 and a non-unified device allocator' >&2
        exit 2
    fi
    export XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB="${XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB:-256}"
fi
unset GENEJAX_PGLE_STRING_KV
export JAX_ENABLE_PGLE="${JAX_ENABLE_PGLE:-false}"
COORDINATOR_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export GENEJAX_COORDINATOR="$COORDINATOR_HOST:$((20000 + SLURM_JOB_ID % 30000))"
launcher=(python)
if [[ -n "${GENEJAX_TRACE_WRAPPER:-}" ]]; then
    launcher=(bash "$GENEJAX_TRACE_WRAPPER")
fi
if [[ "${GENEJAX_NUMERICAL_CHECK:-0}" == 1 ]]; then
    export GENEJAX_MU_PARTS="$MU_PARTS"
    export GENEJAX_VP_PARTS="$VP_PARTS"
    export GENEJAX_RZ_PARTS="$RZ_PARTS" GENEJAX_PHI_PARTS="$PHI_PARTS" GENEJAX_SPECIES_PARTS="$SPECIES_PARTS"
    worker="$REPO_DIR/tests/phi_species_multihost_worker.py"
    if [[ "$RZ_PARTS" -gt 1 ]]; then
        worker="$REPO_DIR/tests/rz_multihost_worker.py"
    fi
    if [[ "${GENEJAX_RZ_COLLECTIVE_CHECK:-0}" == 1 ]]; then
        worker="$REPO_DIR/tests/rz_collective_worker.py"
    fi
    srun --gpu-bind=none --kill-on-bad-exit=1 --output="csr-scaling.%j.rank%t.out" --error="csr-scaling.%j.rank%t.err" \
        python "$worker" "$CASE_DIR/params_in.txt"
    exit
fi
solver_args=()
if [[ -n "${GENEJAX_FIELD_MAXITER:-}" ]]; then
    solver_args+=(--maxiter "$GENEJAX_FIELD_MAXITER")
fi
srun --gpu-bind=none --kill-on-bad-exit=1 --output="csr-scaling.%j.rank%t.out" --error="csr-scaling.%j.rank%t.err" \
    "${launcher[@]}" "$REPO_DIR/tools/benchmark_mu_scaling.py" "$CASE_DIR/params_in.txt" \
    --phi-parts "$PHI_PARTS" --rz-parts "$RZ_PARTS" --vp-parts "$VP_PARTS" --mu-parts "$MU_PARTS" --species-parts "$SPECIES_PARTS" \
    --warmup "${GENEJAX_WARMUP_STEPS:-5}" --steps "$STEPS" \
    --memory-mode "${GENEJAX_MEMORY_MODE:-bounded}" --scheme "${GENEJAX_TIME_SCHEME:-ferk4}" "${solver_args[@]}"
