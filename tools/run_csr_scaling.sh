#!/bin/bash
# Resource sizes are supplied by submit_csr_scaling.sh.
#SBATCH --job-name=genejax-csr-scaling
#SBATCH --output=csr-scaling.%j.out
#SBATCH --error=csr-scaling.%j.err
#SBATCH --account=e-ben-2026b09-034
#SBATCH --partition=booster
#SBATCH --time=00:20:00
set -euo pipefail
CASE_DIR="${1:?case directory required}"
PHI_PARTS="${2:?phi partitions required}"
MU_PARTS="${3:?mu partitions required}"
SPECIES_PARTS="${4:?species partitions required}"
STEPS="${5:-10}"
REPO_DIR="${GENEJAX_REPO_DIR:?repository required}"
test -f "$CASE_DIR/mesh.nc"
module purge
module load Stages/2025 GCC/13.3.0 OpenMPI/5.0.5 Python/3.12.3 netcdf4-python/1.7.1.post2-serial jax/0.4.34-CUDA-12
export PYTHONPATH="$REPO_DIR/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true PYTHONUNBUFFERED=1
export GENEJAX_STATIC_LAX_MAP_AXES=phi,species GENEJAX_TIMING=1
export GENEJAX_MAP_BACKEND=csr GENEJAX_MAP_BATCH_ROWS=4096
export GENEJAX_FIELD_OWNERS=phi GENEJAX_MU_MESH_ORDER=mu_phi_species
export GENEJAX_PHI_HALO_SCHEDULE=paired GENEJAX_PHI_HALO_SELECT=conditional
export GENEJAX_OVERLAP_PLANES=2 GENEJAX_OVERLAP_ALLOW_PARTIAL=0
export GENEJAX_LOCAL_PREFIX_UNROLL=0 GENEJAX_FUSE_Y_MAPS=0
export GENEJAX_GMG_SMOOTHER_UNROLL=1 GENEJAX_PACK_FIELD_BRIDGE=1
export NCCL_NCHANNELS_PER_NET_PEER=8 NCCL_P2P_NET_CHUNKSIZE=524288
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_latency_hiding_scheduler=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
unset XLA_CLIENT_MEM_FRACTION TF_FORCE_UNIFIED_MEMORY JAX_ENABLE_PGLE GENEJAX_PGLE_STRING_KV
unset GENEJAX_SOLVER_DETAIL GENEJAX_COMPILE_STATS GENEJAX_CAPTURE_STEP GENEJAX_TRACE_WRAPPER
COORDINATOR_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export GENEJAX_COORDINATOR="$COORDINATOR_HOST:$((20000 + SLURM_JOB_ID % 30000))"
srun --gpu-bind=none --kill-on-bad-exit=1 --output="csr-scaling.%j.rank%t.out" --error="csr-scaling.%j.rank%t.err" \
    python "$REPO_DIR/tools/benchmark_mu_scaling.py" "$CASE_DIR/params_in.txt" \
    --phi-parts "$PHI_PARTS" --mu-parts "$MU_PARTS" --species-parts "$SPECIES_PARTS" \
    --warmup 5 --steps "$STEPS"
