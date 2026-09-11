#!/bin/bash
# Submit with --nodes=8,16,32 for mu=1,2,4 respectively (phi=16, species=2).
#SBATCH --job-name=genejax-mu-scaling
#SBATCH --output=mu-scaling.%j.out
#SBATCH --error=mu-scaling.%j.err
#SBATCH --account=e-ben-2026b09-034
#SBATCH --partition=booster
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --time=00:20:00
set -euo pipefail
CASE_DIR="${1:?case directory required}"
MU_PARTS="${2:-1}"
REPO_DIR="${GENEJAX_REPO_DIR:-/e/home/jusers/lin13/jupiter/genejax}"
test -f "$CASE_DIR/mesh.nc"
module purge
module load Stages/2025 GCC/13.3.0 OpenMPI/5.0.5 Python/3.12.3 netcdf4-python/1.7.1.post2-serial jax/0.4.34-CUDA-12
export PYTHONPATH="$REPO_DIR/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true PYTHONUNBUFFERED=1
export GENEJAX_STATIC_LAX_MAP_AXES=phi,species GENEJAX_TIMING=1
export GENEJAX_FIELD_OWNERS="${GENEJAX_FIELD_OWNERS:-phi}"
export GENEJAX_MU_MESH_ORDER="${GENEJAX_MU_MESH_ORDER:-mu_phi_species}"
export GENEJAX_MAP_BATCH_ROWS="${GENEJAX_MAP_BATCH_ROWS:-1024}" GENEJAX_PHI_HALO_SCHEDULE=paired
export GENEJAX_OVERLAP_PLANES="${GENEJAX_OVERLAP_PLANES:-2}" GENEJAX_OVERLAP_ALLOW_PARTIAL=0 GENEJAX_PACK_FIELD_BRIDGE=1
export NCCL_NCHANNELS_PER_NET_PEER=8 NCCL_P2P_NET_CHUNKSIZE=524288
export XLA_FLAGS="${XLA_FLAGS:-} --xla_gpu_enable_latency_hiding_scheduler=true"
export XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_PYTHON_CLIENT_MEM_FRACTION=0.90
unset XLA_CLIENT_MEM_FRACTION TF_FORCE_UNIFIED_MEMORY JAX_ENABLE_PGLE GENEJAX_PGLE_STRING_KV
COORDINATOR_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export GENEJAX_COORDINATOR="$COORDINATOR_HOST:$((20000 + SLURM_JOB_ID % 30000))"
export GENEJAX_MU_PARTS="$MU_PARTS"
if test "${GENEJAX_NUMERICAL_CHECK:-0}" = 1; then
    srun --gpu-bind=none --kill-on-bad-exit=1 --output="mu-scaling.%j.rank%t.out" --error="mu-scaling.%j.rank%t.err" \
        python "$REPO_DIR/tests/phi_species_multihost_worker.py" "$CASE_DIR/params_in.txt"
else
    test "$SLURM_NTASKS" -eq "$((8 * MU_PARTS))"
    launcher=(python)
    if test -n "${GENEJAX_TRACE_WRAPPER:-}"; then
        launcher=(bash "$GENEJAX_TRACE_WRAPPER")
    fi
    srun --gpu-bind=none --kill-on-bad-exit=1 --output="mu-scaling.%j.rank%t.out" --error="mu-scaling.%j.rank%t.err" \
        "${launcher[@]}" "$REPO_DIR/tools/benchmark_mu_scaling.py" "$CASE_DIR/params_in.txt" --mu-parts "$MU_PARTS"
fi
