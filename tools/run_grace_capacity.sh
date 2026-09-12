#!/bin/bash
#SBATCH --job-name=genejax-grace-capacity
#SBATCH --output=grace-capacity.%j.out
#SBATCH --error=grace-capacity.%j.err
#SBATCH --account=e-ben-2026b09-034
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=00:45:00
set -euo pipefail
CASE_DIR="${1:?case directory required}"
export GENEJAX_REPO_DIR="${GENEJAX_REPO_DIR:?repository required}"
module purge
module load Stages/2025 GCC/13.3.0 OpenMPI/5.0.5 Python/3.12.3 netcdf4-python/1.7.1.post2-serial jax/0.4.34-CUDA-12
export PYTHONPATH="$GENEJAX_REPO_DIR/src:${PYTHONPATH:-}"
export JAX_ENABLE_X64=true PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export GENEJAX_MEMORY_MODE=minimum GENEJAX_MEMORY_ALLOCATOR=unified
source "$GENEJAX_REPO_DIR/tools/configure_memory_allocator.sh"
export JAX_PLATFORMS=cuda
srun --gpu-bind=none python "$GENEJAX_REPO_DIR/tools/check_managed_allocator.py"
if [[ ! -f "$CASE_DIR/mesh.nc" ]]; then
    export JAX_PLATFORMS=cpu
    srun python -m genejax.mesh "$CASE_DIR/params_in.txt" \
        --output-mesh "$CASE_DIR/mesh.nc" --backend numpy --report "$CASE_DIR/mesh_report.json"
fi
export GENEJAX_TUPLE_STENCIL=1 GENEJAX_BPAR_ONLY=1 GENEJAX_OVERLAP_PLANES=0
export GENEJAX_BATCH_FIELD_DISPATCH=1 GENEJAX_GMG_SMOOTHER_UNROLL=10
export GENEJAX_MU_MESH_ORDER=species_mu_phi GENEJAX_FIELD_OWNER_PLACEMENT=mu_round_robin
export GENEJAX_TRACE_WRAPPER="$GENEJAX_REPO_DIR/tools/watch_grace_memory.sh"
export GENEJAX_WARMUP_STEPS=5
export XLA_FLAGS=--xla_gpu_enable_command_buffer=+CONDITIONALS
unset GENEJAX_NUMERICAL_CHECK GENEJAX_SOLVER_DETAIL GENEJAX_COMPILE_STATS GENEJAX_COMPILE_ONLY
exec bash "$GENEJAX_REPO_DIR/tools/run_csr_scaling.sh" "$CASE_DIR" 2 1 2 10 1 1
