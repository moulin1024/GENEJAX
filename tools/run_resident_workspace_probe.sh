#!/bin/bash
#SBATCH --job-name=genejax-workspace-probe
#SBATCH --output=workspace-probe.%j.out
#SBATCH --error=workspace-probe.%j.err
#SBATCH --account=e-ben-2026b09-034
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=288
#SBATCH --gres=gpu:4
#SBATCH --mem=0
#SBATCH --time=00:15:00
set -euo pipefail
ulimit -c 0
module purge
module load Stages/2025 GCC/13.3.0 OpenMPI/5.0.5 Python/3.12.3 netcdf4-python/1.7.1.post2-serial jax/0.4.34-CUDA-12
export PYTHONPATH="${GENEJAX_REPO_DIR:?}/src:${PYTHONPATH:-}"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export GENEJAX_MEMORY_ALLOCATOR=platform GENEJAX_MAP_BACKEND=csr GENEJAX_MAP_BATCH_ROWS=4096
export GENEJAX_MU_MESH_ORDER=species_mu_phi GENEJAX_LSRK_PINNED_REUSE=0
export GENEJAX_PHI_HALO_SCHEDULE=paired GENEJAX_PHI_HALO_SELECT=conditional
export XLA_FLAGS="$XLA_FLAGS --xla_gpu_enable_command_buffer=+CONDITIONALS --xla_gpu_enable_latency_hiding_scheduler=true"
source "$GENEJAX_REPO_DIR/tools/configure_memory_allocator.sh"
srun --gpu-bind=none python "$GENEJAX_REPO_DIR/tools/probe_resident_workspace.py" "$@"
