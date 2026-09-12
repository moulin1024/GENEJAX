#!/bin/bash
#SBATCH --job-name=genejax-transfer-probe
#SBATCH --output=transfer-probe.%j.out
#SBATCH --error=transfer-probe.%j.err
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
module load Stages/2025 GCC/13.3.0 OpenMPI/5.0.5 Python/3.12.3 jax/0.4.34-CUDA-12
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export GENEJAX_MEMORY_ALLOCATOR=platform
export XLA_PJRT_GPU_HOST_MEMORY_LIMIT_GB=256
source "${GENEJAX_REPO_DIR:?}/tools/configure_memory_allocator.sh"
srun --gpu-bind=none bash "$GENEJAX_REPO_DIR/tools/watch_grace_memory.sh" \
    "$GENEJAX_REPO_DIR/tools/probe_residual_transfers.py" "$@"
