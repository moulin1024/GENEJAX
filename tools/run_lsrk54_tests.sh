#!/bin/bash
#SBATCH --job-name=genejax-lsrk54-gate
#SBATCH --output=lsrk54-gate.%j.out
#SBATCH --error=lsrk54-gate.%j.err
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
export PYTHONPATH="${GENEJAX_TEST_DEPS:?}:${GENEJAX_REPO_DIR:?}/src:$GENEJAX_REPO_DIR/tests:${PYTHONPATH:-}"
export JAX_PLATFORMS=cuda JAX_ENABLE_X64=true GENEJAX_MAP_BACKEND=csr
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export GENEJAX_MEMORY_ALLOCATOR="${GENEJAX_TEST_MEMORY_ALLOCATOR:-platform}"
source "$GENEJAX_REPO_DIR/tools/configure_memory_allocator.sh"
srun --gpu-bind=none python -m pytest -xq "$GENEJAX_REPO_DIR/tests/test_lsrk54.py" \
    "$GENEJAX_REPO_DIR/tests/test_initial_noise_fusion.py" "$@"
