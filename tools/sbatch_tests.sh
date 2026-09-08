#!/usr/bin/env bash
#SBATCH --job-name=genejax-tests
#SBATCH --partition=small
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/genejax_tests_%j.out
#SBATCH --error=logs/genejax_tests_%j.err
set -euo pipefail

: "${SLURM_JOB_ID:?Submit this script with sbatch; do not run tests on a login node.}"
repo_root="${SLURM_SUBMIT_DIR:?Slurm submission directory is required}"
cd "${repo_root}"
export JAX_PLATFORMS=cpu
export JAX_ENABLE_X64=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
python_bin="${GENEJAX_TEST_PYTHON:-python}"
mkdir -p .validation
srun --cpu-bind=cores "${python_bin}" -m pytest -q --junitxml=.validation/pytest.xml "$@"
