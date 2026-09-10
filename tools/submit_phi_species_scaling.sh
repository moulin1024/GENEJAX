#!/bin/bash
#SBATCH --job-name=genejax-phi-sp
#SBATCH --exclusive
#SBATCH --constraint=gpu
#SBATCH --partition=gpudev
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:4
#SBATCH --cpus-per-task=72
#SBATCH --mem=256G
#SBATCH --time=00:15:00
#SBATCH --output=logs/phi_species_%j.out
#SBATCH --error=logs/phi_species_%j.err

set -euo pipefail
cd /u/limo/genejax
source /u/limo/venvs/numba_cuda_waterboa/bin/activate_cuda_env.sh
module load nccl/2.28.3
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=true
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
params=${1:-case/tcv-x21-rz0032-phi16-vp20-mu16-sp2-gmg5-20260910/params_in.txt}
output=${2:-local_artifacts/phi_species_${SLURM_JOB_ID}}
scheme=${SCHEME:-rk4}
for layout in 1x1 1x2 2x2; do
    srun --ntasks=1 --gpu-bind=none python tools/benchmark_phi_species_scaling.py "$params" \
        --phi-partitions "${layout%x*}" --species-partitions "${layout#*x}" \
        --scheme "$scheme" \
        --output "$output/$layout"
done
