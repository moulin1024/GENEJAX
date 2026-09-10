#!/bin/bash
#SBATCH --job-name=phi-sp-diagnose
#SBATCH --partition=gpudev
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=80G
#SBATCH --time=00:15:00
#SBATCH --output=logs/phi_sp_diagnose_%j.out
#SBATCH --error=logs/phi_sp_diagnose_%j.err
set -euo pipefail
cd /u/limo/genejax
source /u/limo/venvs/numba_cuda_waterboa/bin/activate_cuda_env.sh
module load nccl/2.28.3
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=true
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
old=case/tcv-x21-rz0032-phi16-vp40-mu10-sp2-gmg5-20260910/params_in.txt
new=case/tcv-x21-rz0032-phi16-vp20-mu16-sp2-gmg5-20260910/params_in.txt
out=local_artifacts/phi_sp_diagnose_${SLURM_JOB_ID}
for grid in old new; do
    params=$old
    if [[ $grid == new ]]; then params=$new; fi
    srun --gpu-bind=none python tools/diagnose_phi_species.py "$params" "$out/${grid}_1x1.json"
    srun --gpu-bind=none python tools/diagnose_phi_species.py "$params" "$out/${grid}_single.json" --single
done
