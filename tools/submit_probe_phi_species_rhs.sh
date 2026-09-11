#!/bin/bash
#SBATCH --job-name=phi-sp-rhs-probe
#SBATCH --partition=gpudev
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=80G
#SBATCH --time=00:07:00
#SBATCH --output=logs/phi_sp_probe_%j.out
#SBATCH --error=logs/phi_sp_probe_%j.err
set -euo pipefail
cd /u/limo/genejax
source /u/limo/venvs/numba_cuda_waterboa/bin/activate_cuda_env.sh
module load nccl/2.28.3
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=true
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
old=case/tcv-x21-rz0032-phi16-vp40-mu10-sp2-gmg5-20260910/params_in.txt
new=case/tcv-x21-rz0032-phi16-vp20-mu16-sp2-gmg5-20260910/params_in.txt
out=local_artifacts/phi_sp_probe_${SLURM_JOB_ID}
srun --gpu-bind=none python tools/probe_phi_species_rhs.py "$old" "$out/old"
srun --gpu-bind=none python tools/probe_phi_species_rhs.py "$new" "$out/new"
export GENEJAX_STATIC_LAX_MAP_AXES=phi,mu
srun --gpu-bind=none python tools/probe_phi_species_rhs.py "$new" "$out/new_serial_mu"
