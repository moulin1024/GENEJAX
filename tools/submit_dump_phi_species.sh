#!/bin/bash
#SBATCH --job-name=phi-sp-assembly
#SBATCH --partition=gpudev
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=80G
#SBATCH --time=00:05:00
#SBATCH --output=logs/phi_sp_assembly_%j.out
#SBATCH --error=logs/phi_sp_assembly_%j.err
set -euo pipefail
cd /u/limo/genejax
source /u/limo/venvs/numba_cuda_waterboa/bin/activate_cuda_env.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=true
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
out=$PWD/local_artifacts/phi_sp_assembly_${SLURM_JOB_ID}
for grid in old new; do
    params=case/tcv-x21-rz0032-phi16-vp40-mu10-sp2-gmg5-20260910/params_in.txt
    if [[ $grid == new ]]; then params=case/tcv-x21-rz0032-phi16-vp20-mu16-sp2-gmg5-20260910/params_in.txt; fi
    export XLA_FLAGS="--xla_dump_to=$out/$grid --xla_dump_hlo_as_text --xla_dump_hlo_module_re=jit_static"
    srun --gpu-bind=none python tools/probe_phi_species_rhs.py "$params" "$out/${grid}_probe" --kernel static
done
