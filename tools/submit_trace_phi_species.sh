#!/bin/bash
#SBATCH --job-name=phi-sp-trace
#SBATCH --partition=gpudev
#SBATCH --constraint=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=18
#SBATCH --mem=80G
#SBATCH --time=00:08:00
#SBATCH --output=logs/phi_sp_trace_%j.out
#SBATCH --error=logs/phi_sp_trace_%j.err
set -euo pipefail
cd /u/limo/genejax
source /u/limo/venvs/numba_cuda_waterboa/bin/activate_cuda_env.sh
module load nccl/2.28.3 nsight_systems/2026 nsight_compute/2026
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=true
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
out=local_artifacts/phi_sp_trace_${SLURM_JOB_ID}
mkdir -p "$out"
for grid in old new; do
    params=case/tcv-x21-rz0032-phi16-vp40-mu10-sp2-gmg5-20260910/params_in.txt
    if [[ $grid == new ]]; then params=case/tcv-x21-rz0032-phi16-vp20-mu16-sp2-gmg5-20260910/params_in.txt; fi
    srun --gpu-bind=none nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-graph-trace=node \
        --capture-range=cudaProfilerApi --capture-range-end=stop --export=sqlite \
        -o "$out/$grid" python tools/probe_phi_species_rhs.py "$params" "$out/${grid}_probe" --kernel static --capture
    python tools/summarize_rhs_trace.py "$out/$grid.sqlite"
done
for grid in old new; do
    params=case/tcv-x21-rz0032-phi16-vp40-mu10-sp2-gmg5-20260910/params_in.txt
    if [[ $grid == new ]]; then params=case/tcv-x21-rz0032-phi16-vp20-mu16-sp2-gmg5-20260910/params_in.txt; fi
    hottest=$(python tools/summarize_rhs_trace.py "$out/$grid.sqlite" --hottest)
    srun --gpu-bind=none ncu --profile-from-start off --kernel-name-base demangled \
        --kernel-name "$hottest" --launch-count 1 --set full \
        -o "$out/${grid}_hotspot" python tools/probe_phi_species_rhs.py "$params" "$out/${grid}_ncu_probe" --kernel static --capture || exit_code=$?
    if [[ ${exit_code:-0} != 0 ]]; then echo "Nsight Compute failed: ${exit_code}"; fi
done
