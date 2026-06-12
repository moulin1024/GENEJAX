#!/bin/bash
#SBATCH --exclusive
#SBATCH --constraint=gpu
#SBATCH --partition=gpu
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:a100:4
#SBATCH --mem=256G
#SBATCH --cpus-per-task=18
#SBATCH --time=00:30:00
#SBATCH --job-name=genejax_refactor
#SBATCH --output=logs/genejax_refactor_%j.out
#SBATCH --error=logs/genejax_refactor_%j.err

set -euo pipefail

cd ~/genejax
mkdir -p logs

source ~/venvs/numba_cuda_waterboa/bin/activate_cuda_env.sh
module load nccl/2.28.3

# ---------------------------------------------------------------------------
# JAX / XLA environment
# ---------------------------------------------------------------------------
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export JAX_ENABLE_X64=true
export TF_CPP_MIN_LOG_LEVEL=2
export NCCL_DEBUG=WARN

# ---------------------------------------------------------------------------
# Case paths  (edit these)
# ---------------------------------------------------------------------------
export CASE=/u/limo/genejax/case/tcv-21-phi-sharding
export PARAMS=${CASE}/params_in.txt
export MESH=${CASE}/mesh.nc
export EQUILIBRIUM=${CASE}/TCV-X21.nc
export OUTPUT_DIR=${CASE}/refactor_output
export WARMUP_STEPS=${WARMUP_STEPS:-1}

# ---------------------------------------------------------------------------
# JAX distributed coordinator
# Use the first node of the allocation as the rendezvous point.
# Port is derived from SLURM_JOB_ID so concurrent jobs do not collide.
# ---------------------------------------------------------------------------
COORDINATOR_HOST=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
COORDINATOR_PORT=$(( 29000 + SLURM_JOB_ID % 1000 ))
export GENEJAX_JAX_COORDINATOR_ADDRESS="${COORDINATOR_HOST}:${COORDINATOR_PORT}"

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
echo "================================================="
echo " genejax_refactor distributed run"
echo "================================================="
echo " job id      : ${SLURM_JOB_ID}"
echo " nodes       : ${SLURM_NNODES}"
echo " tasks/node  : ${SLURM_NTASKS_PER_NODE}"
echo " total ranks : ${SLURM_NTASKS}"
echo " coordinator : ${GENEJAX_JAX_COORDINATOR_ADDRESS}"
echo " params      : ${PARAMS}"
echo " mesh        : ${MESH}"
echo " equilibrium : ${EQUILIBRIUM}"
echo " output_dir  : ${OUTPUT_DIR}"
echo " warmup      : ${WARMUP_STEPS}"
echo "================================================="

# ---------------------------------------------------------------------------
# Launch one Python process per rank.
# SLURM sets SLURM_PROCID (global rank) and SLURM_LOCALID (rank within node)
# for each task automatically — the Python script reads both.
# CUDA_VISIBLE_DEVICES restricts each rank to one GPU; JAX then sees it as device 0.
# ---------------------------------------------------------------------------
srun bash -lc '
  export CUDA_VISIBLE_DEVICES=${SLURM_LOCALID}

  python tools/run_refactor_distributed_4rank.py \
    --cluster \
    --platform gpu \
    --params       "${PARAMS}" \
    --mesh         "${MESH}" \
    --equilibrium  "${EQUILIBRIUM}" \
    --output-dir   "${OUTPUT_DIR}" \
    --field-solver gmg \
    --warmup-steps "${WARMUP_STEPS}" \
    --preconditioner-precision fp32
  '
