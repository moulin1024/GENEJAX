#!/bin/bash
# phi x vp x mu x species = 4 x {1,2,4,8,16} x 2 x 2.
set -euo pipefail
CASE_DIR="${1:?case directory required}"
STEPS="${2:-20}"
export GENEJAX_REPO_DIR="${GENEJAX_REPO_DIR:-/e/home/jusers/lin13/jupiter/genejax}"
test -f "$CASE_DIR/mesh.nc"
export GENEJAX_TUPLE_STENCIL=1 GENEJAX_MU_MESH_ORDER=species_mu_phi
export GENEJAX_VP_MESH_ORDER="${GENEJAX_VP_MESH_ORDER:-species_mu_vp_phi}"
export GENEJAX_REUSE_VP_HALOS="${GENEJAX_REUSE_VP_HALOS:-0}"
export GENEJAX_BPAR_ONLY="${GENEJAX_BPAR_ONLY:-0}"
export GENEJAX_PHI_HALO_SCHEDULE=paired GENEJAX_PHI_HALO_SELECT=conditional
export GENEJAX_GMG_SMOOTHER_UNROLL=10 GENEJAX_OVERLAP_PLANES=2
export GENEJAX_OVERLAP_ALLOW_PARTIAL=0 GENEJAX_WARMUP_STEPS=5
export GENEJAX_FIELD_OWNER_PLACEMENT="${GENEJAX_FIELD_OWNER_PLACEMENT:-mu_zero}"
export GENEJAX_BATCH_FIELD_DISPATCH=1 GENEJAX_LOCAL_PREFIX_UNROLL=0
export JAX_ENABLE_PGLE=false OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export NCCL_NCHANNELS_PER_NET_PEER=8 NCCL_P2P_NET_CHUNKSIZE=524288
unset GENEJAX_NUMERICAL_CHECK GENEJAX_TRACE_WRAPPER GENEJAX_CAPTURE_STEP
unset GENEJAX_SOLVER_DETAIL GENEJAX_COMPILE_STATS JAX_PGLE_PROFILING_RUNS
unset NCCL_PROTO NCCL_ALGO
export XLA_FLAGS=--xla_gpu_enable_command_buffer=+CONDITIONALS
for vp in 1 2 4 8 16; do
    nodes=$((4 * vp))
    job=$(sbatch --parsable --job-name="vp-scaling-4x${vp}x2x2" \
        --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 \
        --cpus-per-task=288 --gres=gpu:4 --mem=0 \
        "$GENEJAX_REPO_DIR/tools/run_csr_scaling.sh" "$CASE_DIR" 4 2 2 "$STEPS" "$vp")
    printf '4x%sx2x2 GPUs=%s nodes=%s job=%s\n' "$vp" "$((16 * vp))" "$nodes" "$job"
done
