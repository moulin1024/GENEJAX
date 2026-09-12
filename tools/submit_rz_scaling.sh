#!/bin/bash
# phi x RZ x vp x mu x species = 4 x {1,2,4,8,16} x 1 x 2 x 2.
set -euo pipefail
CASE_DIR="${1:?case directory required}"
STEPS="${2:-20}"
export GENEJAX_REPO_DIR="${GENEJAX_REPO_DIR:-/e/home/jusers/lin13/jupiter/genejax}"
test -f "$CASE_DIR/mesh.nc"
export GENEJAX_TUPLE_STENCIL=1 GENEJAX_MU_MESH_ORDER=species_mu_phi
export GENEJAX_REUSE_VP_HALOS=0 GENEJAX_BPAR_ONLY=1
export GENEJAX_PHI_HALO_SCHEDULE=paired GENEJAX_PHI_HALO_SELECT=conditional
export GENEJAX_GMG_SMOOTHER_UNROLL=10 GENEJAX_OVERLAP_PLANES=0
export GENEJAX_WARMUP_STEPS=5 GENEJAX_FIELD_OWNER_PLACEMENT=mu_round_robin
export GENEJAX_BATCH_FIELD_DISPATCH=1 GENEJAX_LOCAL_PREFIX_UNROLL=0
export JAX_ENABLE_PGLE=false OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export NCCL_NCHANNELS_PER_NET_PEER=8 NCCL_P2P_NET_CHUNKSIZE=524288
unset GENEJAX_NUMERICAL_CHECK GENEJAX_TRACE_WRAPPER GENEJAX_CAPTURE_STEP
unset GENEJAX_SOLVER_DETAIL GENEJAX_COMPILE_STATS JAX_PGLE_PROFILING_RUNS
unset NCCL_PROTO NCCL_ALGO
export XLA_FLAGS=--xla_gpu_enable_command_buffer=+CONDITIONALS
dependency=()
if [[ -n "${GENEJAX_RZ_AFTEROK:-}" ]]; then
    [[ "$GENEJAX_RZ_AFTEROK" =~ ^[0-9]+$ ]] || exit 2
    dependency=(--dependency="afterok:$GENEJAX_RZ_AFTEROK")
fi
for rz in ${GENEJAX_RZ_SWEEP:-1 2 4 8 16}; do
    case "$rz" in 1|2|4|8|16) ;; *) exit 2 ;; esac
    nodes=$((4 * rz))
    job=$(sbatch --parsable "${dependency[@]}" --job-name="rz-scaling-4x${rz}x1x2x2" \
        --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 \
        --cpus-per-task=288 --gres=gpu:4 --mem=0 \
        "$GENEJAX_REPO_DIR/tools/run_csr_scaling.sh" "$CASE_DIR" 4 2 2 "$STEPS" 1 "$rz")
    printf 'phi=4 rz=%s vp=1 mu=2 sp=2 GPUs=%s nodes=%s job=%s\n' "$rz" "$((16 * rz))" "$nodes" "$job"
done
