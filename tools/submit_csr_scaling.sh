#!/bin/bash
# Submit the full doubling sweep with exactly 1,2,4,...,128 allocated GPUs.
set -euo pipefail
CASE_DIR="${1:?case directory required}"
STEPS="${2:-10}"
export GENEJAX_REPO_DIR="${GENEJAX_REPO_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"
test -f "$CASE_DIR/params_in.txt"
test -f "$CASE_DIR/mesh.nc"
[[ "$STEPS" =~ ^[0-9]+$ ]] && test "$STEPS" -ge 5
phi_parts=(1 1 2 4 8 16 16 16)
mu_parts=(1 1 1 1 1 1 2 4)
species_parts=(1 2 2 2 2 2 2 2)
for i in "${!phi_parts[@]}"; do
    phi="${phi_parts[$i]}"; mu="${mu_parts[$i]}"; species="${species_parts[$i]}"
    gpus=$((phi * mu * species))
    nodes=$(((gpus + 3) / 4))
    local_gpus=$((gpus < 4 ? gpus : 4))
    job=$(sbatch --parsable --nodes="$nodes" --ntasks="$nodes" --ntasks-per-node=1 \
        --cpus-per-task="$((72 * local_gpus))" --gres="gpu:$local_gpus" \
        "$GENEJAX_REPO_DIR/tools/run_csr_scaling.sh" "$CASE_DIR" "$phi" "$mu" "$species" "$STEPS")
    printf '%sx1x%sx%s GPUs=%s nodes=%s job=%s\n' "$phi" "$mu" "$species" "$gpus" "$nodes" "$job"
done
