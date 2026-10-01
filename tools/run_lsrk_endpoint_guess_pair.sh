#!/bin/bash
# Compare endpoint solver guesses on one allocation with identical source data.
#SBATCH --account=e-ben-2026b09-034
#SBATCH --partition=booster
#SBATCH --time=00:45:00
set -euo pipefail
pair_dir="$PWD"
for policy in baseline extrapolated; do
    mkdir "$pair_dir/$policy"
    (
        cd "$pair_dir/$policy"
        export GENEJAX_LSRK_EXTRAPOLATE_ENDPOINT_GUESS=0
        if [[ "$policy" == extrapolated ]]; then
            export GENEJAX_LSRK_EXTRAPOLATE_ENDPOINT_GUESS=1
        fi
        bash "${GENEJAX_REPO_DIR:?}/tools/run_csr_scaling.sh" "$@"
    )
done
