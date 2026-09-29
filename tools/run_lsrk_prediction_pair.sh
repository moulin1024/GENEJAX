#!/bin/bash
# Run both policies on the same allocation; each starts from the same case.
# Arguments match run_csr_scaling.sh. Separate directories preserve rank logs.
#SBATCH --account=e-ben-2026b09-034
#SBATCH --partition=booster
#SBATCH --time=00:45:00
set -euo pipefail
pair_dir="$PWD"
for policy in baseline batch; do
    mkdir "$pair_dir/$policy"
    (
        cd "$pair_dir/$policy"
        export GENEJAX_LSRK_BATCH_PREDICT=0
        if [[ "$policy" == batch ]]; then
            export GENEJAX_LSRK_BATCH_PREDICT=1
        fi
        bash "${GENEJAX_REPO_DIR:?}/tools/run_csr_scaling.sh" "$@"
    )
done
