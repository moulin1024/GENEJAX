#!/bin/bash
# Sequential local run matrix for the canonical case, 4 threads.
cd "$(dirname "$0")"
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=4"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 MKL_NUM_THREADS=4
for id in $(tail -n +2 matrix.csv | cut -d, -f1); do
  if [ -f "$id/DONE" ]; then echo "$(date '+%F %T') skip $id (done)"; continue; fi
  scheme=$(python3 make_run.py "$id")
  echo "$(date '+%F %T') start $id scheme=$scheme"
  t0=$(date +%s)
  ( cd "$id" && python3 -m genejax run params_in.txt --field-solver gmg --time-stepping-scheme "$scheme" --output-dir out > run.log 2>&1 )
  rc=$?
  echo "$(date '+%F %T') end   $id rc=$rc wall=$(( $(date +%s) - t0 ))s"
  echo "$rc" > "$id/DONE"
done
echo "$(date '+%F %T') all done"
