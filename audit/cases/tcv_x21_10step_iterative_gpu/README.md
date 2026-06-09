# TCV-X21 10-step iterative GPU checkpoint audit case

This case is a stable fixture for reproducing the 10-step GenEx/GeneJAX
checkpoint audit with GPU-enabled GenEx input parameters and the iterative
`multigrid` GeneJAX field and Ohm-law solvers.

```bash
python -m pytest \
  tests/regression/test_audit_suite.py::test_direct_ten_step_genex_genejax_checkpoint_audit \
  -q
```

The audit compares a GenEx 10-step reference checkpoint against a GeneJAX
10-step run.  The wrapper defaults to `direct` for compatibility, but CI
sets `FIELD_SOLVER=multigrid`.

## Layout

```text
input/       fixed 10-step TCV-X21 inputs
reference/   GenEx-generated reference output; not committed
reports/     optional pytest JSON reports; not committed
```

The input namelist has:

```text
n_timesteps       = 10
steps_diagnostics = 10
steps_checkpoint  = 10
n_levels          = 3
```

## Generate the GenEx reference

Build GenEx first, then run:

```bash
audit/cases/tcv_x21_10step_iterative_gpu/generate_reference.sh
```

By default the script expects:

```text
audit/install/genex-gpu/bin/genex
```

Override it when needed:

```bash
GENEX_BIN=/path/to/genex NP=1 OMP_NUM_THREADS=4 \
  audit/cases/tcv_x21_10step_iterative_gpu/generate_reference.sh
```

The generated reference must contain:

```text
reference/params_in.txt
reference/mesh.nc
reference/TCV-X21.nc
reference/checkpoints/part_1/checkpoint_1.nc
reference/checkpoints/part_2/checkpoint_1.nc
```

If the reference already exists, set `FORCE=1` to regenerate it.

## Run the audit

```bash
FIELD_SOLVER=multigrid audit/cases/tcv_x21_10step_iterative_gpu/run_genejax_audit.sh
```

Equivalent manual command:

```bash
GENEJAX_AUDIT_OUTPUT_DIR=$PWD/audit/cases/tcv_x21_10step_iterative_gpu/reference \
GENEJAX_WORKFLOW_REPORT_DIR=$PWD/audit/cases/tcv_x21_10step_iterative_gpu/reports \
GENEJAX_AUDIT_FIELD_SOLVER=multigrid \
GENEJAX_AUDIT_OHMS_LAW_BACKEND=multigrid \
GENEJAX_AUDIT_INITIAL_FIELD_SOLVER=multigrid \
python -m pytest \
  tests/regression/test_audit_suite.py::test_direct_ten_step_genex_genejax_checkpoint_audit \
  -q
```
