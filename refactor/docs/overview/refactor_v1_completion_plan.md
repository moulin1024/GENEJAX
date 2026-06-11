# Refactor v1 Completion Plan

This document is the single source of truth for closing the refactor v1 work.
Each milestone must pass its gate before the next milestone starts.  The current
completion status is recorded in `alignment_status` as `refactor_v1`.

## Completion Definition

Refactor v1 is complete when `genejax_refactor` independently covers the current
core production run path:

- GENEX direct 1-level ten-step audit passes with relative L2 <= `1e-10`
- GMG is guarded by the refactor-native MMS solver-quality audit
- JAX distributed supports process-local `phi`, `v_parallel`, `mu`, and
  `species` distribution-axis sharding; GMG is the default sharded solver unless
  `direct` is explicitly requested.  The explicit two-process gate covers all
  four axes, including uneven `mu` shards.
- output cadence, checkpoint restart, runtime report, and diagnostics are stable
- runtime source does not import legacy `genejax`

Deferred beyond v1:

- mesh/RZ domain decomposition
- distributed GMG or true distributed field solver
- GENEX GMG numerical parity
- multi-node performance tuning
- tightening production tolerance below `1e-10`

## Milestones

1. Completion contract is fixed in this document, README, docs index, and
   `alignment_status`.
2. Process-local direct `source_reduce` executes local Maxwell/Ohm source
   contribution, process reduction, primary direct solve, and field broadcast.
3. Process-local RHS keeps RK derivatives local-shaped for the supported
   `phi/v_parallel/mu/species` axes.
4. Restart and output materialize global state only at IO boundaries, with
   primary-only writes.
5. Architecture guards enforce ownership: workflow orchestrates, solver logic
   stays in solver/runtime layers, observers stay solver-neutral.
6. Final v1 acceptance flips `alignment_status` from `in_progress` to
   `complete` only after the full final gate passes.

Current status: `complete`.

## Gates

Milestone 1:

```bash
cd refactor
python -m ruff check .
python -m pytest tests/test_run_workflow.py::test_alignment_status_report_lists_genex_surfaces tests/test_architecture_layers.py -q
LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 python -m sphinx -b html docs /private/tmp/genejax_refactor_docs_check
```

Milestone 2:

```bash
cd refactor
python -m pytest tests/test_field_solver_distributed_contract.py -q
python -m pytest tests/test_run_workflow.py -k "source_reduce or jax_distributed_process_local" -q
JAX_DISTRIBUTED=1 python -m pytest -m jax_distributed tests/test_run_workflow_jax_distributed.py -q
```

Milestone 3:

```bash
cd refactor
python -m pytest tests/test_runtime_process_local_materialization.py tests/test_runtime_sharded_rk_real_field_stage.py -q
python -m pytest tests/test_run_workflow.py -k "jax_distributed_process_local or source_reduce" -q
```

Milestone 4:

```bash
cd refactor
python -m pytest tests/test_run_workflow.py -k "restart or primary_only or jax_distributed" -q
JAX_DISTRIBUTED=1 python -m pytest -m jax_distributed tests/test_run_workflow_jax_distributed.py -q
```

Milestone 5:

```bash
cd refactor
python -m ruff check .
python -m pytest tests/test_architecture_layers.py tests/test_no_legacy_genejax_imports.py -q
python -m pytest tests/test_run_workflow.py -k "alignment_status" -q
```

Final v1 acceptance:

```bash
cd refactor
python -m ruff check .
python -m pytest
GENEJAX_REFACTOR_GENEX_MILESTONE=1 python -m pytest tests/test_run_workflow.py::test_tcv_direct_10step_genex_milestone_gate -q
JAX_DISTRIBUTED=1 python -m pytest -m jax_distributed tests/test_run_workflow_jax_distributed.py -q
JAX_DISTRIBUTED_MULTIPROCESS=1 python -m pytest tests/test_run_workflow_jax_distributed_multiprocess.py -q
LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 python -m sphinx -b html docs /private/tmp/genejax_refactor_docs_check
```
