# Solver v1 Completion Plan

This document records the historical contract used to close solver v1
(`alignment_status`: `complete`).

> **Post-v1 evolution:** After v1 closed, GeneJAX retired multi-level GMG and
> the World-A backend/sectioned-runner stack. Current `main` uses HYPRE
> BoomerAMG/PCG via XLA FFI (including distributed MPI R–Z solves via
> `HypreRZFieldOwner`), single-layer `mesh_lvl_001` meshes, native JAX
> Pallas-Triton GPU kinetic kernels, `ferk4` / `fe-lsrk54` integrators, and
> unified `LoweredStageBundle` lowering. The milestone gate commands below are
> preserved as the historical v1 record.

## Completion Definition

Solver v1 is complete when `genejax` independently covers the current
core production run path:

- GENEX direct 1-level ten-step audit passes with relative L2 <= `1e-10`
- GMG is guarded by the solver-native MMS solver-quality audit
- JAX distributed supports process-local `phi`, `v_parallel`, `mu`, and
  `species` distribution-axis sharding; GMG is the default sharded solver unless
  `direct` is explicitly requested.  The explicit two-process gate covers all
  four axes, including uneven `mu` shards.
- output cadence, checkpoint restart, runtime report, and diagnostics are stable
- runtime source does not import retired solver modules

Deferred beyond v1 (now implemented post-v1 except where noted):

- mesh/RZ domain decomposition (implemented via `RZSharding` and `RZTileKernels`)
- distributed field solver (implemented via distributed MPI HYPRE `HypreRZFieldOwner`; GMG retired)
- multi-node performance tuning (ongoing per hardware target)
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
python -m ruff check .
python -m pytest tests/test_run_workflow.py::test_alignment_status_report_lists_genex_surfaces tests/test_architecture_layers.py -q
LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 python -m sphinx -b html docs /private/tmp/genejax_docs_check
```

Milestone 2:

```bash
python -m pytest tests/test_field_solver_distributed_contract.py -q
python -m pytest tests/test_run_workflow.py -k "source_reduce or jax_distributed_process_local" -q
JAX_DISTRIBUTED_MULTIPROCESS=1 python -m pytest -m jax_distributed tests/test_run_workflow_jax_distributed_multiprocess.py -q
```

Milestone 3:

```bash
python -m pytest tests/test_runtime_process_local_materialization.py tests/test_runtime_sharded_rk_real_field_stage.py -q
python -m pytest tests/test_run_workflow.py -k "jax_distributed_process_local or source_reduce" -q
```

Milestone 4:

```bash
python -m pytest tests/test_run_workflow.py -k "restart or primary_only or jax_distributed" -q
JAX_DISTRIBUTED_MULTIPROCESS=1 python -m pytest -m jax_distributed tests/test_run_workflow_jax_distributed_multiprocess.py -q
```

Milestone 5:

```bash
python -m ruff check .
python -m pytest tests/test_architecture_layers.py -q
python -m pytest tests/test_run_workflow.py -k "alignment_status" -q
```

Final v1 acceptance:

```bash
python -m ruff check .
python -m pytest
JAX_DISTRIBUTED_MULTIPROCESS=1 python -m pytest -m jax_distributed tests/test_run_workflow_jax_distributed_multiprocess.py -q
JAX_DISTRIBUTED_MULTIPROCESS=1 python -m pytest tests/test_run_workflow_jax_distributed_multiprocess.py -q
LC_ALL=en_US.UTF-8 LANG=en_US.UTF-8 python -m sphinx -b html docs /private/tmp/genejax_docs_check
```
