# JAX Backend

This page defines the JAX-specific lowering boundary. The current implementation
is the first distributed-backend route for the refactor: it supports JAX-backed
single-axis communication/materialization and a `run_case` sharded field-solver
path. GMG is the default sharded solver; direct remains an explicit audit/debug
choice. This is not yet an R-Z domain-decomposed distributed field solver.

## Current Responsibilities

- accept `LoweredArray(storage="backend")` payloads
- gather `phi` shards into a global backend array
- broadcast one global array to rank-indexed backend arrays
- reduce `sum`, `max`, and `min` over a declared axis
- build clipped halo-visible backend arrays for `none` and `clamped`
- execute shared communication actions from prepared rank executions
- build `jax.sharding.Mesh` / `NamedSharding` objects for single-axis array
  placement when enough devices are visible
- report JAX process topology through `JaxProcessContext`: process index/count,
  local devices, primary-writer status, and coordinator address
- run `genejax-refactor-run --distributed-backend jax --sharding phi|vp|mu|sp`
  through the GMG-default gather/materialize path
- run `--jax-mode distributed` through a process-local field-solve runtime branch:
  the timestep state carries only the current process shard, and primary output
  materializes a global state before writing files

The prototype performs payload transformation with `jax.numpy` operations:
concatenate for gather, slice for clipped halos, direct reductions for
`sum`/`max`/`min`, and replicated backend-array records for broadcast. The local
backend remains the oracle in tests for ordering and shape semantics.

`execute_jax_communication_actions(...)` is the prepared-execution bridge. It
collects rank-local lowered distributions, validates that every rank declares
the same communication actions, executes them with `JaxCommunicationAdapter`,
and returns the same `results`/`required_actions` shape as the local runner.
`apply_jax_communication_actions(...)` converts those results into
`AppliedCommunicationContext`.

`jax_backend_capabilities()` returns:

- local arrays supported
- global replicated arrays supported
- backend arrays supported
- halo exchange supported for clipped boundaries
- reduction supported
- gather supported

## Distributed Direct Runtime

`RunRequest.distributed_backend="jax"` now distinguishes `jax_mode`:

- `single_host`: use visible local devices and keep process index/count as
  `0/1`.
- `distributed`: read `jax.process_index()` and `jax.process_count()` from the
  active JAX runtime.  Output writing is primary-only, so only process `0`
  creates checkpoints, diagnostics, and reports.

The distributed route is process-local for the dynamic state.  In compatibility
mode the RK stage may still materialize the full distribution before the
owner/global field solve; `source_reduce` is the field-source boundary that
narrows this path without changing the public run request.
The production distributed axes are `phi`, `v_parallel`, `mu`, and `species`.
`mesh`/R-Z domain decomposition is deferred to a field-solver/domain-decomposition
track and is not an audited JAX distributed surface.

## Field-Solver Boundary

The field-solver distribution policy accepts:

- `owner_broadcast`: current owner/global solve and broadcast contract.
- `source_reduce`: reduced field-source input contract.  It is executable in
  process-local sharded runs and reports source-reduce diagnostics.
- `distributed_solver`: reserved interface slot; it fails explicitly until a
  distributed GMG or equivalent solver is implemented.

## Still Pending

- JIT or compilation strategy
- periodic halo exchange
- fully local RHS evaluation without compatibility full-distribution materialization
- distributed field solve, instead of owner/global solve

## Forbidden Responsibilities

- defining physics operator semantics
- command-line parsing
- output/profile/memory observer behavior
- importing legacy `genejax`
- importing kinetic, field solver, timestep, runtime, IO, or CLI packages

## Open Questions

- How are compile artifacts reported?
- Which harness owns `jax.distributed.initialize(...)` in production?
- When does the field solver move from `source_reduce` to a distributed solver?
