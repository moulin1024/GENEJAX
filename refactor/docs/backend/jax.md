# JAX Backend

This page defines the JAX-specific lowering boundary. The current implementation
is a data-movement prototype, not a full distributed runtime.

## Current Responsibilities

- accept `LoweredArray(storage="backend")` payloads
- gather `phi` shards into a global backend array
- broadcast one global array to rank-indexed backend arrays
- reduce `sum`, `max`, and `min` over a declared axis
- build clipped halo-visible backend arrays for `none` and `clamped`
- execute shared communication actions from prepared rank executions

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

## Still Pending

- real device mesh construction
- named sharding / partition specs
- real cross-device collectives
- JIT or compilation strategy
- periodic halo exchange
- multi-process initialization

## Forbidden Responsibilities

- defining physics operator semantics
- command-line parsing
- output/profile/memory observer behavior
- importing legacy `genejax`
- importing kinetic, field solver, timestep, runtime, IO, or CLI packages

## Open Questions

- Which JAX sharding API is the first target?
- How are compile artifacts reported?
- How are multi-process initialization details isolated?
