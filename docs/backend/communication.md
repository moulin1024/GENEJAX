# Backend Communication

Communication requirements are declared declaratively by physics operators
(`genejax.sharding.CommunicationPlan`) and lowered to JAX collectives during
stage-bundle construction.

## Declarative Requirements (`genejax.operators` -> `genejax.sharding`)

`GyrokineticRhsOperator.communication` aggregates backend-neutral requirements
from its constituent terms:

- `HaloRequirement(axis, width, boundary)`: e.g. periodic `phi` width 2 for
  the parallel field-line stencil, clamped `v_parallel` width 2 for the 4th-order
  `vp` stencil, and `mesh` stencil/map adjacency for R–Z partitioning.
- `ReductionRequirement(axis, operation)`: e.g. `sum` over `species`,
  `v_parallel`, and `mu` for Maxwell/Ohm field moments and BGK collision
  moments.
- `GatherRequirement(axis, target)`: when global views are requested by a
  field-solve distribution policy.

## Lowering To JAX Collectives (`resolve_operator_communication`)

`genejax.backend.jax.stage_bundle.resolve_operator_communication(operator, layout, model=model)`
validates every declared requirement against the active `PhiSpeciesSharding` or
`RZSharding` mesh and emits an immutable tuple of lowered collective records:

| Requirement | Partitioned Axis | Lowered Collective |
|---|---|---|
| `HaloRequirement("phi", width<=2, "periodic")` | `phi` (`parts > 1`) | `jax.lax.ppermute` ring halo exchange |
| `HaloRequirement("v_parallel", width<=2, "clamped")` | `vp` (`parts > 1`) | `jax.lax.ppermute` clamped neighbor exchange |
| `HaloRequirement("mesh", ...)` | `rz` (`parts > 1`) | `RZRows.exchange` edge-colored pairwise `ppermute` |
| `ReductionRequirement(axis, op)` | `species`, `vp`, `mu` (`parts > 1`) | `jax.lax.p<op>` (e.g. `psum`) |
| `GatherRequirement(axis, target)` | any partitioned axis | `jax.lax.all_gather` |

When an axis has `parts == 1` (including single-device runs via
`PhiSpeciesSharding.single_device`), no collective is emitted for that axis.
Invalid halo widths, undersized velocity shards, or R–Z halos without an
`RZSharding` plan raise `ValueError` at lowering time before compilation.

## Execution Inside `shard_map`

- **Toroidal (`phi`) & velocity (`vp`) halos**: executed directly inside
  `OwnedTileKernels` and `RZTileKernels` via `jax.lax.ppermute` over the
  corresponding mesh axis.
- **R–Z spatial halos**: scheduled on host by
  `genejax.sharding.rz_partition.RZRows` using edge-colored pairwise rounds so
  only unique remote boundary rows are transferred per step.
- **Moment reductions**: Maxwell, Ohm, and BGK collision moments reduce locally
  first and exchange only compact mesh-sized moment arrays via `jax.lax.psum`
  over partitioned `species`, `vp`, and `mu` axes.
- **Distributed HYPRE field solves**: when `rz_partitions > 1`,
  `HypreRZFieldOwner` exchanges global-row sparse linear systems directly across
  MPI ranks inside HYPRE without gathering full R–Z fields onto one device.
