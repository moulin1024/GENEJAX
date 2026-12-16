# Backend Lowering

Backend lowering implements the lowering boundary (`Pi_Lambda`) that maps
backend-neutral physics operators, unified sharding layouts, and execution
policies into executable stage bundles consumed by time integrators.

## Core Protocols (`genejax.backend.stage_bundle`)

The backend-neutral target contracts are defined as runtime-checkable
protocols:

- `FieldBridge`: lowered electromagnetic field coupling (`place_fields`,
  `solve_maxwell`, `solve_ohm`, `source_bpar`) over the active layout and field
  owner policy.
- `ResidualRegister`: 2N low-storage residual register (`advance_stage`,
  `release`, `storage_kind`, `last_stage_timing`) supporting device/HBM or
  pinned-host storage for `fe-lsrk54`.
- `LoweredStageBundle`: unified stage execution bundle exposing `operator`,
  `layout`, `communication_schedule`, `field_bridge`, `residual_register`,
  `log_for`, and the RK4/FERK4/LSRK54 stage methods (`rk4_first`,
  `rk4_cached_first`, `rk4_advance`, `rk4_final`, `synchronize`).

## JAX Lowering (`genejax.backend.jax.stage_bundle`)

`lower_gyrokinetic_stage_bundle(model, *, resources, layout=None, operator=None, ...)`
is the single production lowering entry point:

1. Resolves `ExecutionPolicies` (`physics`, `kernel`, `field_solve`, `memory`).
2. Builds or accepts a `GyrokineticRhsOperator` whose `communication` plan
   declares all required halos, reductions, and gathers.
3. Resolves the active layout: when `layout is None`, constructs
   `PhiSpeciesSharding.single_device(...)` so single-device execution uses the
   same 1-partition layout path as multi-device runs.
4. Calls `resolve_operator_communication(operator, layout, model=model)` to
   validate halo widths and shard divisibility and materialize the active
   `communication_schedule` (empty when all axes have 1 partition).
5. Instantiates the kinetic tile kernels (`RZTileKernels` when `rz` is
   partitioned, otherwise `OwnedTileKernels`), the `JaxFieldBridge`, and an
   optional `ResidualRegister` (`build_residual_register`) when
   `residual_storage` is requested.
6. Returns a `JaxLoweredStageBundle` consumed uniformly by
   `run_bounded_rk4`, `run_bounded_ferk4`, and `run_fe_lsrk54`.

## Layering Boundary

- Physics operators (`genejax.operators`, `genejax.kinetic`) never import JAX
  device meshes, `shard_map`, Pallas-Triton kernels, or HYPRE FFI bindings.
- Time integrators (`genejax.timestep.integrators`) program exclusively against
  the `LoweredStageBundle` protocol.
- Backend-specific compilation, sharding, Pallas-Triton fusion, host residual
  streaming, and HYPRE XLA FFI remain isolated inside `genejax.backend.jax`.
