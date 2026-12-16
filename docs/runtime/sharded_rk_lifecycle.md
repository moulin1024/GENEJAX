# Sharded RK Lifecycle

Sharded time stepping runs through the same unified lowering and integrator
stack as single-device execution, with `PhiSpeciesSharding.single_device`
representing the 1-partition special case.

## Execution Flow

```text
RunRequest / ExecutionSpec
  -> prepare_solver_resources           (genejax.timestep.preparation)
  -> GyrokineticRhsOperator             (genejax.operators.gyrokinetic)
  -> lower_gyrokinetic_stage_bundle     (genejax.backend.jax.stage_bundle)
       ├── resolve_operator_communication -> active collective schedule
       ├── OwnedTileKernels / RZTileKernels (shard_map + Pallas-Triton GPU kernels)
       ├── JaxFieldBridge (PhiFieldOwner / HypreRZFieldOwner / FieldOwner)
       └── ResidualRegister (device / HBM / pinned_host for FE-LSRK54)
  -> BoundedRkRunner / FeLsrk54Runner   (genejax.timestep.{bounded,lsrk54}_runner)
  -> RuntimeStepResult + RuntimeEvent stream -> Observers
```

Physics operators declare communication requirements (`HaloRequirement`,
`ReductionRequirement`, `GatherRequirement`) without executing collectives.
`resolve_operator_communication` validates and lowers those declarations
against the active `PhiSpeciesSharding` or `RZSharding` mesh before kernel
compilation.

## Supported Sharding & Solver Surfaces

- **Single-device (`--sharding single`)**: uses
  `PhiSpeciesSharding.single_device(...)` through `JaxLoweredStageBundle` with
  an empty `communication_schedule` (zero collective overhead).
- **Multi-axis sharded (`--sharding phi_species`)**: partitions across any
  combination of `phi`, `species`, `vp`, `mu`, and `rz` partitions matching
  visible devices.
- **HYPRE default field solver (`--field-solver hypre`)**: runs GPU/CPU HYPRE
  BoomerAMG+PCG via XLA FFI on single-device owners (`PhiFieldOwner`) or
  distributed MPI R–Z partitions (`HypreRZFieldOwner` when `rz_partitions > 1`).
- **Direct verification oracle (`--field-solver direct`)**: sparse direct field
  solve via `DirectRkRunner` for small-mesh parity and regression tests.
- **Multi-process JAX (`--distributed-backend jax --jax-mode distributed`)**:
  reads process rank/count via `JaxProcessContext`, keeps dynamic state sharded
  across processes, and restricts checkpoint/report writing to primary process
  `0` unless sharded output is selected.
- **Integrators**: `rk4`, `ferk4` (3 RK4 startup steps + cubic field
  extrapolation), and `fe-lsrk54` (Carpenter–Kennedy 5-stage 2N low-storage RK
  with linear buffer donation and optional pinned-host residual register).
- **Observers**: `--profile` (`ProfilingObserver` / `StepProfiler`) and
  `GENEJAX_TIMING=1` (`TimingObserver`) attach to the same runner without
  duplicating execution paths.

## Validation Gates

- CPU multi-device sharded parity tests (`XLA_FLAGS=--xla_force_host_platform_device_count=...`)
  verify `phi`, `species`, `vp`, `mu`, and `rz` sharding against single-device
  references.
- Explicit multi-process gate:

```bash
JAX_DISTRIBUTED_MULTIPROCESS=1 python -m pytest \
  tests/test_run_workflow_jax_distributed_multiprocess.py -q
```
