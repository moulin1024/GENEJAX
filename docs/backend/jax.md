# JAX Backend

`genejax.backend.jax` implements the concrete JAX lowering target for
single-device, single-host multi-GPU, and multi-process distributed runs.

## Module Layout

- `stage_bundle.py`: `JaxLoweredStageBundle`, `lower_gyrokinetic_stage_bundle`,
  `resolve_operator_communication`, and cubic field-extrapolation helpers.
- `phi_species.py`: `PhiSpeciesSharding` multi-axis JAX device mesh over
  `(phi, species, vp, mu)` plus `PhiSpeciesSharding.single_device(...)` as the
  1-partition layout.
- `rz.py`: `RZSharding` and `RZModelPlan` adding R–Z spatial partitioning with
  sparse boundary halos (`genejax.sharding.rz_partition`).
- `owned_tiles.py` & `rz_tiles.py`: `OwnedTileKernels` and `RZTileKernels`
  compiling fused Vlasov + BGK collision and RK stage updates under
  `jax.shard_map`, with halo exchanges and velocity/species reductions.
- `kinetic_pallas/`: native JAX Pallas-Triton GPU kinetic kernels
  (`kernels.py`), packed geometry/stencil tables (`packing.py`), and the
  host-resident 2N pinned-memory residual stage (`host_stage.py`,
  `PallasHostResidualStage`).
- `field_bridge.py`, `field_owner.py`, `phi_field_owner.py`: `JaxFieldBridge`
  and device-resident field ownership (`FieldOwner`, `PhiFieldOwner`) mediating
  Maxwell/Ohm solves and source-mode `bpar` reconstruction.
- `residual_register.py`: `build_residual_register` selecting device/HBM or
  pinned-host 2N LSRK54 residual registers (`DeviceResidualRegister`,
  `PinnedHostResidualRegister`, `PallasHostResidualStage`).
- `hypre/`: XLA FFI bindings to HYPRE (`loader.py`, `packing.py`, `runners.py`,
  `runtime.py`, `rz_owner.py`) providing GPU/CPU BoomerAMG+PCG solves on a
  single rank or distributed MPI R–Z partitions (`HypreRZFieldOwner`).
- `backend/jax_process.py`: `JaxProcessContext` and
  `initialize_jax_distributed(...)` for multi-process coordinator setup and
  primary-only output guards.

## Sharding & Execution Modes

- **Single-device (`--sharding single`)**: runs through
  `PhiSpeciesSharding.single_device(...)` and `JaxLoweredStageBundle` with zero
  collective overhead.
- **Multi-axis sharded (`--sharding phi_species`)**: partitions across any
  combination of `--phi-partitions`, `--species-partitions`, `--vp-partitions`,
  `--mu-partitions`, and `--rz-partitions` (where the product equals the
  visible device count).
- **Distributed processes (`--distributed-backend jax --jax-mode distributed`)**:
  initializes JAX distributed via `initialize_jax_distributed`, keeps dynamic
  state sharded across processes, and restricts checkpoint/report output to
  process `0` unless sharded output is selected.
- **Memory modes (`--memory-mode auto|bounded|minimum`)**: `bounded` keeps
  device-resident buffers with buffer donation; `minimum` disables cached
  endpoint RHS and enables fused 2N LSRK54 / rolling-ring or pinned-host
  residual staging.

## Native GPU Kernels & FFI

- **Kinetic kernels**: compiled in pure JAX using Pallas-Triton
  (`backend/jax/kinetic_pallas/`) on CUDA GPUs, with standard XLA/JAX tile
  kernels on CPU or when Pallas is disabled. No standalone CUDA C++ kinetic FFI
  library is required.
- **Field solver**: HYPRE is loaded dynamically via XLA FFI
  (`backend/jax/hypre/loader.py`) using `GENEJAX_HYPRE_ROOT` (GPU CUDA/HYPRE
  when available, with CPU HYPRE fallback). `direct` remains an explicit
  small-mesh verification oracle.

## Distributed Verification Gate

```bash
JAX_DISTRIBUTED_MULTIPROCESS=1 python -m pytest \
  tests/test_run_workflow_jax_distributed_multiprocess.py -q
```

## Layering Boundaries

`genejax.backend.jax` must not:

- redefine physics operator semantics outside `genejax.operators` /
  `genejax.kinetic`
- parse CLI arguments or own observer/file-output logic
- import runtime orchestration or workflow entry points
