# Distributed HYPRE Field Solver

Production field solves in GeneJAX use **HYPRE** (ParCSR PCG + BoomerAMG)
bound through **XLA FFI**, owned by `src/genejax/backend/jax/hypre/`.

## Architecture

```text
field_solver/stage/solve.py (backend-neutral contract + lazy loader)
  -> backend/jax/hypre/runners.py (Maxwell, Ohm, general 5-point FFI runners)
  -> backend/jax/hypre/rz_owner.py (HypreRZFieldOwner for distributed MPI RZ)
  -> backend/jax/hypre/runtime.py (direct GPU/CPU + multi-GPU CUDA IPC pool)
  -> backend/jax/hypre/csrc/ (hypre_protocol.hpp, hypre_kernels.cuh,
                              hypre_engine.hpp, hypre_ffi.cu, hypre_worker.cu)
```

## Execution Modes

1. **Single-GPU / Multi-Process Distributed (`jax_mode="distributed"`)**:
   Runs HYPRE directly in-process with zero-copy device pointers
   (`MPI_COMM_SELF` when `rz_partitions == 1`, or `MPI_Comm_split` per
   `(phi, mu, species)` lane when `rz_partitions > 1`).
2. **Single-Process Multi-GPU (`jax_mode="single_host"`, `N > 1` GPUs)**:
   Lazily spawns a persistent `N`-rank MPI worker daemon (`hypre_worker.cu`,
   one rank per GPU) with same-GPU CUDA IPC staging buffers and shared-memory
   futex signaling. This avoids conflicts with HYPRE's process-global
   `_hypre_handle` singleton while enabling true parallel per-GPU and
   distributed MPI RZ solves.
3. **CPU Host Fallback (`JAX_PLATFORMS=cpu`)**:
   Runs HYPRE with `HYPRE_MEMORY_HOST` / `HYPRE_EXEC_HOST`. On systems without
   `nvcc`, the loader compiles a pure C++17 CPU-only shared library with
   `mpicxx` / `g++` / `clang++`.

## Configuration (`HyprePolicy`)

All HYPRE settings are centralized in `genejax.model.policies.HyprePolicy` and
resolved from environment variables (never read directly inside kernels):

- Discovery: `GENEJAX_HYPRE_ROOT` (or `HYPRE_DIR`, `HYPRE_ROOT`),
  `GENEJAX_MPI_ROOT` (or `MPI_HOME`, `MPI_ROOT`), `pkg-config`,
  `CMAKE_PREFIX_PATH` / `CONDA_PREFIX` / `VIRTUAL_ENV` / `LD_LIBRARY_PATH`,
  and standard `/usr/local`, `/usr`.
- BoomerAMG & Krylov: `GENEJAX_HYPRE_COARSEN_TYPE` (`8` PMIS),
  `GENEJAX_HYPRE_INTERP_TYPE` (`6` Ext+i), `GENEJAX_HYPRE_RELAX_TYPE` (`7`
  Weighted Jacobi), `GENEJAX_HYPRE_RELAX_WEIGHT` (`0.80`),
  `GENEJAX_HYPRE_NUM_SWEEPS` (`1`), `GENEJAX_HYPRE_STRONG_THRESHOLD` (`0.25`),
  `GENEJAX_HYPRE_MAX_COARSE_SIZE` (`256`), `GENEJAX_HYPRE_KRYLOV` (`auto`),
  `GENEJAX_HYPRE_AMG_REUSE_MAX_STEPS` (`100`),
  `GENEJAX_HYPRE_AMG_REFRESH_ITER_RATIO` (`1.5`),
  `GENEJAX_HYPRE_TOL_SAFETY_FACTOR` (`0.50`).
- Runtime: `GENEJAX_HYPRE_WORKER_MODE` (`auto` | `direct` | `ipc`),
  `GENEJAX_HYPRE_GPU_AWARE_MPI` (`0`), `GENEJAX_HYPRE_UMPIRE_POOL_MB` (`128`),
  and `GENEJAX_HYPRE_TRACE` (via `ObservabilityPolicy`).

## Key Performance Properties

- **Static Ampere setup reuse**: Ampere's operator is constant across steps;
  BoomerAMG setup runs once per `(model_id, B)`.
- **Adaptive BoomerAMG reuse & drift refresh**: Quasineutrality and Ohm reuse
  their BoomerAMG hierarchy for up to `amg_reuse_max_steps` solves, with
  automatic rebuild on iteration drift or convergence stall and residual-correction
  polishing guaranteeing exact unscaled per-plane `L2` tolerances.
- **Zero-copy finest-level loading**: Only `mesh_lvl_001` is loaded from
  `mesh.nc`; coarse geometric hierarchies are not allocated.
