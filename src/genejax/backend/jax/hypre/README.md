# HYPRE XLA FFI Field-Solver Backend

Owns the concrete JAX/XLA FFI lowering for distributed HYPRE field solves
(quasineutrality, Ampere, Ohm, and general five-point elliptic systems) across
both CUDA GPUs and CPU host fallback.

## Module Layout

- `loader.py`: HYPRE/MPI discovery (`GENEJAX_HYPRE_ROOT` / `HYPRE_DIR` / `pkg-config` /
  environment prefixes / standard paths), CUDA (`nvcc`) and CPU-only (`mpicxx`/`g++`)
  compilation, and XLA FFI target registration.
- `packing.py`: Versioned binary ABI serialization (`ModelRegHeader` + static mesh arrays).
- `runtime.py`: Direct GPU/CPU initialization, persistent multi-GPU CUDA IPC worker pool
  (`jax_mode="single_host"`), and weakref-safe model registration cache.
- `runners.py`: Model-specialized XLA FFI runners (`Maxwell`, `Ohm`, general operator) and
  unified `FieldSolverBackend` contract factory.
- `rz_owner.py`: `HypreRZFieldOwner` for distributed MPI RZ solves across `shard_map` meshes.
- `csrc/`: Modular C++/CUDA sources (`hypre_protocol.hpp`, `hypre_kernels.cuh`,
  `hypre_engine.hpp`, `hypre_ffi.cu`, `hypre_worker.cu`).

## Boundaries

- Must not import `timestep`, `workflows`, `cli`, `io`, or `mesh`.
- Must not read `os.environ` directly; all configuration enters via `HyprePolicy` and
  `ObservabilityPolicy` from `genejax.model.policies`.
- CPU fallback compiles without `nvcc` using a standard C++17 compiler.
