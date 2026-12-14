# backend.jax

Owns concrete JAX/XLA lowering: device meshes, shard-mapped kinetic kernels,
field bridges/owners, residual storage registers, and native CUDA/HYPRE XLA FFI
extensions.

## Responsibilities

- Lower backend-neutral operators, sharding specs, and policies into compiled JAX
  executables (`stage_bundle.py`, `owned_tiles.py`, `rz_tiles.py`).
- Couple distributed kinetic stages to field solves (`field_bridge.py`,
  `phi_field_owner.py`, `field_owner.py`, `hypre/`).
- Manage device and pinned-host residual registers (`residual_register.py`,
  `host_residual.py`, `pinned_residual.py`).
- Compile and cache native CUDA/C++ XLA FFI targets (`_cuda_build.py`,
  `cuda_kinetic.py`, `hypre/`).

## Forbidden Imports

- `genejax.timestep`
- `genejax.workflows`
- `genejax.cli`
- `genejax.io`
- `genejax.mesh`
- Direct `os.environ` / `os.getenv` reads (all switches enter via `genejax.model.policies`).
