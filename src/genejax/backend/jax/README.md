# backend.jax

Owns concrete JAX/XLA lowering: device meshes, shard-mapped kinetic kernels,
field bridges/owners, residual storage registers, native JAX Pallas-Triton
kinetic kernels, and the distributed HYPRE XLA FFI field solver.

## Responsibilities

- Lower backend-neutral operators, sharding specs, and policies into compiled JAX
  executables (`stage_bundle.py`, `owned_tiles.py`, `rz_tiles.py`).
- Couple distributed kinetic stages to field solves (`field_bridge.py`,
  `phi_field_owner.py`, `field_owner.py`, `hypre/`).
- Implement fused Pallas-Triton GPU kinetic kernels and pinned-host 2N residual
  registers (`residual_register.py`, `kinetic_pallas/`).
- Compile and cache the distributed HYPRE XLA FFI backend (`_cuda_build.py`,
  `hypre/`).

## Forbidden Imports

- `genejax.timestep`
- `genejax.workflows`
- `genejax.cli`
- `genejax.io`
- `genejax.mesh`
- Direct `os.environ` / `os.getenv` reads (all switches enter via `genejax.model.policies`).
