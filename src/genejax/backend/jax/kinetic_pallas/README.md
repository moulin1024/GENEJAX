# Native JAX Pallas-Triton Kinetic Backend (`genejax.backend.jax.kinetic_pallas`)

Pure Python/JAX fused kinetic backend built on `jax.experimental.pallas` (Triton GPU lowering)
and cuBLAS/XLA DGEMM velocity moments — zero C++, zero CUDA, zero `nvcc`, and zero custom FFI.

## Architecture

- `kernels.py` — Fused Pallas-Triton kernels for all kinetic stage modes (`rhs`, `ohm`,
  `ohm_cached`, `ferk4` first/advance/final, `lsrk` first/residual/first_fused/stage_fused/
  host_plane), in-place `finish_rhs`, and fused 2D field derivative packing.
  - Uses fixed-width 2D padded forward maps for native stencils (compile-time loop bounds
    enabling Triton `num_stages=2` software pipelining) with dynamic CSR fallback for skew
    and RZ-ghost stencils, plus coalesced `(n_phi, 17, n_mesh)` 2D field packing.
  - Supports all sharding axes (`phi`, `species`, `vp` with halos, `mu`, and `rz` with ghosts).
  - Splits interior planes (`k=2..n_phi-3`) from boundary planes for non-donated modes so XLA
    can overlap asynchronous NVLink P2P halo transfers directly behind interior compute.
  - Uses an exact 3-plane rolling ring buffer for donated-`f` in-place FERK4/LSRK updates.
- `packing.py` — Static CSR/neighbor/geometry packing (global and per-RZ rank), cuBLAS DGEMM
  velocity moments (`velocity_moments_cublas`), and 2D field/BGK parameter preparation.
- `host_stage.py` — `PallasHostResidualStage` implementing `pinned_host` 2N LSRK residual
  staging via JAX's native `memory_kind="pinned_host"` sharding with double-buffered H2D/D2H
  transfers and a pure-JAX CPU fallback.
