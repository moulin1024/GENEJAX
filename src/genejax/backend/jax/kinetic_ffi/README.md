# Unified Kinetic XLA FFI Backend (`genejax.backend.jax.kinetic_ffi`)

Fused kinetic Vlasov RHS, BGK collision, dynamic induction, RK/LSRK stage update,
velocity-moment reduction, and host-offloaded 2N LSRK residual staging exposed as
typed XLA FFI targets on both **CUDA GPUs** and **pure C++17 CPUs** (no `nvcc`
required on CPU-only machines).

## Supported Capabilities
- **Parallel stencils**: `native` (4 forward CSR maps) and `skew` (4 forward + 4
  pre-scaled transpose CSR maps with `W = J |B|` weighting).
- **Spatial & velocity sharding**: `phi`, `species`, `mu`, `vp` (with 2-cell halos),
  and `rz` (compact 1-ring remote ghost reads with zero full-distribution scatter).
- **Host-offloaded LSRK residual (`MODE_LSRK_HOST_STAGE`)**: 3-way overlapped
  async H2D + compute + D2H with `cudaHostAlloc` on GPUs, and per-device host RAM
  storage on CPUs.

## Module Layout
- `loader.py` — On-demand CUDA (`nvcc`) or CPU-only (`g++`/`clang++`) compilation
  into `~/.cache/genejax_kinetic_ffi` and dual-platform XLA FFI registration.
- `packing.py` — Static CSR/neighbor/geometry packing (global and per-RZ-rank)
  plus per-stage 2D field derivatives and BGK pair parameters.
- `calls.py` — Typed `jax.ffi.ffi_call` wrappers (`genejax_kinetic_stage`,
  `genejax_velocity_moments`, `genejax_finish_rhs`).
- `host_stage.py` — `FfiHostResidualStage` managing host residual lifecycle.
- `csrc/` — Native headers and FFI entrypoint (`kinetic_common.hpp`,
  `kinetic_kernels.cuh`, `kinetic_cpu.hpp`, `kinetic_ffi.cu`).
