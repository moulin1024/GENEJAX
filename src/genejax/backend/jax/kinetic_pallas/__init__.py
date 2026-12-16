"""Native JAX Pallas-Triton fused kinetic backend (zero C++/CUDA FFI)."""

from __future__ import annotations

from genejax.backend.jax.kinetic_pallas.host_stage import PallasHostResidualStage
from genejax.backend.jax.kinetic_pallas.kernels import (
    MODE_FERK4_ADVANCE,
    MODE_FERK4_FINAL,
    MODE_FERK4_FIRST,
    MODE_LSRK_FIRST,
    MODE_LSRK_FIRST_FUSED,
    MODE_LSRK_HOST_PLANE,
    MODE_LSRK_RESIDUAL,
    MODE_LSRK_STAGE_FUSED,
    MODE_OHM,
    MODE_OHM_CACHED,
    MODE_RHS,
    call_finish_rhs_pallas,
    call_host_plane_pallas,
    call_kinetic_stage_pallas,
    pallas_kinetic_available,
    prepare_fields_packed_pallas,
)
from genejax.backend.jax.kinetic_pallas.packing import (
    build_scalars,
    pack_rz_static_kinetic_arrays,
    pack_static_kinetic_arrays,
    prepare_coll_params_2d,
    prepare_fields_packed_toroidal,
    velocity_moments_cublas,
)

__all__ = [
    "MODE_FERK4_ADVANCE",
    "MODE_FERK4_FINAL",
    "MODE_FERK4_FIRST",
    "MODE_LSRK_FIRST",
    "MODE_LSRK_FIRST_FUSED",
    "MODE_LSRK_HOST_PLANE",
    "MODE_LSRK_RESIDUAL",
    "MODE_LSRK_STAGE_FUSED",
    "MODE_OHM",
    "MODE_OHM_CACHED",
    "MODE_RHS",
    "PallasHostResidualStage",
    "build_scalars",
    "call_finish_rhs_pallas",
    "call_host_plane_pallas",
    "call_kinetic_stage_pallas",
    "pack_rz_static_kinetic_arrays",
    "pack_static_kinetic_arrays",
    "pallas_kinetic_available",
    "prepare_coll_params_2d",
    "prepare_fields_packed_pallas",
    "prepare_fields_packed_toroidal",
    "velocity_moments_cublas",
]
