"""Unified CUDA + pure-C++17 CPU XLA FFI backend for fused kinetic kernels."""

from __future__ import annotations

from genejax.backend.jax.kinetic_ffi.calls import (
    EXTRA_ARG_OFFSET,
    MODE_FERK4_ADVANCE,
    MODE_FERK4_FINAL,
    MODE_FERK4_FIRST,
    MODE_LSRK_FIRST,
    MODE_LSRK_FIRST_FUSED,
    MODE_LSRK_HOST_STAGE,
    MODE_LSRK_RESIDUAL,
    MODE_LSRK_STAGE_FUSED,
    MODE_OHM,
    MODE_OHM_CACHED,
    MODE_RHS,
    call_finish_rhs_ffi,
    call_kinetic_stage_ffi,
    call_velocity_moments_ffi,
)
from genejax.backend.jax.kinetic_ffi.host_stage import FfiHostResidualStage
from genejax.backend.jax.kinetic_ffi.loader import (
    LoadedKineticLibrary,
    allocate_host_residual_handle,
    ensure_loaded,
    free_host_residual_handle,
    kinetic_ffi_available,
)
from genejax.backend.jax.kinetic_ffi.packing import (
    build_scalars,
    pack_rz_static_kinetic_arrays,
    pack_static_kinetic_arrays,
    prepare_coll_params_2d,
    prepare_fields_packed_toroidal,
)

__all__ = [
    "EXTRA_ARG_OFFSET",
    "FfiHostResidualStage",
    "LoadedKineticLibrary",
    "MODE_FERK4_ADVANCE",
    "MODE_FERK4_FINAL",
    "MODE_FERK4_FIRST",
    "MODE_LSRK_FIRST",
    "MODE_LSRK_FIRST_FUSED",
    "MODE_LSRK_HOST_STAGE",
    "MODE_LSRK_RESIDUAL",
    "MODE_LSRK_STAGE_FUSED",
    "MODE_OHM",
    "MODE_OHM_CACHED",
    "MODE_RHS",
    "allocate_host_residual_handle",
    "build_scalars",
    "call_finish_rhs_ffi",
    "call_kinetic_stage_ffi",
    "call_velocity_moments_ffi",
    "ensure_loaded",
    "free_host_residual_handle",
    "kinetic_ffi_available",
    "pack_rz_static_kinetic_arrays",
    "pack_static_kinetic_arrays",
    "prepare_coll_params_2d",
    "prepare_fields_packed_toroidal",
]
