"""JAX concrete lowering: device meshes, field owners, owned tiles, and residual storage."""

from __future__ import annotations

from genejax.backend.jax.compat import shard_map
from genejax.backend.jax.field_bridge import (
    JaxFieldBridge,
    unpack_maxwell_diagnostics,
    unpack_ohm_diagnostics,
)
from genejax.backend.jax.field_owner import FieldOwner
from genejax.backend.jax.host_residual import StreamedResidualKernels
from genejax.backend.jax.hypre_field import HypreRZFieldOwner
from genejax.backend.jax.owned_tiles import OwnedTileKernels
from genejax.backend.jax.phi_field_owner import PhiFieldOwner
from genejax.backend.jax.phi_species import (
    LocalBlock,
    PhiSpeciesSharding,
    phi_halos,
    stencil_tile,
    vp_halos,
)
from genejax.backend.jax.phi_species_kernels import mesh_local_static_kernel
from genejax.backend.jax.pinned_residual import PinnedResidualPool, PinnedTile
from genejax.backend.jax.residual_register import (
    DeviceResidualRegister,
    PinnedHostResidualRegister,
    build_residual_register,
)
from genejax.backend.jax.rz import RZModelPlan, RZSharding, balanced_csr_tables, model_plan
from genejax.backend.jax.rz_tiles import RZTileKernels
from genejax.backend.jax.stage_bundle import (
    JaxLoweredStageBundle,
    cached_rk4_update,
    lower_gyrokinetic_stage_bundle,
)

RZFieldOwner = HypreRZFieldOwner

__all__ = [
    "DeviceResidualRegister",
    "FieldOwner",
    "HypreRZFieldOwner",
    "JaxFieldBridge",
    "JaxLoweredStageBundle",
    "LocalBlock",
    "OwnedTileKernels",
    "PhiFieldOwner",
    "PhiSpeciesSharding",
    "PinnedHostResidualRegister",
    "PinnedResidualPool",
    "PinnedTile",
    "RZFieldOwner",
    "RZModelPlan",
    "RZSharding",
    "RZTileKernels",
    "StreamedResidualKernels",
    "balanced_csr_tables",
    "build_residual_register",
    "cached_rk4_update",
    "lower_gyrokinetic_stage_bundle",
    "mesh_local_static_kernel",
    "model_plan",
    "phi_halos",
    "shard_map",
    "stencil_tile",
    "unpack_maxwell_diagnostics",
    "unpack_ohm_diagnostics",
    "vp_halos",
]
