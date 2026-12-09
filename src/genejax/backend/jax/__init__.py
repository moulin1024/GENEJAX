"""JAX concrete lowering: device meshes, field owners, owned tiles, and residual storage."""

from __future__ import annotations

from genejax.backend.jax.field_owner import FieldOwner
from genejax.backend.jax.host_residual import StreamedResidualKernels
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
from genejax.backend.jax.rz import RZModelPlan, RZSharding, balanced_csr_tables, model_plan
from genejax.backend.jax.rz_field_owner import RZFieldOwner
from genejax.backend.jax.rz_tiles import RZTileKernels

__all__ = [
    "FieldOwner",
    "LocalBlock",
    "OwnedTileKernels",
    "PhiFieldOwner",
    "PhiSpeciesSharding",
    "PinnedResidualPool",
    "PinnedTile",
    "RZFieldOwner",
    "RZModelPlan",
    "RZSharding",
    "RZTileKernels",
    "StreamedResidualKernels",
    "balanced_csr_tables",
    "mesh_local_static_kernel",
    "model_plan",
    "phi_halos",
    "stencil_tile",
    "vp_halos",
]
