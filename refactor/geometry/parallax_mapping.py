"""Compatibility exports for preprocessing mesh mapping."""

from __future__ import annotations

from refactor.preprocessing.mesh.mapping import (
    DISTRICT_DOME,
    DISTRICT_PRIVFLUX,
    DISTRICT_SOL,
    NO_PARCON,
    PARCON_COMPUTE_TO_TARGET,
    PARCON_TARGET_TO_COMPUTE,
    PINFO_INNER,
    MeshPlane,
    build_map_csr,
    build_maps_on_mesh,
    build_maps_on_mesh_cupy,
    build_not_in_target,
    build_parcon_array,
    build_parcon_array_cupy,
    csr_row_has_entries,
    csr_row_has_entries_cupy,
    mesh_plane_from_netcdf,
    mesh_plane_from_netcdf_group,
)

__all__ = [
    "DISTRICT_DOME",
    "DISTRICT_PRIVFLUX",
    "DISTRICT_SOL",
    "NO_PARCON",
    "PARCON_COMPUTE_TO_TARGET",
    "PARCON_TARGET_TO_COMPUTE",
    "PINFO_INNER",
    "MeshPlane",
    "build_map_csr",
    "build_maps_on_mesh",
    "build_maps_on_mesh_cupy",
    "build_not_in_target",
    "build_parcon_array",
    "build_parcon_array_cupy",
    "csr_row_has_entries",
    "csr_row_has_entries_cupy",
    "mesh_plane_from_netcdf",
    "mesh_plane_from_netcdf_group",
]
