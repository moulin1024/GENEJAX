"""Compatibility exports for preprocessing mesh products."""

from refactor.preprocessing.mesh.fieldline import (
    MAP_SPECS,
    EquilibriumMeshProducts,
    build_equilibrium_mesh_products,
    read_equilibrium_reference_for_mesh,
)

__all__ = [
    "MAP_SPECS",
    "EquilibriumMeshProducts",
    "build_equilibrium_mesh_products",
    "read_equilibrium_reference_for_mesh",
]
