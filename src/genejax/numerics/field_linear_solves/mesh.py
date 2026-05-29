"""Mesh preparation for functional field-equation solves."""

from typing import Optional

import numpy as np

from .csr_assembly import (
    BND_TYPE_DIRICHLET_IMMERSED,
    BND_TYPE_DIRICHLET_ZERO,
    BND_TYPE_NEUMANN,
)
from .equilibrium_adapter import equilibrium_mesh_as_field_mesh
from .types import FieldMeshState


def _boundary_code(boundary: str) -> int:
    if boundary == "neumann":
        return BND_TYPE_NEUMANN
    if boundary in ("immersed-dirichlet", "ghost-dirichlet"):
        return BND_TYPE_DIRICHLET_IMMERSED
    return BND_TYPE_DIRICHLET_ZERO


def build_field_mesh_state(
    equilibrium_mesh,
    *,
    boundary: str = "dirichlet-zero",
    immersed_dirichlet_alpha: float = 0.5,
    boundary_values: Optional[np.ndarray] = None,
) -> FieldMeshState:
    """Build the immutable mesh state used by the refactored executors."""

    valid = (
        "dirichlet-zero",
        "genex-dirichlet",
        "sheath",
        "neumann",
        "immersed-dirichlet",
        "ghost-dirichlet",
    )
    if boundary not in valid:
        raise ValueError("boundary must be one of %r" % (valid,))

    field_mesh = equilibrium_mesh_as_field_mesh(equilibrium_mesh)
    bnd_type = _boundary_code(str(boundary))
    types = np.full(field_mesh.n_points_boundary, bnd_type, dtype=np.int32)
    values = (
        np.zeros(field_mesh.n_points_boundary, dtype=np.float64)
        if boundary_values is None
        else np.asarray(boundary_values, dtype=np.float64)
    )
    if values.shape != (field_mesh.n_points_boundary,):
        raise ValueError(
            "boundary_values shape %r does not match (%d,)"
            % (values.shape, field_mesh.n_points_boundary)
        )
    inner0 = np.asarray(field_mesh.inner_indices, dtype=np.int64) - 1
    return FieldMeshState(
        mesh=field_mesh,
        boundary_types=types,
        boundary_values=values,
        inner0=inner0,
        immersed_dirichlet_alpha=float(immersed_dirichlet_alpha),
    )
