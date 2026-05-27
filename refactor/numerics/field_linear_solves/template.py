"""Runtime field-linear-solve topology templates.

This module builds the fixed mesh/CSR template used by both host field solves
and the JAX static-context adapter.  It intentionally accepts a runtime
``StaticContext``-like object by duck typing so the numerical assembly code
does not import runtime types.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .csr_assembly import (
    BND_TYPE_DIRICHLET_ZERO,
    allocate_eq_matrix,
    compute_boundary_row_data,
    compute_field_equation_stencil,
)
from .types import FieldEquationMesh


def runtime_field_mesh(context: Any) -> FieldEquationMesh:
    cache = context.metadata.setdefault("_runtime_field_solver_cache", {})
    if "mesh" in cache:
        return cache["mesh"]
    data = context.metadata["field_mesh"]
    n_points = int(data["cart_i"].size)
    mesh_plane = getattr(getattr(context, "equilibrium", None), "mesh_plane", None)
    spacing = float(getattr(mesh_plane, "spacing", context.run.mesh.spacing_rz))
    mesh = FieldEquationMesh(
        lvl=1,
        lvst=1,
        spacing_f=spacing,
        spacing_c=spacing,
        size_neighbor=2,
        size_ghost_layer=0,
        xmin=float(context.equilibrium.mesh_plane.xmin),
        ymin=float(context.equilibrium.mesh_plane.ymin),
        nx_f=int(np.max(data["cart_i"])),
        ny_f=int(np.max(data["cart_j"])),
        cart_i=np.asarray(data["cart_i"], dtype=np.int32),
        cart_j=np.asarray(data["cart_j"], dtype=np.int32),
        pinfo=np.asarray(data["pinfo"], dtype=np.int32),
        district=np.asarray(data["district"], dtype=np.int32),
        inner_indices=np.asarray(data["inner_indices"], dtype=np.int32),
        boundary_indices=np.asarray(data["boundary_indices"], dtype=np.int32),
        ghost_indices=np.asarray(data["ghost_indices"], dtype=np.int32),
        index_neighbor=np.asarray(data["index_neighbor"], dtype=np.int32),
        n_points=n_points,
        n_points_inner=int(data["inner_indices"].size),
        n_points_boundary=int(data["boundary_indices"].size),
        n_points_ghost=int(data["ghost_indices"].size),
        metadata=(("source", "runtime.mesh_nc"),),
    )
    cache["mesh"] = mesh
    return mesh


def assembly_template(context: Any) -> dict[str, Any]:
    cache = context.metadata.setdefault("_runtime_field_solver_cache", {})
    if "assembly_template" in cache:
        return cache["assembly_template"]
    mesh = runtime_field_mesh(context)
    boundary_types = np.full(mesh.n_points_boundary, BND_TYPE_DIRICHLET_ZERO, dtype=np.int32)
    boundary_values = np.zeros(mesh.n_points_boundary, dtype=np.float64)
    fes = compute_field_equation_stencil(mesh)
    boundary_rows = compute_boundary_row_data(mesh)
    indptr, indices, row_order = allocate_eq_matrix(mesh, fes, boundary_rows)
    template = {
        "mesh": mesh,
        "boundary_types": boundary_types,
        "boundary_values": boundary_values,
        "fes": fes,
        "boundary_rows": boundary_rows,
        "indptr": indptr,
        "indices": indices,
        "row_order": row_order,
    }
    cache["assembly_template"] = template
    cache.setdefault("preconditioners", {})
    return template
