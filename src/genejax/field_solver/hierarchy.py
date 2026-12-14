"""Field-solver mesh hierarchy contracts and host builders."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from types import SimpleNamespace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FieldSolverStatic:
    """Static arrays consumed by matrix-free field solvers.

    The object mirrors the small part of the runtime static context needed by
    the field solvers while remaining independent from the main GeneJAX runtime.
    """

    field_solver_arrays: dict[str, Any]

    @cached_property
    def native_direct_solver(self):
        """Run-owned structural plan, prepared only for native direct solves."""
        from genejax.field_solver.stage.direct_banded import build_banded_solver

        arrays = self.field_solver_arrays
        return build_banded_solver(arrays["indices"], arrays["indptr"])


def as_namespace(static: FieldSolverStatic) -> SimpleNamespace:
    """Return a namespace with the historical ``field_solver_arrays`` attribute."""

    return SimpleNamespace(field_solver_arrays=static.field_solver_arrays)


def make_static_from_levels(
    levels: tuple[dict[str, Any], ...],
    array_api,
) -> FieldSolverStatic:
    """Build the solver static object from a JAX-typed hierarchy."""

    if not levels:
        raise ValueError("field solver hierarchy must contain at least one level")
    finest = levels[0]
    csr = _jaxify_csr_template(finest, array_api)
    return FieldSolverStatic(
        field_solver_arrays={
            "levels": levels,
            "n_levels": len(levels),
            "n_points": int(finest["n_points"]),
            "nnz": csr["nnz"],
            "spacing_f": finest["spacing"],
            "fes": finest["fes"],
            "inner0": finest["inner0"],
            "boundary0": finest["boundary0"],
            "boundary_rhs": array_api.zeros((int(finest["boundary0"].shape[0]),), dtype=array_api.float64),
            "ghost0": finest["ghost0"],
            "indptr": csr["indptr"],
            "indices": csr["indices"],
            "row_ids": csr["row_ids"],
            "inner_positions": csr["inner_positions"],
            "inner_order": csr["inner_order"],
            "boundary_positions": csr["boundary_positions"],
            "boundary_values": csr["boundary_values"],
            "ghost_positions": csr["ghost_positions"],
        }
    )


def jaxify_hierarchy(levels: tuple[dict[str, Any], ...], jnp) -> tuple[dict[str, Any], ...]:
    """Convert a host hierarchy to JAX arrays without changing structure."""

    out: list[dict[str, Any]] = []
    for level in levels:
        item: dict[str, Any] = {
            "level": int(level["level"]),
            "n_points": int(level["n_points"]),
            "n_boundary": int(level["n_boundary"]),
            "spacing": jnp.asarray(level["spacing"], dtype=jnp.float64),
            "cart_i": jnp.asarray(level["cart_i"], dtype=jnp.int32),
            "cart_j": jnp.asarray(level["cart_j"], dtype=jnp.int32),
            "pinfo": jnp.asarray(level["pinfo"], dtype=jnp.int32),
            "inner0": jnp.asarray(level["inner0"], dtype=jnp.int32),
            "fes": jnp.asarray(level["fes"], dtype=jnp.int32),
            "boundary0": jnp.asarray(level["boundary0"], dtype=jnp.int32),
            "ghost0": jnp.asarray(level["ghost0"], dtype=jnp.int32),
            "indptr": jnp.asarray(level["indptr"], dtype=jnp.int32),
            "indices": jnp.asarray(level["indices"], dtype=jnp.int32),
            "row_order": jnp.asarray(level["row_order"], dtype=jnp.int32),
            "boundary_nnz": jnp.asarray(level["boundary_nnz"], dtype=jnp.int32),
            "boundary_cols": jnp.asarray(level["boundary_cols"], dtype=jnp.int32),
            "boundary_values_dirichlet": jnp.asarray(level["boundary_values_dirichlet"], dtype=jnp.float64),
        }
        out.append(item)
    return tuple(out)


def field_equation_stencil_from_cells(
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    pinfo: np.ndarray,
) -> np.ndarray:
    """Return 1-based left/right/down/up/center stencils for inner points."""

    inner0 = np.flatnonzero(pinfo == 1).astype(np.int32)
    index_by_cell = {
        (int(i), int(j)): index + 1
        for index, (i, j) in enumerate(zip(cart_i, cart_j, strict=True))
    }
    fes = np.zeros((inner0.size, 5), dtype=np.int32)
    for row_index, point0 in enumerate(inner0):
        i = int(cart_i[point0])
        j = int(cart_j[point0])
        stencil = (
            index_by_cell.get((i - 1, j), 0),
            index_by_cell.get((i + 1, j), 0),
            index_by_cell.get((i, j - 1), 0),
            index_by_cell.get((i, j + 1), 0),
            int(point0) + 1,
        )
        if any(value == 0 for value in stencil):
            raise RuntimeError(f"incomplete field stencil at point {int(point0) + 1}: {stencil}")
        fes[row_index] = np.asarray(stencil, dtype=np.int32)
    return fes


def make_host_level(
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    pinfo: np.ndarray,
    *,
    spacing: float,
    level_index: int,
    index_neighbor: np.ndarray | None = None,
    inner_indices: np.ndarray | None = None,
    boundary_indices: np.ndarray | None = None,
    ghost_indices: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build one compressed field-solver hierarchy level on the host."""

    inner0 = _indices0(inner_indices, pinfo, 1)
    boundary0 = _indices0(boundary_indices, pinfo, 2)
    ghost0 = _indices0(ghost_indices, pinfo, 3)
    fes = (
        _field_equation_stencil_from_neighbors(index_neighbor, inner0)
        if index_neighbor is not None
        else field_equation_stencil_from_cells(cart_i, cart_j, pinfo)
    )
    boundary_rows = (
        _dirichlet_boundary_rows(index_neighbor, pinfo, boundary0)
        if index_neighbor is not None
        else _identity_boundary_rows(boundary0)
    )
    indptr, indices, row_order = _allocate_eq_matrix(
        int(cart_i.size),
        inner0 + 1,
        boundary0 + 1,
        ghost0 + 1,
        fes,
        boundary_rows,
    )
    return {
        "level": int(level_index) + 1,
        "n_points": int(cart_i.size),
        "n_boundary": int(boundary0.size),
        "spacing": np.asarray(float(spacing), dtype=np.float64),
        "cart_i": np.asarray(cart_i, dtype=np.int32),
        "cart_j": np.asarray(cart_j, dtype=np.int32),
        "pinfo": np.asarray(pinfo, dtype=np.int32),
        "inner0": inner0,
        "fes": fes,
        "boundary0": boundary0,
        "ghost0": ghost0,
        "indptr": indptr,
        "indices": indices,
        "row_order": row_order,
        "boundary_nnz": boundary_rows["nnz"],
        "boundary_cols": boundary_rows["cols"],
        "boundary_values_dirichlet": boundary_rows["values"],
    }


def _indices0(explicit: np.ndarray | None, pinfo: np.ndarray, marker: int) -> np.ndarray:
    if explicit is None:
        return np.flatnonzero(pinfo == marker).astype(np.int32)
    values = np.asarray(explicit, dtype=np.int32)
    if values.size == 0:
        return values.astype(np.int32)
    if int(values.min()) >= 1:
        return (values - 1).astype(np.int32)
    return values.astype(np.int32)


def _field_equation_stencil_from_neighbors(index_neighbor: np.ndarray, inner0: np.ndarray) -> np.ndarray:
    ineigh = np.asarray(index_neighbor, dtype=np.int32)
    sn = ineigh.shape[1] // 2
    rows = np.asarray(inner0, dtype=np.int32)
    fes = np.empty((rows.size, 5), dtype=np.int32)
    fes[:, 0] = ineigh[rows, sn, sn - 1]
    fes[:, 1] = ineigh[rows, sn, sn + 1]
    fes[:, 2] = ineigh[rows, sn - 1, sn]
    fes[:, 3] = ineigh[rows, sn + 1, sn]
    fes[:, 4] = rows + 1
    return fes


def _dirichlet_boundary_rows(index_neighbor: np.ndarray, pinfo: np.ndarray, boundary0: np.ndarray) -> dict[str, np.ndarray]:
    del index_neighbor, pinfo
    return _identity_boundary_rows(boundary0)


def _identity_boundary_rows(boundary0: np.ndarray) -> dict[str, np.ndarray]:
    cols = np.zeros((boundary0.size, 1), dtype=np.int32)
    cols[:, 0] = np.asarray(boundary0, dtype=np.int32) + 1
    return {
        "cols": cols,
        "nnz": np.ones(boundary0.size, dtype=np.int32),
        "values": np.ones((boundary0.size, 1), dtype=np.float64),
    }


def _allocate_eq_matrix(
    n_points: int,
    inner_indices1: np.ndarray,
    boundary_indices1: np.ndarray,
    ghost_indices1: np.ndarray,
    fes: np.ndarray,
    boundary_rows: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nnz_per_row = np.zeros(int(n_points), dtype=np.int32)
    nnz_per_row[np.asarray(inner_indices1, dtype=np.int32) - 1] = 5
    nnz_per_row[np.asarray(boundary_indices1, dtype=np.int32) - 1] = np.asarray(boundary_rows["nnz"], dtype=np.int32)
    nnz_per_row[np.asarray(ghost_indices1, dtype=np.int32) - 1] = 1
    indptr = np.zeros(int(n_points) + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(nnz_per_row)
    indices = np.zeros(int(indptr[-1]), dtype=np.int32)
    row_order = np.zeros(int(indptr[-1]), dtype=np.int32)
    for row_index, row1 in enumerate(np.asarray(inner_indices1, dtype=np.int32)):
        cols1 = np.asarray(fes[row_index], dtype=np.int32)
        order = np.argsort(cols1)
        indices[indptr[row1 - 1] : indptr[row1]] = cols1[order] - 1
        row_order[indptr[row1 - 1] : indptr[row1]] = order
    cols = np.asarray(boundary_rows["cols"], dtype=np.int32)
    nnz = np.asarray(boundary_rows["nnz"], dtype=np.int32)
    for row_index, row1 in enumerate(np.asarray(boundary_indices1, dtype=np.int32)):
        row_nnz = int(nnz[row_index])
        cols1 = cols[row_index, :row_nnz]
        order = np.argsort(cols1)
        indices[indptr[row1 - 1] : indptr[row1]] = cols1[order] - 1
        row_order[indptr[row1 - 1] : indptr[row1]] = order
    for row1 in np.asarray(ghost_indices1, dtype=np.int32):
        indices[indptr[row1 - 1]] = int(row1) - 1
    return indptr, indices, row_order


def _jaxify_csr_template(level: dict[str, Any], array_api) -> dict[str, Any]:
    indptr = np.asarray(level["indptr"], dtype=np.int32)
    indices = np.asarray(level["indices"], dtype=np.int32)
    row_order = np.asarray(level["row_order"], dtype=np.int32)
    inner0 = np.asarray(level["inner0"], dtype=np.int32)
    boundary0 = np.asarray(level["boundary0"], dtype=np.int32)
    ghost0 = np.asarray(level["ghost0"], dtype=np.int32)
    inner_positions = indptr[inner0, None] + np.arange(5, dtype=np.int32)[None, :]
    inner_order = row_order[inner_positions]
    boundary_nnz = np.asarray(level["boundary_nnz"], dtype=np.int32)
    max_boundary_nnz = int(np.asarray(level["boundary_cols"]).shape[1])
    boundary_offsets = np.arange(max_boundary_nnz, dtype=np.int32)[None, :]
    boundary_positions = indptr[boundary0, None] + boundary_offsets
    boundary_mask = boundary_offsets < boundary_nnz[:, None]
    boundary_order = np.zeros_like(boundary_positions, dtype=np.int32)
    boundary_order[boundary_mask] = row_order[boundary_positions[boundary_mask]]
    boundary_values = np.take_along_axis(
        np.asarray(level["boundary_values_dirichlet"], dtype=np.float64),
        boundary_order,
        axis=1,
    )
    row_ids = np.repeat(np.arange(int(level["n_points"]), dtype=np.int32), np.diff(indptr))
    return {
        "nnz": int(indptr[-1]),
        "indptr": array_api.asarray(indptr, dtype=array_api.int32),
        "indices": array_api.asarray(indices, dtype=array_api.int32),
        "row_ids": array_api.asarray(row_ids, dtype=array_api.int32),
        "inner_positions": array_api.asarray(inner_positions, dtype=array_api.int32),
        "inner_order": array_api.asarray(inner_order, dtype=array_api.int32),
        "boundary_positions": array_api.asarray(boundary_positions[boundary_mask], dtype=array_api.int32),
        "boundary_values": array_api.asarray(boundary_values[boundary_mask], dtype=array_api.float64),
        "ghost_positions": array_api.asarray(indptr[ghost0], dtype=array_api.int32),
    }
