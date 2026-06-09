"""Field-solver mesh hierarchy contracts and host builders."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FieldSolverStatic:
    """Static arrays consumed by matrix-free field solvers.

    The object mirrors the small part of the runtime static context needed by
    GMG while remaining independent from the main GeneJAX runtime.
    """

    field_solver_arrays: dict[str, Any]


def as_namespace(static: FieldSolverStatic) -> SimpleNamespace:
    """Return a namespace with the historical ``field_solver_arrays`` attribute."""

    return SimpleNamespace(field_solver_arrays=static.field_solver_arrays)


def make_static_from_levels(
    levels: tuple[dict[str, Any], ...],
    array_api,
    *,
    presweeps: int = 2,
    postsweeps: int = 2,
    coarsest_sweeps: int = 10,
) -> FieldSolverStatic:
    """Build the solver static object from a JAX-typed hierarchy."""

    if not levels:
        raise ValueError("field solver hierarchy must contain at least one level")
    finest = levels[0]
    return FieldSolverStatic(
        field_solver_arrays={
            "gmg_hierarchy": levels,
            "gmg_n_levels": len(levels),
            "gmg_presweeps": int(presweeps),
            "gmg_postsweeps": int(postsweeps),
            "gmg_coarsest_sweeps": int(coarsest_sweeps),
            "n_points": int(finest["n_points"]),
            "spacing_f": finest["spacing"],
            "fes": finest["fes"],
            "inner0": finest["inner0"],
            "boundary0": finest["boundary0"],
            "boundary_rhs": array_api.zeros((int(finest["boundary0"].shape[0]),), dtype=array_api.float64),
            "ghost0": finest["ghost0"],
            "indices": array_api.asarray([], dtype=array_api.int32),
            "ghost_positions": array_api.asarray([], dtype=array_api.int32),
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
            "boundary_types": jnp.asarray(level["boundary_types"], dtype=jnp.int32),
            "boundary_upstream0": jnp.asarray(level["boundary_upstream0"], dtype=jnp.int32),
            "boundary_upstream1": jnp.asarray(level["boundary_upstream1"], dtype=jnp.int32),
            "boundary_has_upstream1": jnp.asarray(level["boundary_has_upstream1"], dtype=bool),
        }
        if "fine_to_coarse" in level:
            item["fine_to_coarse"] = jnp.asarray(level["fine_to_coarse"], dtype=jnp.int32)
            item["restriction_weights"] = jnp.asarray(level["restriction_weights"], dtype=jnp.float64)
            item["inner_restriction_fine0"] = jnp.asarray(level["inner_restriction_fine0"], dtype=jnp.int32)
            item["inner_restriction_coarse0"] = jnp.asarray(level["inner_restriction_coarse0"], dtype=jnp.int32)
            item["inner_restriction_weights"] = jnp.asarray(level["inner_restriction_weights"], dtype=jnp.float64)
            item["coarse_n_points"] = int(level["coarse_n_points"])
        for csr_name in ("restriction", "restriction_inner", "prolongation"):
            if csr_name in level:
                csr = level[csr_name]
                item[csr_name] = {
                    "indptr": jnp.asarray(csr["indptr"], dtype=jnp.int32),
                    "indices": jnp.asarray(csr["indices"], dtype=jnp.int32),
                    "values": jnp.asarray(csr["values"], dtype=jnp.float64),
                    "row_ids": jnp.asarray(csr["row_ids"], dtype=jnp.int32),
                    "n_rows": int(csr["n_rows"]),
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
) -> dict[str, Any]:
    """Build one compressed field-solver hierarchy level on the host."""

    inner0 = np.flatnonzero(pinfo == 1).astype(np.int32)
    boundary0 = np.flatnonzero(pinfo == 2).astype(np.int32)
    return {
        "level": int(level_index) + 1,
        "n_points": int(cart_i.size),
        "n_boundary": int(boundary0.size),
        "spacing": np.asarray(float(spacing), dtype=np.float64),
        "cart_i": np.asarray(cart_i, dtype=np.int32),
        "cart_j": np.asarray(cart_j, dtype=np.int32),
        "pinfo": np.asarray(pinfo, dtype=np.int32),
        "inner0": inner0,
        "fes": field_equation_stencil_from_cells(cart_i, cart_j, pinfo),
        "boundary0": boundary0,
        "ghost0": np.asarray([], dtype=np.int32),
        "boundary_types": np.zeros((boundary0.size,), dtype=np.int32),
        "boundary_upstream0": np.zeros((boundary0.size,), dtype=np.int32),
        "boundary_upstream1": np.zeros((boundary0.size,), dtype=np.int32),
        "boundary_has_upstream1": np.zeros((boundary0.size,), dtype=bool),
    }


def coarsen_cut_cell_geometry(
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    pinfo: np.ndarray,
) -> dict[str, np.ndarray]:
    """Coarsen compressed cut-cell geometry by grouping 2x2 fine cells."""

    coarse_i = np.floor_divide(cart_i - int(cart_i.min()), 2).astype(np.int32)
    coarse_j = np.floor_divide(cart_j - int(cart_j.min()), 2).astype(np.int32)
    cells = np.stack([coarse_i, coarse_j], axis=1)
    unique_cells, fine_to_coarse = np.unique(cells, axis=0, return_inverse=True)
    has_boundary = np.bincount(fine_to_coarse, weights=(pinfo == 2), minlength=unique_cells.shape[0]) > 0
    has_inner = np.bincount(fine_to_coarse, weights=(pinfo == 1), minlength=unique_cells.shape[0]) > 0
    coarse_pinfo = np.where(has_boundary, 2, np.where(has_inner, 1, 2)).astype(np.int32)
    return {
        "fine_to_coarse": fine_to_coarse.astype(np.int32),
        "coarse_cart_i": (unique_cells[:, 0] + 1).astype(np.int32),
        "coarse_cart_j": (unique_cells[:, 1] + 1).astype(np.int32),
        "coarse_pinfo": coarse_pinfo,
    }


def attach_inner_restriction(
    fine: dict[str, Any],
    coarse_pinfo: np.ndarray,
    fine_to_coarse: np.ndarray,
) -> None:
    """Attach inner-only full-weighting restriction arrays to a fine level."""

    fine_pinfo = np.asarray(fine["pinfo"], dtype=np.int32)
    fine_inner0 = np.flatnonzero(fine_pinfo == 1).astype(np.int32)
    fine_inner_rank = np.full((int(fine["n_points"]),), -1, dtype=np.int32)
    fine_inner_rank[fine_inner0] = np.arange(fine_inner0.size, dtype=np.int32)
    coarse_inner0 = np.flatnonzero(coarse_pinfo == 1).astype(np.int32)
    coarse_inner_rank = np.full((coarse_pinfo.size,), -1, dtype=np.int32)
    coarse_inner_rank[coarse_inner0] = np.arange(coarse_inner0.size, dtype=np.int32)
    mapped = fine_to_coarse[fine_inner0]
    keep = coarse_inner_rank[mapped] >= 0
    counts = np.bincount(mapped[keep], minlength=coarse_pinfo.size).astype(np.float64)
    fine["inner_restriction_fine0"] = fine_inner_rank[fine_inner0[keep]].astype(np.int32)
    fine["inner_restriction_coarse0"] = coarse_inner_rank[mapped[keep]].astype(np.int32)
    fine["inner_restriction_weights"] = (1.0 / counts[mapped[keep]]).astype(np.float64)
