"""paccx-style CSR field-equation assembler.

Direct Python translation of:
  * ``parallax/paccx/src/data_structures/mesh_cart/abstract_mesh_cart.hxx``
    (``normal_to_boundary``, ``find_points_upstream_normal``)
  * ``parallax/paccx/src/data_structures/mesh_cart/mesh_cart_cpu.cxx``
    (``compute_field_equation_stencil``, ``compute_bnd_matrix_rows``)
  * ``parallax/paccx/src/data_structures/field_eq/allocate_eq_matrix.cxx``
  * ``parallax/paccx/src/data_structures/field_eq/build_field_eq_cpu.cxx``
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

PINFO_INNER = 1
PINFO_BOUNDARY = 2
PINFO_GHOST = 3

BND_TYPE_DIRICHLET_ZERO = 1
BND_TYPE_NEUMANN = 2
BND_TYPE_DIRICHLET_IMMERSED = 3


@dataclass
class PaccxSystem:
    A: sparse.csr_matrix
    b: np.ndarray
    fes: np.ndarray            # (n_inner, 5) field-equation stencil (1-based cols)
    bnd_cols: np.ndarray       # (n_boundary, 3) boundary-row cols (1-based)
    bnd_nz: np.ndarray         # (n_boundary,)   #nz per boundary row
    bnd_dist: np.ndarray       # (n_boundary,)   physical upstream distance
    bnd_nbx: np.ndarray        # (n_boundary,)   discrete normal x-component
    bnd_nby: np.ndarray        # (n_boundary,)   discrete normal y-component
    bnd_type: np.ndarray       # (n_boundary,)   per-row applied boundary type


def _disc_value(pinfo: np.ndarray, lngb: int) -> int:
    """Encode neighbour kind for the discrete-normal stencil.

    Inner -> 2, boundary -> 1, ghost or out-of-grid -> 0
    (mirrors abstract_mesh_cart.hxx ``normal_to_boundary``).
    """
    if lngb == 0:
        return 0
    pi = int(pinfo[lngb - 1])
    if pi == PINFO_INNER:
        return 2
    if pi == PINFO_BOUNDARY:
        return 1
    return 0  # ghost


def normal_to_boundary(
    index_neighbor: np.ndarray,
    pinfo: np.ndarray,
    size_neighbor: int,
    ind: int,
) -> tuple[int, int]:
    """Discrete inward normal direction (nbx, nby) for boundary point `ind` (1-based).

    nbx, nby in {-2,-1,0,1,2}.  Mirrors abstract_mesh_cart.hxx::normal_to_boundary.
    """
    sn = size_neighbor
    row = ind - 1
    disc = np.zeros((3, 3), dtype=np.int32)  # disc[ish+1, jsh+1]
    for jsh in (-1, 0, 1):
        for ish in (-1, 0, 1):
            lngb = int(index_neighbor[row, jsh + sn, ish + sn])
            disc[ish + 1, jsh + 1] = _disc_value(pinfo, lngb)
    nbx = int(disc[2, 1] - disc[0, 1])  # +x minus -x
    nby = int(disc[1, 2] - disc[1, 0])  # +y minus -y
    return nbx, nby


def find_points_upstream_normal(
    index_neighbor: np.ndarray,
    size_neighbor: int,
    p: int,
    nbx: int,
    nby: int,
) -> tuple[int, int, float]:
    """Find 1 or 2 upstream grid neighbours along the discrete normal direction.

    Returns (ind_b1, ind_b2, dist_discrete).  ind_b2 == 0 if a single upstream
    point is used.  Distance is in mesh-spacing units (multiply by spacing_c
    for physical distance).  Mirrors abstract_mesh_cart.hxx::find_points_upstream_normal.
    """
    sn = size_neighbor
    row = p - 1

    def neigh(i, j):
        return int(index_neighbor[row, j + sn, i + sn])

    abs_nbx, abs_nby = abs(nbx), abs(nby)
    ind_b1 = 0
    ind_b2 = 0
    dist_discrete = float("nan")

    if abs_nbx == 0:
        if abs_nby == 2:
            ind_b1 = neigh(0, nby // 2)
            dist_discrete = 1.0
    elif abs_nbx == 1:
        if abs_nby == 1:
            ind_b1 = neigh(nbx, nby)
            dist_discrete = float(np.sqrt(2.0))
        elif abs_nby == 2:
            ind_b1 = neigh(0, nby // 2)
            ind_b2 = neigh(nbx, nby // 2)
            dist_discrete = float(np.sqrt(1.25))
    elif abs_nbx == 2:
        if abs_nby == 0:
            ind_b1 = neigh(nbx // 2, 0)
            dist_discrete = 1.0
        elif abs_nby == 1:
            ind_b1 = neigh(nbx // 2, 0)
            ind_b2 = neigh(nbx // 2, nby)
            dist_discrete = float(np.sqrt(1.25))
        elif abs_nby == 2:
            ind_b1 = neigh(nbx // 2, nby // 2)
            dist_discrete = float(np.sqrt(2.0))
    return ind_b1, ind_b2, dist_discrete


def compute_field_equation_stencil(mesh) -> np.ndarray:
    """5-point cross stencil per inner point: (left, right, bottom, top, centre).

    Returns ``(n_inner, 5)`` int array of 1-based global indices.  Mirrors
    mesh_cart_cpu.cxx::compute_field_equation_stencil.
    """
    inner_indices = np.asarray(mesh.inner_indices, dtype=np.int32)
    sn = int(mesh.size_neighbor)
    ineigh = np.asarray(mesh.index_neighbor, dtype=np.int32)
    rows = inner_indices - 1
    fes = np.empty((inner_indices.size, 5), dtype=np.int32)
    fes[:, 0] = ineigh[rows, sn,     sn - 1]  # left  (-1, 0)
    fes[:, 1] = ineigh[rows, sn,     sn + 1]  # right (+1, 0)
    fes[:, 2] = ineigh[rows, sn - 1, sn]      # bottom (0,-1)
    fes[:, 3] = ineigh[rows, sn + 1, sn]      # top    (0,+1)
    fes[:, 4] = inner_indices                  # centre
    return fes


def compute_bnd_matrix_rows(
    mesh,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-boundary-row stencil columns and Dirichlet/Neumann row values.

    Mirrors mesh_cart_cpu.cxx::compute_bnd_matrix_rows.

    Returns
    -------
    bnd_cols       : (n_boundary, 3) int  — 1-based column indices, 0 if unused
    bnd_nz         : (n_boundary,)   int  — number of nonzeros per row (2 or 3)
    bnd_dist       : (n_boundary,)   float — physical upstream distance
    bnd_nbx        : (n_boundary,)   int   — discrete normal x-component
    bnd_nby        : (n_boundary,)   int   — discrete normal y-component
    vals_neumann   : (n_boundary, 3) float — Neumann row values
    vals_dirichlet : (n_boundary, 3) float — grid-point Dirichlet row values
    vals_immersed  : (n_boundary, 3) float — first-order ghost-cell Dirichlet rows
    """
    bnd_indices = np.asarray(mesh.boundary_indices, dtype=np.int32)
    n_bnd = bnd_indices.size
    spacing = float(mesh.spacing_c)

    max_bnd_row_nnz = 3
    bnd_cols = np.zeros((n_bnd, max_bnd_row_nnz), dtype=np.int32)
    bnd_nz = np.zeros(n_bnd, dtype=np.int32)
    bnd_dist = np.zeros(n_bnd, dtype=np.float64)
    bnd_nbx = np.zeros(n_bnd, dtype=np.int32)
    bnd_nby = np.zeros(n_bnd, dtype=np.int32)
    vals_neumann = np.zeros((n_bnd, max_bnd_row_nnz), dtype=np.float64)
    vals_dirichlet = np.zeros((n_bnd, max_bnd_row_nnz), dtype=np.float64)
    vals_immersed = np.zeros((n_bnd, max_bnd_row_nnz), dtype=np.float64)
    alpha_by_boundary = getattr(mesh, "immersed_dirichlet_alpha_by_boundary", None)
    if alpha_by_boundary is None:
        alpha_by_boundary = np.full(
            n_bnd,
            float(getattr(mesh, "metadata", {}).get("immersed_dirichlet_alpha", 0.5)),
            dtype=np.float64,
        )
    else:
        alpha_by_boundary = np.asarray(alpha_by_boundary, dtype=np.float64)
        if alpha_by_boundary.shape != (n_bnd,):
            raise ValueError(
                "immersed_dirichlet_alpha_by_boundary must have shape "
                f"({n_bnd},), got {alpha_by_boundary.shape}"
            )
    if np.any(alpha_by_boundary < 0.0):
        raise ValueError("immersed Dirichlet alpha values must be non-negative")
    distance_by_boundary = getattr(mesh, "immersed_boundary_distance_by_boundary", None)
    if distance_by_boundary is not None:
        distance_by_boundary = np.asarray(distance_by_boundary, dtype=np.float64)
        if distance_by_boundary.shape != (n_bnd,):
            raise ValueError(
                "immersed_boundary_distance_by_boundary must have shape "
                f"({n_bnd},), got {distance_by_boundary.shape}"
            )

    for kb in range(n_bnd):
        ind = int(bnd_indices[kb])
        nbx, nby = normal_to_boundary(
            mesh.index_neighbor, mesh.pinfo, mesh.size_neighbor, ind
        )
        ind_b1, ind_b2, d = find_points_upstream_normal(
            mesh.index_neighbor, mesh.size_neighbor, ind, nbx, nby
        )
        if not np.isfinite(d):
            raise RuntimeError(
                f"normal-direction problem at bnd point {ind}: "
                f"nbx={nbx}, nby={nby}"
            )
        d_phys = d * spacing
        bnd_nbx[kb] = nbx
        bnd_nby[kb] = nby
        bnd_dist[kb] = d_phys

        bnd_cols[kb, 0] = ind
        vals_neumann[kb, 0] = -1.0 / d_phys

        if ind_b1 != 0 and ind_b2 == 0:
            bnd_nz[kb] = 2
            bnd_cols[kb, 1] = ind_b1
            vals_neumann[kb, 1] = 1.0 / d_phys
        elif ind_b1 != 0 and ind_b2 != 0:
            bnd_nz[kb] = 3
            bnd_cols[kb, 1] = ind_b1
            bnd_cols[kb, 2] = ind_b2
            vals_neumann[kb, 1] = 0.5 / d_phys
            vals_neumann[kb, 2] = 0.5 / d_phys
        else:
            raise RuntimeError(
                f"upstream points not found at bnd point {ind}: "
                f"nbx={nbx}, nby={nby}, b1={ind_b1}, b2={ind_b2}"
            )

        for ii in range(max_bnd_row_nnz):
            vals_dirichlet[kb, ii] = 1.0 if bnd_cols[kb, ii] == ind else 0.0
        if distance_by_boundary is not None and np.isfinite(distance_by_boundary[kb]):
            alpha = float(distance_by_boundary[kb]) / d_phys
        else:
            alpha = float(alpha_by_boundary[kb])
        vals_immersed[kb, 0] = 1.0 + alpha
        if ind_b2 == 0:
            vals_immersed[kb, 1] = -alpha
        else:
            vals_immersed[kb, 1] = -0.5 * alpha
            vals_immersed[kb, 2] = -0.5 * alpha

    return (
        bnd_cols,
        bnd_nz,
        bnd_dist,
        bnd_nbx,
        bnd_nby,
        vals_neumann,
        vals_dirichlet,
        vals_immersed,
    )


def allocate_eq_matrix(
    mesh,
    fes: np.ndarray,
    bnd_cols: np.ndarray,
    bnd_nz: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR (indptr, indices) and a per-row column ordering.

    Mirrors allocate_eq_matrix.cxx.

    Returns
    -------
    indptr      : (n_points+1,) int32
    indices     : (nnz,)        int32 — 0-based column indices (scipy convention)
    row_order   : (nnz,)        int32 — stencil-position index of each entry,
                                        used later to fill values from
                                        per-row temporary arrays
    """
    n_points = int(mesh.cart_i.size)
    inner_indices = np.asarray(mesh.inner_indices, dtype=np.int32)
    boundary_indices = np.asarray(mesh.boundary_indices, dtype=np.int32)
    ghost_indices = np.asarray(mesh.ghost_indices, dtype=np.int32)

    nnz_per_row = np.zeros(n_points, dtype=np.int32)
    nnz_per_row[inner_indices - 1] = 5
    nnz_per_row[boundary_indices - 1] = bnd_nz
    nnz_per_row[ghost_indices - 1] = 1

    indptr = np.zeros(n_points + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(nnz_per_row)
    nnz = int(indptr[-1])

    indices = np.zeros(nnz, dtype=np.int32)
    row_order = np.zeros(nnz, dtype=np.int32)

    # Inner rows
    for ki in range(inner_indices.size):
        row = int(inner_indices[ki])
        cols1b = fes[ki].astype(np.int32)
        order = np.argsort(cols1b)
        indices[indptr[row - 1]:indptr[row]] = cols1b[order] - 1
        row_order[indptr[row - 1]:indptr[row]] = order

    # Boundary rows
    for kb in range(boundary_indices.size):
        row = int(boundary_indices[kb])
        nz = int(bnd_nz[kb])
        cols1b = bnd_cols[kb, :nz].astype(np.int32)
        order = np.argsort(cols1b)
        indices[indptr[row - 1]:indptr[row]] = cols1b[order] - 1
        row_order[indptr[row - 1]:indptr[row]] = order

    # Ghost rows
    for kg in range(ghost_indices.size):
        row = int(ghost_indices[kg])
        indices[indptr[row - 1]] = row - 1
        row_order[indptr[row - 1]] = 0

    return indptr, indices, row_order


def _fill_inner_values(
    val: np.ndarray,
    indptr: np.ndarray,
    row_order: np.ndarray,
    mesh,
    fes: np.ndarray,
    co: np.ndarray | None,
    xi: np.ndarray | None,
    lambda_: np.ndarray | None,
    spacing_f: float,
) -> None:
    """Fill inner CSR rows.  Mirrors build_field_eq_cpu.cxx::build_inner_points_cpu."""
    inner_indices = np.asarray(mesh.inner_indices, dtype=np.int32)
    two_h2_inv = 1.0 / (2.0 * spacing_f * spacing_f)

    for ki in range(inner_indices.size):
        row = int(inner_indices[ki])
        if co is not None:
            c0 = co[fes[ki, 0] - 1] + co[fes[ki, 4] - 1]
            c1 = co[fes[ki, 1] - 1] + co[fes[ki, 4] - 1]
            c2 = co[fes[ki, 2] - 1] + co[fes[ki, 4] - 1]
            c3 = co[fes[ki, 3] - 1] + co[fes[ki, 4] - 1]
        else:
            c0 = c1 = c2 = c3 = 2.0
        c4 = -(c0 + c1 + c2 + c3)
        xiv = (1.0 if xi is None else xi[ki]) * two_h2_inv
        lambdav = 1.0 if lambda_ is None else lambda_[ki]
        stencil_values = np.array(
            [
                -xiv * c0,
                -xiv * c1,
                -xiv * c2,
                -xiv * c3,
                -xiv * c4 + lambdav,
            ],
            dtype=np.float64,
        )
        seg = slice(int(indptr[row - 1]), int(indptr[row]))
        order = row_order[seg]
        val[seg] = stencil_values[order]


def _fill_boundary_values(
    val: np.ndarray,
    indptr: np.ndarray,
    row_order: np.ndarray,
    mesh,
    bnd_nz: np.ndarray,
    vals_neumann: np.ndarray,
    vals_dirichlet: np.ndarray,
    vals_immersed: np.ndarray,
    bnd_type: np.ndarray,
) -> None:
    """Fill boundary CSR rows. Mirrors build_field_eq_cpu.cxx::build_boundary_points_cpu."""
    boundary_indices = np.asarray(mesh.boundary_indices, dtype=np.int32)
    for kb in range(boundary_indices.size):
        row = int(boundary_indices[kb])
        nz = int(bnd_nz[kb])
        bt = int(bnd_type[kb])
        if bt == BND_TYPE_DIRICHLET_ZERO:
            row_vals = vals_dirichlet[kb, :nz]
        elif bt == BND_TYPE_DIRICHLET_IMMERSED:
            row_vals = vals_immersed[kb, :nz]
        elif bt == BND_TYPE_NEUMANN:
            row_vals = vals_neumann[kb, :nz]
        else:
            raise ValueError(f"Unsupported boundary type {bt} at row {row}")
        seg = slice(int(indptr[row - 1]), int(indptr[row]))
        order = row_order[seg]
        val[seg] = row_vals[order]


def _fill_ghost_values(
    val: np.ndarray,
    indptr: np.ndarray,
    mesh,
) -> None:
    """Fill ghost CSR rows: identity. Mirrors build_field_eq_cpu.cxx::build_ghost_points_cpu."""
    for kg in range(mesh.ghost_indices.size):
        row = int(mesh.ghost_indices[kg])
        val[int(indptr[row - 1])] = 1.0


def build_paccx_system(
    mesh,
    *,
    co: np.ndarray | None = None,
    xi: np.ndarray | None = None,
    lambda_: np.ndarray | None = None,
    source: np.ndarray,
    bnd_type_per_row: np.ndarray,
    bnd_value_per_row: np.ndarray,
) -> PaccxSystem:
    """Assemble paccx-style CSR system :math:`A u = b`.

    Parameters
    ----------
    mesh
        Mesh object with the same interface as :class:`schrodinger.mesh.MeshLevel`
        (``cart_i``, ``cart_j``, ``inner_indices``, ``boundary_indices``,
        ``ghost_indices``, ``index_neighbor``, ``size_neighbor``, ``pinfo``,
        ``spacing_f``, ``spacing_c``).
    co, xi, lambda_
        Field-equation coefficients (paccx convention):
            * ``co``: (n_points,) or None (default 1).
            * ``xi``: (n_inner,)  or None (default 1).
            * ``lambda_``: (n_inner,) or None (default 1).
    source
        Right-hand side at inner points (length n_points; only inner entries
        are read).
    bnd_type_per_row
        Per-boundary-row applied type (BND_TYPE_DIRICHLET_ZERO,
        BND_TYPE_DIRICHLET_IMMERSED, or BND_TYPE_NEUMANN).
        Length = n_boundary.  Different rows may have different types.
    bnd_value_per_row
        Per-boundary-row right-hand-side value:
            * Dirichlet: target value.
              For immersed Dirichlet, ``bval`` is applied at the extrapolated
              true boundary outside the boundary grid point.
            * Neumann:   directional derivative along the discrete inward
              normal (``(u_upstream - u_p)/d_upstream = bval``).
        Length = n_boundary.
    """
    fes = compute_field_equation_stencil(mesh)
    bnd_cols, bnd_nz, bnd_dist, bnd_nbx, bnd_nby, vals_n, vals_d, vals_i = (
        compute_bnd_matrix_rows(mesh)
    )
    indptr, indices, row_order = allocate_eq_matrix(mesh, fes, bnd_cols, bnd_nz)

    n_points = int(mesh.cart_i.size)
    val = np.zeros(int(indptr[-1]), dtype=np.float64)
    _fill_inner_values(
        val, indptr, row_order, mesh, fes, co, xi, lambda_, float(mesh.spacing_f)
    )
    _fill_boundary_values(
        val,
        indptr,
        row_order,
        mesh,
        bnd_nz,
        vals_n,
        vals_d,
        vals_i,
        np.asarray(bnd_type_per_row, dtype=np.int32),
    )
    _fill_ghost_values(val, indptr, mesh)

    A = sparse.csr_matrix(
        (val, indices, indptr),
        shape=(n_points, n_points),
        copy=False,
    )

    b = np.zeros(n_points, dtype=np.float64)
    b[mesh.inner_indices - 1] = np.asarray(source, dtype=np.float64)[
        mesh.inner_indices - 1
    ]
    b[mesh.boundary_indices - 1] = np.asarray(bnd_value_per_row, dtype=np.float64)
    # ghost rhs = 0 (already zero-initialised)

    return PaccxSystem(
        A=A,
        b=b,
        fes=fes,
        bnd_cols=bnd_cols,
        bnd_nz=bnd_nz,
        bnd_dist=bnd_dist,
        bnd_nbx=bnd_nbx,
        bnd_nby=bnd_nby,
        bnd_type=np.asarray(bnd_type_per_row, dtype=np.int32),
    )
