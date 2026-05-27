"""CSR field-equation assembler for the refactored solver stack."""
from __future__ import annotations

import numpy as np
from scipy import sparse

from .types import BoundaryRowData, CsrLinearSystem, FieldEquationMesh

PINFO_INNER = 1
PINFO_BOUNDARY = 2
PINFO_GHOST = 3

BND_TYPE_DIRICHLET_ZERO = 1
BND_TYPE_NEUMANN = 2
BND_TYPE_DIRICHLET_IMMERSED = 3


def _disc_value(pinfo: np.ndarray, lngb: int) -> int:
    """Encode neighbour kind for the discrete-normal stencil."""
    if lngb == 0:
        return 0
    pi = int(pinfo[lngb - 1])
    if pi == PINFO_INNER:
        return 2
    if pi == PINFO_BOUNDARY:
        return 1
    return 0


def normal_to_boundary(
    index_neighbor: np.ndarray,
    pinfo: np.ndarray,
    size_neighbor: int,
    ind: int,
) -> tuple[int, int]:
    """Discrete inward normal direction for one boundary point."""
    sn = size_neighbor
    row = ind - 1
    disc = np.zeros((3, 3), dtype=np.int32)
    for jsh in (-1, 0, 1):
        for ish in (-1, 0, 1):
            lngb = int(index_neighbor[row, jsh + sn, ish + sn])
            disc[ish + 1, jsh + 1] = _disc_value(pinfo, lngb)
    nbx = int(disc[2, 1] - disc[0, 1])
    nby = int(disc[1, 2] - disc[1, 0])
    return nbx, nby


def find_points_upstream_normal(
    index_neighbor: np.ndarray,
    size_neighbor: int,
    p: int,
    nbx: int,
    nby: int,
) -> tuple[int, int, float]:
    """Find one or two upstream neighbours along the discrete normal."""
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


def compute_field_equation_stencil(mesh: FieldEquationMesh) -> np.ndarray:
    """5-point cross stencil per inner point."""
    inner_indices = np.asarray(mesh.inner_indices, dtype=np.int32)
    sn = int(mesh.size_neighbor)
    ineigh = np.asarray(mesh.index_neighbor, dtype=np.int32)
    rows = inner_indices - 1
    fes = np.empty((inner_indices.size, 5), dtype=np.int32)
    fes[:, 0] = ineigh[rows, sn, sn - 1]
    fes[:, 1] = ineigh[rows, sn, sn + 1]
    fes[:, 2] = ineigh[rows, sn - 1, sn]
    fes[:, 3] = ineigh[rows, sn + 1, sn]
    fes[:, 4] = inner_indices
    return fes


def compute_boundary_row_data(
    mesh: FieldEquationMesh,
    *,
    immersed_dirichlet_alpha: float = 0.5,
) -> BoundaryRowData:
    """Per-boundary-row stencil columns and coefficient templates."""
    bnd_indices = np.asarray(mesh.boundary_indices, dtype=np.int32)
    n_bnd = bnd_indices.size
    spacing = float(mesh.spacing_c)
    alpha = float(immersed_dirichlet_alpha)
    if alpha < 0.0:
        raise ValueError("immersed Dirichlet alpha must be non-negative")

    max_bnd_row_nnz = 3
    bnd_cols = np.zeros((n_bnd, max_bnd_row_nnz), dtype=np.int32)
    bnd_nz = np.zeros(n_bnd, dtype=np.int32)
    bnd_dist = np.zeros(n_bnd, dtype=np.float64)
    bnd_nbx = np.zeros(n_bnd, dtype=np.int32)
    bnd_nby = np.zeros(n_bnd, dtype=np.int32)
    vals_neumann = np.zeros((n_bnd, max_bnd_row_nnz), dtype=np.float64)
    vals_dirichlet = np.zeros((n_bnd, max_bnd_row_nnz), dtype=np.float64)
    vals_immersed = np.zeros((n_bnd, max_bnd_row_nnz), dtype=np.float64)

    for kb in range(n_bnd):
        ind = int(bnd_indices[kb])
        nbx, nby = normal_to_boundary(mesh.index_neighbor, mesh.pinfo, mesh.size_neighbor, ind)
        ind_b1, ind_b2, d = find_points_upstream_normal(
            mesh.index_neighbor,
            mesh.size_neighbor,
            ind,
            nbx,
            nby,
        )
        if not np.isfinite(d):
            raise RuntimeError(
                f"normal-direction problem at bnd point {ind}: nbx={nbx}, nby={nby}"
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
        vals_immersed[kb, 0] = 1.0 + alpha
        if ind_b2 == 0:
            vals_immersed[kb, 1] = -alpha
        else:
            vals_immersed[kb, 1] = -0.5 * alpha
            vals_immersed[kb, 2] = -0.5 * alpha

    return BoundaryRowData(
        cols=bnd_cols,
        nnz=bnd_nz,
        dist=bnd_dist,
        nbx=bnd_nbx,
        nby=bnd_nby,
        vals_neumann=vals_neumann,
        vals_dirichlet=vals_dirichlet,
        vals_immersed=vals_immersed,
    )


def allocate_eq_matrix(
    mesh: FieldEquationMesh,
    fes: np.ndarray,
    boundary_rows: BoundaryRowData,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build CSR ``(indptr, indices)`` and a per-row column ordering."""
    n_points = int(mesh.cart_i.size)
    inner_indices = np.asarray(mesh.inner_indices, dtype=np.int32)
    boundary_indices = np.asarray(mesh.boundary_indices, dtype=np.int32)
    ghost_indices = np.asarray(mesh.ghost_indices, dtype=np.int32)

    nnz_per_row = np.zeros(n_points, dtype=np.int32)
    nnz_per_row[inner_indices - 1] = 5
    nnz_per_row[boundary_indices - 1] = boundary_rows.nnz
    nnz_per_row[ghost_indices - 1] = 1

    indptr = np.zeros(n_points + 1, dtype=np.int32)
    indptr[1:] = np.cumsum(nnz_per_row)
    nnz = int(indptr[-1])

    indices = np.zeros(nnz, dtype=np.int32)
    row_order = np.zeros(nnz, dtype=np.int32)

    for ki in range(inner_indices.size):
        row = int(inner_indices[ki])
        cols1b = fes[ki].astype(np.int32)
        order = np.argsort(cols1b)
        indices[indptr[row - 1] : indptr[row]] = cols1b[order] - 1
        row_order[indptr[row - 1] : indptr[row]] = order

    for kb in range(boundary_indices.size):
        row = int(boundary_indices[kb])
        nz = int(boundary_rows.nnz[kb])
        cols1b = boundary_rows.cols[kb, :nz].astype(np.int32)
        order = np.argsort(cols1b)
        indices[indptr[row - 1] : indptr[row]] = cols1b[order] - 1
        row_order[indptr[row - 1] : indptr[row]] = order

    for kg in range(ghost_indices.size):
        row = int(ghost_indices[kg])
        indices[indptr[row - 1]] = row - 1
        row_order[indptr[row - 1]] = 0

    return indptr, indices, row_order


def _fill_inner_values(
    val: np.ndarray,
    indptr: np.ndarray,
    row_order: np.ndarray,
    mesh: FieldEquationMesh,
    fes: np.ndarray,
    co: np.ndarray | None,
    xi: np.ndarray | None,
    lambda_: np.ndarray | None,
    spacing_f: float,
) -> None:
    """Fill inner CSR rows."""
    inner_indices = np.asarray(mesh.inner_indices, dtype=np.int32)
    two_h2_inv = 1.0 / (2.0 * spacing_f * spacing_f)
    if inner_indices.size == 0:
        return

    if co is not None:
        co_np = np.asarray(co, dtype=np.float64)
        center = co_np[fes[:, 4] - 1]
        c0 = co_np[fes[:, 0] - 1] + center
        c1 = co_np[fes[:, 1] - 1] + center
        c2 = co_np[fes[:, 2] - 1] + center
        c3 = co_np[fes[:, 3] - 1] + center
    else:
        c0 = c1 = c2 = c3 = np.full(inner_indices.size, 2.0, dtype=np.float64)
    c4 = -(c0 + c1 + c2 + c3)
    xi_values = (
        np.ones(inner_indices.size, dtype=np.float64)
        if xi is None
        else np.asarray(xi, dtype=np.float64)
    )
    lambda_values = (
        np.ones(inner_indices.size, dtype=np.float64)
        if lambda_ is None
        else np.asarray(lambda_, dtype=np.float64)
    )
    xiv = xi_values * two_h2_inv
    lambdav = lambda_values
    stencil_values = np.column_stack(
        (-xiv * c0, -xiv * c1, -xiv * c2, -xiv * c3, -xiv * c4 + lambdav)
    )
    positions = indptr[inner_indices - 1, None] + np.arange(5, dtype=indptr.dtype)
    order = row_order[positions]
    val[positions] = np.take_along_axis(stencil_values, order, axis=1)


def _fill_boundary_values(
    val: np.ndarray,
    indptr: np.ndarray,
    row_order: np.ndarray,
    mesh: FieldEquationMesh,
    boundary_rows: BoundaryRowData,
    boundary_types: np.ndarray,
) -> None:
    """Fill boundary CSR rows."""
    boundary_indices = np.asarray(mesh.boundary_indices, dtype=np.int32)
    for kb in range(boundary_indices.size):
        row = int(boundary_indices[kb])
        nz = int(boundary_rows.nnz[kb])
        bt = int(boundary_types[kb])
        if bt == BND_TYPE_DIRICHLET_ZERO:
            row_vals = boundary_rows.vals_dirichlet[kb, :nz]
        elif bt == BND_TYPE_DIRICHLET_IMMERSED:
            row_vals = boundary_rows.vals_immersed[kb, :nz]
        elif bt == BND_TYPE_NEUMANN:
            row_vals = boundary_rows.vals_neumann[kb, :nz]
        else:
            raise ValueError(f"Unsupported boundary type {bt} at row {row}")
        seg = slice(int(indptr[row - 1]), int(indptr[row]))
        order = row_order[seg]
        val[seg] = row_vals[order]


def _fill_ghost_values(val: np.ndarray, indptr: np.ndarray, mesh: FieldEquationMesh) -> None:
    """Fill ghost CSR rows as identity rows."""
    ghost_indices = np.asarray(mesh.ghost_indices, dtype=np.int32)
    if ghost_indices.size:
        val[indptr[ghost_indices - 1]] = 1.0


def build_field_equation_system(
    mesh: FieldEquationMesh,
    *,
    co: np.ndarray | None = None,
    xi: np.ndarray | None = None,
    lambda_: np.ndarray | None = None,
    source: np.ndarray,
    bnd_type_per_row: np.ndarray,
    bnd_value_per_row: np.ndarray,
    immersed_dirichlet_alpha: float = 0.5,
) -> CsrLinearSystem:
    """Assemble the CSR system :math:`A u = b` for one field equation."""
    fes = compute_field_equation_stencil(mesh)
    boundary_rows = compute_boundary_row_data(
        mesh,
        immersed_dirichlet_alpha=float(immersed_dirichlet_alpha),
    )
    indptr, indices, row_order = allocate_eq_matrix(mesh, fes, boundary_rows)

    n_points = int(mesh.cart_i.size)
    val = np.zeros(int(indptr[-1]), dtype=np.float64)
    _fill_inner_values(
        val,
        indptr,
        row_order,
        mesh,
        fes,
        co,
        xi,
        lambda_,
        float(mesh.spacing_f),
    )
    boundary_types = np.asarray(bnd_type_per_row, dtype=np.int32)
    _fill_boundary_values(
        val,
        indptr,
        row_order,
        mesh,
        boundary_rows,
        boundary_types,
    )
    _fill_ghost_values(val, indptr, mesh)

    A = sparse.csr_matrix((val, indices, indptr), shape=(n_points, n_points), copy=False)

    b = np.zeros(n_points, dtype=np.float64)
    source_np = np.asarray(source, dtype=np.float64)
    b[mesh.inner_indices - 1] = source_np[mesh.inner_indices - 1]
    b[mesh.boundary_indices - 1] = np.asarray(bnd_value_per_row, dtype=np.float64)

    return CsrLinearSystem(
        A=A,
        b=b,
        fes=fes,
        boundary_rows=boundary_rows,
        boundary_types=boundary_types,
    )
