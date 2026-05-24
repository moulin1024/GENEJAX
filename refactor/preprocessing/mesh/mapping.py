"""PARALLAX-compatible preprocessing mesh lookup and map construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from refactor.preprocessing.equilibrium import (
    NumericalEquilibriumReference,
    in_divertor_vessel,
    numerical_target_mask,
)
from .tracing import trace_fieldline


PINFO_INNER = 1
NO_PARCON = 0
PARCON_COMPUTE_TO_TARGET = 1
PARCON_TARGET_TO_COMPUTE = 2
DISTRICT_SOL = 815
DISTRICT_PRIVFLUX = 816
DISTRICT_DOME = 818


@dataclass(frozen=True)
class MeshPlane:
    r: np.ndarray
    z: np.ndarray
    x_ind: np.ndarray
    z_ind: np.ndarray
    pinfo: np.ndarray | None
    spacing: float
    xmin: float
    ymin: float
    cart_to_mesh: dict[tuple[int, int], int]


def mesh_plane_from_netcdf_group(mesh_group: Any, phi_index: int) -> MeshPlane:
    """Build the 2D lookup used by PARALLAX's map factory for one phi plane."""

    r = np.asarray(mesh_group["R"][phi_index, :], dtype=np.float64)
    z = np.asarray(mesh_group["Z"][phi_index, :], dtype=np.float64)
    x_ind = np.asarray(mesh_group["x_ind"][phi_index, :], dtype=np.int64)
    z_ind = np.asarray(mesh_group["z_ind"][phi_index, :], dtype=np.int64)
    pinfo = None
    spacing = float(np.min(np.diff(np.sort(np.unique(r)))))
    xmin = float(r[0] - (x_ind[0] - 1) * spacing)
    ymin = float(z[0] - (z_ind[0] - 1) * spacing)
    cart_to_mesh = {
        (int(i), int(j)): int(k + 1)
        for k, (i, j) in enumerate(zip(x_ind, z_ind, strict=True))
    }
    return MeshPlane(
        r=r,
        z=z,
        x_ind=x_ind,
        z_ind=z_ind,
        pinfo=pinfo,
        spacing=spacing,
        xmin=xmin,
        ymin=ymin,
        cart_to_mesh=cart_to_mesh,
    )


def mesh_plane_from_netcdf(mesh: Any, phi_index: int) -> MeshPlane:
    """Build the one-plane lookup including PARALLAX point classification."""

    plane = mesh_plane_from_netcdf_group(mesh["RZ_grid"], phi_index)
    pinfo = np.asarray(
        mesh["multigrid"]["multigrid_plane001"]["mesh_lvl_001"]["pinfo"][:],
        dtype=np.int64,
    )
    return MeshPlane(
        r=plane.r,
        z=plane.z,
        x_ind=plane.x_ind,
        z_ind=plane.z_ind,
        pinfo=pinfo,
        spacing=plane.spacing,
        xmin=plane.xmin,
        ymin=plane.ymin,
        cart_to_mesh=plane.cart_to_mesh,
    )


def build_map_csr(
    eq: NumericalEquilibriumReference,
    mesh: MeshPlane,
    dphi: float,
    *,
    intorder: int,
    rk4_substeps: int,
    active_row_pointer: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Rebuild a PARALLAX map matrix in 1-based CSR form.

    PARALLAX calls ``create_map_matrix(..., only_inner_points=.true.)`` for
    GENEX maps, so non-inner source rows are left empty.  ``active_row_pointer``
    is retained only as an optional compatibility hook for older audits.
    """

    endpoints = trace_fieldline(eq, mesh.r, mesh.z, dphi, substeps=rk4_substeps, phi0=0.0)
    row_start = [1]
    j_values: list[int] = []
    val_values: list[float] = []

    for row in range(mesh.r.size):
        if active_row_pointer is not None:
            row_is_active = active_row_pointer[row] < active_row_pointer[row + 1]
        elif mesh.pinfo is not None:
            row_is_active = int(mesh.pinfo[row]) == PINFO_INNER
        else:
            row_is_active = True

        if not row_is_active:
            row_start.append(len(j_values) + 1)
            continue

        order, stencil = _determine_stencil(
            mesh,
            float(endpoints["r"][row]),
            float(endpoints["z"][row]),
            intorder,
        )
        row_entries: dict[int, float] = {}
        if order >= 1:
            lsw = int(stencil[0, 0])
            xsw = mesh.r[lsw - 1]
            ysw = mesh.z[lsw - 1]
            xrel = (endpoints["r"][row] - xsw) / mesh.spacing
            yrel = (endpoints["z"][row] - ysw) / mesh.spacing
            coeffs = _lagrange_coefficients(order, float(xrel), float(yrel))
        elif order == 0:
            coeffs = np.ones((1, 1), dtype=np.float64)
        else:
            coeffs = np.zeros((0, 0), dtype=np.float64)

        for jn in range(stencil.shape[1]):
            for in_ in range(stencil.shape[0]):
                col = int(stencil[in_, jn])
                if col == 0:
                    continue
                row_entries[col] = row_entries.get(col, 0.0) + float(coeffs[in_, jn])

        for col in sorted(row_entries):
            j_values.append(col)
            val_values.append(row_entries[col])
        row_start.append(len(j_values) + 1)

    return {
        "i": np.asarray(row_start, dtype=np.int64),
        "j": np.asarray(j_values, dtype=np.int64),
        "val": np.asarray(val_values, dtype=np.float64),
    }


def csr_row_has_entries(csr: dict[str, np.ndarray]) -> np.ndarray:
    row_pointer = np.asarray(csr["i"], dtype=np.int64)
    return row_pointer[:-1] < row_pointer[1:]


def csr_row_has_entries_cupy(csr: dict[str, np.ndarray]) -> np.ndarray:
    """CuPy-backed row-activity mask for a 1-based CSR map."""

    import cupy as cp

    row_pointer = cp.asarray(csr["i"], dtype=cp.int64)
    return cp.asnumpy(row_pointer[:-1] < row_pointer[1:])


def build_maps_on_mesh(map_csrs: tuple[dict[str, np.ndarray], ...]) -> np.ndarray:
    """Reproduce GENEX ``maps_on_mesh`` for one axisymmetric plane."""

    if not map_csrs:
        return np.zeros(0, dtype=np.float64)
    active = np.ones(map_csrs[0]["i"].size - 1, dtype=bool)
    for csr in map_csrs:
        active &= csr_row_has_entries(csr)
    return active.astype(np.float64)


def build_maps_on_mesh_cupy(map_csrs: tuple[dict[str, np.ndarray], ...]) -> np.ndarray:
    """CuPy-backed GENEX ``maps_on_mesh`` for one axisymmetric plane."""

    import cupy as cp

    if not map_csrs:
        return np.zeros(0, dtype=np.float64)
    first = cp.asarray(map_csrs[0]["i"], dtype=cp.int64)
    active = cp.ones(first.size - 1, dtype=cp.bool_)
    active &= first[:-1] < first[1:]
    for csr in map_csrs[1:]:
        row_pointer = cp.asarray(csr["i"], dtype=cp.int64)
        active &= row_pointer[:-1] < row_pointer[1:]
    return cp.asnumpy(active.astype(cp.float64))


def build_not_in_target(
    eq: NumericalEquilibriumReference,
    mesh: MeshPlane,
    district: np.ndarray,
    not_filler: np.ndarray | None = None,
) -> np.ndarray:
    """Reproduce GENEX ``not_in_target`` for one numerical axisymmetric plane."""

    district = np.asarray(district, dtype=np.int64)
    in_vessel = in_divertor_vessel(eq, mesh.r, mesh.z, district)
    target_district = (district == DISTRICT_SOL) | (district == DISTRICT_PRIVFLUX)
    # A small number of mesh-boundary points can be dumped with DISTRICT_DOME
    # while the direct equilibrium predicate classifies them as private flux.
    target_district |= (district == DISTRICT_DOME) & numerical_target_mask(eq, mesh.r, mesh.z)
    in_target = (~in_vessel) & target_district
    not_in_target = np.where(in_target, 0, 1).astype(np.int64)
    if not_filler is not None:
        not_in_target = np.where(np.asarray(not_filler) == 1.0, not_in_target, 0)
    return not_in_target


def build_parcon_array(
    not_in_target: np.ndarray,
    csr: dict[str, np.ndarray],
) -> np.ndarray:
    """Reproduce one GENEX parcon direction for an axisymmetric mesh."""

    not_in_target = np.asarray(not_in_target, dtype=np.int64)
    row_pointer = np.asarray(csr["i"], dtype=np.int64)
    cols = np.asarray(csr["j"], dtype=np.int64)
    out = np.zeros(not_in_target.size, dtype=np.int64)
    for row in range(not_in_target.size):
        start = int(row_pointer[row]) - 1
        stop = int(row_pointer[row + 1]) - 1
        mapped = cols[start:stop] - 1
        if not_in_target[row] == 1 and np.any(not_in_target[mapped] == 0):
            out[row] = PARCON_COMPUTE_TO_TARGET
        elif not_in_target[row] == 0 and np.any(not_in_target[mapped] == 1):
            out[row] = PARCON_TARGET_TO_COMPUTE
        else:
            out[row] = NO_PARCON
    return out


def build_parcon_array_cupy(
    not_in_target: np.ndarray,
    csr: dict[str, np.ndarray],
) -> np.ndarray:
    """CuPy-backed GENEX parcon classification for one map direction."""

    import cupy as cp
    from cupyx.scipy import sparse as cupy_sparse

    not_in_target_gpu = cp.asarray(not_in_target, dtype=cp.int64)
    indptr = cp.asarray(csr["i"], dtype=cp.int64) - 1
    indices = cp.asarray(csr["j"], dtype=cp.int64) - 1
    data = cp.ones(indices.size, dtype=cp.float64)
    n_rows = int(not_in_target_gpu.size)
    matrix = cupy_sparse.csr_matrix((data, indices, indptr), shape=(n_rows, n_rows))

    target = (not_in_target_gpu == 0).astype(cp.float64)
    compute = (not_in_target_gpu == 1).astype(cp.float64)
    maps_to_target = matrix @ target
    maps_to_compute = matrix @ compute
    out = cp.where(
        (not_in_target_gpu == 1) & (maps_to_target > 0.0),
        cp.asarray(PARCON_COMPUTE_TO_TARGET, dtype=cp.int64),
        cp.where(
            (not_in_target_gpu == 0) & (maps_to_compute > 0.0),
            cp.asarray(PARCON_TARGET_TO_COMPUTE, dtype=cp.int64),
            cp.asarray(NO_PARCON, dtype=cp.int64),
        ),
    )
    return cp.asnumpy(out)


def _lagrange_coefficients(order: int, xrel: float, yrel: float) -> np.ndarray:
    nodes = np.arange(order + 1, dtype=np.float64)

    def coeffs_1d(x: float) -> np.ndarray:
        out = np.ones(order + 1, dtype=np.float64)
        for i in range(order + 1):
            for j in range(order + 1):
                if i != j:
                    out[i] *= (x - nodes[j]) / (nodes[i] - nodes[j])
        return out

    cx = coeffs_1d(float(xrel))
    cy = coeffs_1d(float(yrel))
    return np.outer(cx, cy)


def _surrounding_indices(mesh: MeshPlane, xp: float, yp: float, ns: int) -> np.ndarray:
    isw = int(np.floor((xp - mesh.xmin) / mesh.spacing)) + 1
    jsw = int(np.floor((yp - mesh.ymin) / mesh.spacing)) + 1
    isw = isw - ns // 2 + 1
    jsw = jsw - ns // 2 + 1
    out = np.zeros((ns, ns), dtype=np.int64)
    for jn in range(ns):
        for in_ in range(ns):
            out[in_, jn] = mesh.cart_to_mesh.get((isw + in_, jsw + jn), 0)
    return out


def _determine_stencil(
    mesh: MeshPlane,
    xp: float,
    yp: float,
    intorder: int,
    ns_max_nearest: int = 6,
) -> tuple[int, np.ndarray]:
    full = _surrounding_indices(mesh, xp, yp, intorder + 1)
    ns_complete = 0
    ns = intorder + 1
    for k in range(1, ns // 2 + 1):
        block = full[ns // 2 - k : ns // 2 + k, ns // 2 - k : ns // 2 + k]
        if np.any(block == 0):
            break
        ns_complete += 2

    if ns_complete > 0:
        return ns_complete - 1, _surrounding_indices(mesh, xp, yp, ns_complete)

    nearest_block = _surrounding_indices(mesh, xp, yp, ns_max_nearest)
    best = 0
    best_dist = np.inf
    for index in nearest_block.ravel(order="F"):
        if index == 0:
            continue
        dist = float(np.hypot(xp - mesh.r[index - 1], yp - mesh.z[index - 1]))
        if dist < best_dist:
            best = int(index)
            best_dist = dist
    if best != 0:
        return 0, np.asarray([[best]], dtype=np.int64)
    return -1, np.zeros((0, 0), dtype=np.int64)
