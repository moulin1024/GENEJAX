"""PARALLAX-compatible mesh lookup and map construction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from genejax.equilibrium import (
    NumericalEquilibriumReference,
    in_divertor_vessel,
    numerical_target_mask,
)
from genejax.mesh.variables import read_phi_variable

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
    """Single toroidal plane R-Z coordinates, Cartesian indices, and point lookup."""

    r: np.ndarray
    z: np.ndarray
    x_ind: np.ndarray
    z_ind: np.ndarray
    pinfo: np.ndarray | None
    spacing: float
    xmin: float
    ymin: float
    cart_to_mesh: dict[tuple[int, int], int] | None


def mesh_plane_from_netcdf_group(mesh_group: Any, phi_index: int) -> MeshPlane:
    """Build the 2D lookup used by PARALLAX's map factory for one phi plane."""

    r = read_phi_variable(mesh_group["R"], phi_index, dtype=np.float64)
    z = read_phi_variable(mesh_group["Z"], phi_index, dtype=np.float64)
    x_ind = read_phi_variable(mesh_group["x_ind"], phi_index, dtype=np.int64)
    z_ind = read_phi_variable(mesh_group["z_ind"], phi_index, dtype=np.int64)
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


def mesh_plane_from_topology(
    topo: dict[str, np.ndarray],
    *,
    build_cart_lookup: bool = True,
) -> MeshPlane:
    """Build the one-plane map lookup directly from generated topology arrays."""

    r = np.asarray(topo["r"], dtype=np.float64)
    z = np.asarray(topo["z"], dtype=np.float64)
    x_ind = np.asarray(topo["cart_i"], dtype=np.int64)
    z_ind = np.asarray(topo["cart_j"], dtype=np.int64)
    spacing = float(np.asarray(topo["spacing"]))
    xmin = float(np.asarray(topo["xmin"]))
    ymin = float(np.asarray(topo["ymin"]))
    cart_to_mesh = None
    if build_cart_lookup:
        cart_to_mesh = {
            (int(i), int(j)): int(k + 1)
            for k, (i, j) in enumerate(zip(x_ind, z_ind, strict=True))
        }
    return MeshPlane(
        r=r,
        z=z,
        x_ind=x_ind,
        z_ind=z_ind,
        pinfo=np.asarray(topo["pinfo"], dtype=np.int64),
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
    endpoints: dict[str, object] | None = None,
) -> dict[str, np.ndarray]:
    """Rebuild a PARALLAX map matrix in 1-based CSR form.

    PARALLAX calls ``create_map_matrix(..., only_inner_points=.true.)`` for
    GENEX maps, so non-inner source rows are left empty.  ``active_row_pointer``
    is retained only as an optional compatibility hook for older audits.
    """

    if endpoints is None:
        endpoints = trace_fieldline(eq, mesh.r, mesh.z, dphi, substeps=rk4_substeps, phi0=0.0)
    endpoint_r = np.asarray(endpoints["r"], dtype=np.float64)
    endpoint_z = np.asarray(endpoints["z"], dtype=np.float64)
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
            float(endpoint_r[row]),
            float(endpoint_z[row]),
            intorder,
        )
        row_entries: dict[int, float] = {}
        if order >= 1:
            lsw = int(stencil[0, 0])
            xsw = mesh.r[lsw - 1]
            ysw = mesh.z[lsw - 1]
            xrel = (endpoint_r[row] - xsw) / mesh.spacing
            yrel = (endpoint_z[row] - ysw) / mesh.spacing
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


def build_map_csr_cupy(
    eq: NumericalEquilibriumReference,
    mesh: MeshPlane,
    dphi: float,
    *,
    intorder: int,
    rk4_substeps: int,
    active_row_pointer: np.ndarray | None = None,
    endpoints: dict[str, object] | None = None,
) -> dict[str, np.ndarray]:
    """CuPy-backed map construction for the cubic GENEX map stencil."""

    if int(intorder) != 3:
        return build_map_csr(
            eq,
            mesh,
            dphi,
            intorder=intorder,
            rk4_substeps=rk4_substeps,
            active_row_pointer=active_row_pointer,
            endpoints=endpoints,
        )

    import cupy as cp

    if endpoints is None:
        endpoints = trace_fieldline(
            eq,
            mesh.r,
            mesh.z,
            dphi,
            substeps=rk4_substeps,
            phi0=0.0,
            return_cupy=True,
        )
    xp = cp.asarray(endpoints["r"], dtype=cp.float64)
    yp = cp.asarray(endpoints["z"], dtype=cp.float64)
    n_rows = int(mesh.r.size)

    r_gpu = cp.asarray(mesh.r, dtype=cp.float64)
    z_gpu = cp.asarray(mesh.z, dtype=cp.float64)
    lookup, min_i, min_j = _cart_lookup_cupy(mesh)
    stencil4 = _surrounding_indices_cupy(lookup, min_i, min_j, mesh, xp, yp, 4)
    center2 = stencil4[:, 1:3, 1:3]
    has_center2 = cp.all(center2 != 0, axis=(1, 2))
    has_full4 = cp.all(stencil4 != 0, axis=(1, 2))

    if active_row_pointer is not None:
        active = cp.asarray(active_row_pointer[:-1] < active_row_pointer[1:], dtype=cp.bool_)
    elif mesh.pinfo is not None:
        active = cp.asarray(np.asarray(mesh.pinfo, dtype=np.int64) == PINFO_INNER)
    else:
        active = cp.ones(n_rows, dtype=cp.bool_)

    order = cp.where(has_full4, 3, cp.where(has_center2, 1, -1)).astype(cp.int64)
    nearest = _nearest_indices_cupy(lookup, min_i, min_j, mesh, xp, yp, r_gpu, z_gpu)
    order = cp.where((order < 0) & (nearest != 0), 0, order)
    order = cp.where(active, order, -1)

    cols4 = stencil4.reshape(n_rows, 16)
    vals4 = _lagrange_values_cupy(xp, yp, cols4[:, 0], r_gpu, z_gpu, mesh.spacing, 3)
    cols2 = center2.reshape(n_rows, 4)
    vals2 = _lagrange_values_cupy(xp, yp, cols2[:, 0], r_gpu, z_gpu, mesh.spacing, 1)

    cols = cp.zeros((n_rows, 16), dtype=cp.int64)
    vals = cp.zeros((n_rows, 16), dtype=cp.float64)
    cols[:, :] = cp.where(order[:, None] == 3, cols4, cols)
    vals[:, :] = cp.where(order[:, None] == 3, vals4, vals)
    cols[:, :4] = cp.where(order[:, None] == 1, cols2, cols[:, :4])
    vals[:, :4] = cp.where(order[:, None] == 1, vals2, vals[:, :4])
    cols[:, 0] = cp.where(order == 0, nearest, cols[:, 0])
    vals[:, 0] = cp.where(order == 0, 1.0, vals[:, 0])

    valid = cols != 0
    sort_cols = cp.where(valid, cols, cp.iinfo(cp.int64).max)
    sort_order = cp.argsort(sort_cols, axis=1)
    cols = cp.take_along_axis(cols, sort_order, axis=1)
    vals = cp.take_along_axis(vals, sort_order, axis=1)
    valid = cp.take_along_axis(valid, sort_order, axis=1)

    counts = cp.sum(valid, axis=1, dtype=cp.int64)
    indptr0 = cp.empty(n_rows + 1, dtype=cp.int64)
    indptr0[0] = 0
    indptr0[1:] = cp.cumsum(counts)

    return {
        "i": cp.asnumpy(indptr0 + 1),
        "j": cp.asnumpy(cols[valid]),
        "val": cp.asnumpy(vals[valid]),
    }


def _cart_lookup_cupy(mesh: MeshPlane):
    import cupy as cp

    cart_i = np.asarray(mesh.x_ind, dtype=np.int64)
    cart_j = np.asarray(mesh.z_ind, dtype=np.int64)
    min_i = int(np.min(cart_i))
    min_j = int(np.min(cart_j))
    lookup = np.zeros(
        (int(np.max(cart_i) - min_i + 1), int(np.max(cart_j) - min_j + 1)),
        dtype=np.int64,
    )
    lookup[cart_i - min_i, cart_j - min_j] = np.arange(1, cart_i.size + 1, dtype=np.int64)
    return cp.asarray(lookup), min_i, min_j


def _surrounding_indices_cupy(lookup, min_i: int, min_j: int, mesh: MeshPlane, xp, yp, ns: int):
    import cupy as cp

    base_i = cp.floor((xp - mesh.xmin) / mesh.spacing).astype(cp.int64) + 1
    base_j = cp.floor((yp - mesh.ymin) / mesh.spacing).astype(cp.int64) + 1
    isw = base_i - int(ns) // 2 + 1
    jsw = base_j - int(ns) // 2 + 1
    offsets = cp.arange(int(ns), dtype=cp.int64)
    ii = isw[:, None, None] + offsets[None, :, None]
    jj = jsw[:, None, None] + offsets[None, None, :]
    li = ii - int(min_i)
    lj = jj - int(min_j)
    in_bounds = (li >= 0) & (li < lookup.shape[0]) & (lj >= 0) & (lj < lookup.shape[1])
    safe_li = cp.clip(li, 0, lookup.shape[0] - 1)
    safe_lj = cp.clip(lj, 0, lookup.shape[1] - 1)
    return cp.where(in_bounds, lookup[safe_li, safe_lj], 0)


def _nearest_indices_cupy(lookup, min_i: int, min_j: int, mesh: MeshPlane, xp, yp, r_gpu, z_gpu):
    import cupy as cp

    candidates = _surrounding_indices_cupy(lookup, min_i, min_j, mesh, xp, yp, 6).reshape(xp.size, 36)
    valid = candidates != 0
    safe = cp.maximum(candidates - 1, 0)
    dr = xp[:, None] - r_gpu[safe]
    dz = yp[:, None] - z_gpu[safe]
    dist2 = cp.where(valid, dr * dr + dz * dz, cp.inf)
    best_pos = cp.argmin(dist2, axis=1)
    best = cp.take_along_axis(candidates, best_pos[:, None], axis=1)[:, 0]
    return cp.where(cp.isfinite(cp.min(dist2, axis=1)), best, 0)


def _lagrange_values_cupy(xp, yp, southwest_cols, r_gpu, z_gpu, spacing: float, order: int):
    import cupy as cp

    n_nodes = int(order) + 1
    safe_sw = cp.maximum(southwest_cols - 1, 0)
    xrel = (xp - r_gpu[safe_sw]) / float(spacing)
    yrel = (yp - z_gpu[safe_sw]) / float(spacing)
    nodes = cp.arange(n_nodes, dtype=cp.float64)
    cx = _lagrange_1d_cupy(xrel, nodes)
    cy = _lagrange_1d_cupy(yrel, nodes)
    return (cx[:, :, None] * cy[:, None, :]).reshape(xp.size, n_nodes * n_nodes)


def _lagrange_1d_cupy(x, nodes):
    import cupy as cp

    values = []
    for i in range(int(nodes.size)):
        out = cp.ones_like(x, dtype=cp.float64)
        for j in range(int(nodes.size)):
            if i != j:
                out = out * (x - nodes[j]) / (nodes[i] - nodes[j])
        values.append(out)
    return cp.stack(values, axis=1)


def csr_row_has_entries(csr: dict[str, np.ndarray]) -> np.ndarray:
    """Return boolean mask of rows with at least one nonzero entry in a 1-based CSR map."""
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

    if type(eq.psi_spline).__name__ == "ParallaxBSpline2DCuPy":
        return build_not_in_target_cupy(eq, mesh, district, not_filler)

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


def build_not_in_target_cupy(
    eq: NumericalEquilibriumReference,
    mesh: MeshPlane,
    district: np.ndarray,
    not_filler: np.ndarray | None = None,
) -> np.ndarray:
    """CuPy-accelerated ``not_in_target`` mask matching ``build_not_in_target``."""
    import cupy as cp

    r = cp.asarray(mesh.r, dtype=cp.float64)
    z = cp.asarray(mesh.z, dtype=cp.float64)
    district_gpu = cp.asarray(district, dtype=cp.int64)
    target_district = (district_gpu == DISTRICT_SOL) | (district_gpu == DISTRICT_PRIVFLUX)

    dome = district_gpu == DISTRICT_DOME
    if int(cp.count_nonzero(dome).get()) != 0:
        dome_indices = cp.flatnonzero(dome)
        dome_is_target = numerical_target_mask_cupy(eq, r[dome_indices], z[dome_indices])
        target_district = target_district.copy()
        target_district[dome_indices] = dome_is_target

    not_in_target = cp.ones(r.shape, dtype=cp.int64)
    if int(cp.count_nonzero(target_district).get()) != 0:
        target_indices = cp.flatnonzero(target_district)
        target_r = r[target_indices]
        target_z = z[target_indices]
        target_district_values = district_gpu[target_indices]
        inside_divertor = points_inside_polygon_cupy(
            target_r,
            target_z,
            eq.divertor_polygon_r,
            eq.divertor_polygon_z,
        )
        inside_divertor = inside_divertor != bool(eq.invert_divertor_polygon)
        in_vessel = inside_divertor & (target_district_values != 817) & (target_district_values != 818)
        not_in_target[target_indices] = cp.where(~in_vessel, 0, 1)

    if not_filler is not None:
        not_in_target = cp.where(cp.asarray(not_filler) == 1.0, not_in_target, 0)
    return cp.asnumpy(not_in_target)


def numerical_target_mask_cupy(eq: NumericalEquilibriumReference, r, z):
    """CuPy-accelerated PARALLAX target predicate for axisymmetric numerical equilibria."""
    import cupy as cp

    psi = eq.psi_spline.ev_many(r, z, ((0, 0),), return_cupy=True)[0]
    rho_squared = (psi - eq.psi_axis) / (eq.psi_separatrix - eq.psi_axis)
    rho = cp.sqrt(cp.maximum(rho_squared, 0.0))
    local_min_exists = cp.zeros(rho.shape, dtype=cp.bool_)
    local_max_exists = cp.zeros(rho.shape, dtype=cp.bool_)
    local_rho_min = cp.zeros(rho.shape, dtype=cp.float64)
    local_rho_max = cp.full(rho.shape, float(eq.rho_max), dtype=cp.float64)

    for region in eq.flux_regions:
        inside = points_inside_polygon_cupy(r, z, region.r, region.z)
        if region.use_local_min:
            local_rho_min = cp.where(inside, cp.maximum(local_rho_min, region.local_rho_min), local_rho_min)
            local_min_exists |= inside
        if region.use_local_max:
            local_rho_max = cp.where(inside, cp.minimum(local_rho_max, region.local_rho_max), local_rho_max)
            local_max_exists |= inside

    privflux = ((rho < 1.0) & local_min_exists & (rho > local_rho_min) & (rho < eq.rho_max)) | (
        (rho >= 1.0) & local_max_exists & (rho > 0.0) & (rho < local_rho_max)
    )
    sol = (rho >= 1.0) & (~local_max_exists) & (rho <= eq.rho_max)
    inside_divertor = points_inside_polygon_cupy(r, z, eq.divertor_polygon_r, eq.divertor_polygon_z)
    inside_divertor = inside_divertor != bool(eq.invert_divertor_polygon)
    return (~inside_divertor) & (privflux | sol)


def points_inside_polygon_cupy(
    x,
    y,
    polygon_x: np.ndarray,
    polygon_y: np.ndarray,
):
    """CuPy-accelerated ray-casting point-in-polygon predicate."""
    import cupy as cp

    px = cp.asarray(polygon_x, dtype=cp.float64)
    py = cp.asarray(polygon_y, dtype=cp.float64)
    inside = cp.zeros(x.shape, dtype=cp.bool_)
    j = int(px.size) - 1
    for i in range(int(px.size)):
        yi = py[i]
        yj = py[j]
        crosses = (yi > y) != (yj > y)
        x_intersect = (px[j] - px[i]) * (y - yi) / (yj - yi) + px[i]
        inside ^= crosses & (x < x_intersect)
        j = i
    return inside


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
    if mesh.cart_to_mesh is None:
        raise ValueError("cart_to_mesh lookup is required for NumPy map construction")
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
