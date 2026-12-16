"""Pure mesh-topology builders for preprocessing."""

from __future__ import annotations

from pathlib import Path
from time import perf_counter

import numpy as np

from genejax.equilibrium import (
    NumericalEquilibriumReference,
    evaluate_fields,
    points_inside_polygon,
)
from genejax.equilibrium.types import (
    DISTRICT_CLOSED,
    DISTRICT_CORE,
    DISTRICT_DOME,
    DISTRICT_OUT,
    DISTRICT_PRIVFLUX,
    DISTRICT_SOL,
    DISTRICT_WALL,
    GridLimits,
)
from genejax.io.params import read_namelist_subset


def mesh_cart_topology(
    *,
    reference: NumericalEquilibriumReference,
    grid_limits: GridLimits,
    params_path: Path,
    spacing: float,
    flip_z: bool,
) -> dict[str, np.ndarray]:
    """Build the single-layer Cartesian R-Z topology, point classifications, and neighbor table."""
    timings: dict[str, float] = {}
    if spacing <= 0.0:
        raise ValueError("spacing_RZ must be positive for mesh generation")

    stage_start = perf_counter()
    params = read_namelist_subset(params_path)
    mesh_params = params.get("params_mesh", {})
    numerical = params.get("equi_numerical_params", {})
    extend_beyond_wall = bool(mesh_params.get("extend_beyond_wall", False))
    rho_min = float(numerical.get("rhomin", 0.0)) if bool(numerical.get("set_rhomin", False)) else 0.0
    if rho_min <= 0.0:
        rho_min = 0.0
    polygon = params_exclusion_polygon(numerical, flip_z=flip_z)

    xmin = float(grid_limits.grid_rmin)
    xmax = float(grid_limits.grid_rmax)
    if flip_z:
        ymin = -float(grid_limits.grid_zmax)
        ymax = -float(grid_limits.grid_zmin)
    else:
        ymin = float(grid_limits.grid_zmin)
        ymax = float(grid_limits.grid_zmax)
    nx_f = int(np.rint((xmax - xmin) / spacing))
    ny_f = int(np.rint((ymax - ymin) / spacing))
    timings["setup"] = perf_counter() - stage_start

    stage_start = perf_counter()
    active, active_mask = build_cart_points(
        reference=reference,
        xmin=xmin,
        ymin=ymin,
        nx_f=nx_f,
        ny_f=ny_f,
        spacing=spacing,
        rho_min=rho_min,
        exclusion_polygon=polygon,
        extend_beyond_wall=extend_beyond_wall,
    )
    timings["build_cart_points"] = perf_counter() - stage_start
    stage_start = perf_counter()
    active_i = active[:, 0]
    active_j = active[:, 1]
    pad = 3
    active_pi = active_i + pad - 1
    active_pj = active_j + pad - 1
    inner_mask = active_mask[active_pi - 1, active_pj]
    inner_mask &= active_mask[active_pi + 1, active_pj]
    inner_mask &= active_mask[active_pi, active_pj - 1]
    inner_mask &= active_mask[active_pi, active_pj + 1]
    inner = (np.flatnonzero(inner_mask) + 1).astype(np.int32)
    boundary = (np.flatnonzero(~inner_mask) + 1).astype(np.int32)

    ghost_mask = np.zeros_like(active_mask, dtype=bool)
    inner_pi = active_pi[inner_mask]
    inner_pj = active_pj[inner_mask]
    for j_shift in range(-3, 4):
        for i_shift in range(-3, 4):
            ghost_mask[inner_pi + i_shift, inner_pj + j_shift] = True
    ghost_mask &= ~active_mask
    ghost_jp, ghost_ip = np.nonzero(ghost_mask.T)
    ghosts = np.column_stack((ghost_ip - pad + 1, ghost_jp - pad + 1)).astype(np.int32)
    cart = np.vstack((active, ghosts)) if ghosts.size else active

    cart_i = np.asarray(cart[:, 0], dtype=np.int32)
    cart_j = np.asarray(cart[:, 1], dtype=np.int32)
    pinfo = np.zeros(len(cart), dtype=np.int32)
    pinfo[inner - 1] = 1
    pinfo[boundary - 1] = 2
    if ghosts.size:
        pinfo[len(active) :] = 3
    timings["classify_inner_boundary_ghost"] = perf_counter() - stage_start

    stage_start = perf_counter()
    index_neighbor = cart_index_neighbor(cart_i, cart_j, size_neighbor=2)
    timings["index_neighbor_initial"] = perf_counter() - stage_start
    stage_start = perf_counter()
    district = corrected_district(
        reference=reference,
        cart_i=cart_i,
        cart_j=cart_j,
        pinfo=pinfo,
        index_neighbor=index_neighbor,
        xmin=xmin,
        ymin=ymin,
        spacing=spacing,
        rho_min=rho_min,
        exclusion_polygon=polygon,
        extend_beyond_wall=extend_beyond_wall,
    )
    timings["corrected_district"] = perf_counter() - stage_start
    stage_start = perf_counter()
    pinfo = patch_boundary_points(pinfo, index_neighbor)
    permutation = np.concatenate(
        (
            np.flatnonzero(pinfo == 1),
            np.flatnonzero(pinfo == 2),
            np.flatnonzero(pinfo == 3),
        )
    )
    cart_i = cart_i[permutation]
    cart_j = cart_j[permutation]
    pinfo = pinfo[permutation]
    district = district[permutation]
    timings["patch_permute"] = perf_counter() - stage_start
    stage_start = perf_counter()
    index_neighbor = permute_index_neighbor(index_neighbor, permutation)
    timings["index_neighbor_final"] = perf_counter() - stage_start
    stage_start = perf_counter()
    inner_indices = (np.flatnonzero(pinfo == 1) + 1).astype(np.int32)
    boundary_indices = (np.flatnonzero(pinfo == 2) + 1).astype(np.int32)
    ghost_indices = (np.flatnonzero(pinfo == 3) + 1).astype(np.int32)

    r = xmin + (cart_i.astype(np.float64) - 1.0) * spacing
    z = ymin + (cart_j.astype(np.float64) - 1.0) * spacing
    redblack_indices = redblack_indices_for_topology(cart_i, cart_j, pinfo)
    timings["final_arrays"] = perf_counter() - stage_start
    return {
        "r": r,
        "z": z,
        "cart_i": cart_i,
        "cart_j": cart_j,
        "pinfo": pinfo,
        "district": district,
        "inner_indices": inner_indices,
        "boundary_indices": boundary_indices,
        "ghost_indices": ghost_indices,
        "index_neighbor": index_neighbor,
        "redblack_indices": redblack_indices,
        "not_ghost": (pinfo == 1).astype(np.float64),
        "not_filler": np.ones_like(pinfo, dtype=np.float64),
        "buf_zone": np.zeros_like(pinfo, dtype=np.int32),
        "spacing": np.asarray(spacing, dtype=np.float64),
        "xmin": np.asarray(xmin, dtype=np.float64),
        "ymin": np.asarray(ymin, dtype=np.float64),
        "timings": timings,
    }


def params_exclusion_polygon(numerical: dict[str, object], *, flip_z: bool) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract the optional exclusion polygon from namelist parameters, flipping Z if requested."""
    if not bool(numerical.get("set_exclusion_polygon", False)):
        return None
    x_values = np.asarray(numerical.get("exclusion_polygon_X_pts", ()), dtype=np.float64)
    y_values = np.asarray(numerical.get("exclusion_polygon_Y_pts", ()), dtype=np.float64)
    if x_values.size == 0 or x_values.size != y_values.size:
        return None
    if flip_z:
        return x_values[::-1].copy(), (-y_values[::-1]).copy()
    return x_values, y_values


def build_cart_points(
    *,
    reference: NumericalEquilibriumReference,
    xmin: float,
    ymin: float,
    nx_f: int,
    ny_f: int,
    spacing: float,
    rho_min: float,
    exclusion_polygon: tuple[np.ndarray, np.ndarray] | None,
    extend_beyond_wall: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Select active Cartesian R-Z points and return their coordinates with a padded boolean mask."""
    if _has_cupy_spline(reference):
        return build_cart_points_cupy(
            reference=reference,
            xmin=xmin,
            ymin=ymin,
            nx_f=nx_f,
            ny_f=ny_f,
            spacing=spacing,
            rho_min=rho_min,
            exclusion_polygon=exclusion_polygon,
            extend_beyond_wall=extend_beyond_wall,
        )

    i_values = np.arange(1, nx_f + 1, dtype=np.int32)
    j_values = np.arange(1, ny_f + 1, dtype=np.int32)
    grid_i, grid_j = np.meshgrid(i_values, j_values, indexing="ij")
    r = xmin + (grid_i.astype(np.float64) - 1.0) * spacing
    z = ymin + (grid_j.astype(np.float64) - 1.0) * spacing
    shifts = np.asarray(
        [(i_s, j_s) for j_s in (-1, 0, 1) for i_s in (-1, 0, 1)],
        dtype=np.float64,
    )
    sample_r = r[None, :, :] + 0.5 * spacing * shifts[:, 0, None, None]
    sample_z = z[None, :, :] + 0.5 * spacing * shifts[:, 1, None, None]
    district = district_for_points(
        reference,
        sample_r,
        sample_z,
        rho_min=rho_min,
        exclusion_polygon=exclusion_polygon,
    )
    include = np.any(points_inside(district, extend_beyond_wall=extend_beyond_wall), axis=0)
    if not np.any(include):
        raise ValueError("generated PARALLAX mesh has no active points")
    active_j0, active_i0 = np.nonzero(include.T)
    active = np.column_stack((active_i0 + 1, active_j0 + 1)).astype(np.int32)
    padded = np.zeros((nx_f + 6, ny_f + 6), dtype=bool)
    padded[3 : nx_f + 3, 3 : ny_f + 3] = include
    return active, padded


def build_cart_points_cupy(
    *,
    reference: NumericalEquilibriumReference,
    xmin: float,
    ymin: float,
    nx_f: int,
    ny_f: int,
    spacing: float,
    rho_min: float,
    exclusion_polygon: tuple[np.ndarray, np.ndarray] | None,
    extend_beyond_wall: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """CuPy-accelerated active Cartesian R-Z point selection matching ``build_cart_points``."""
    import cupy as cp

    i_values = cp.arange(1, nx_f + 1, dtype=cp.float64)
    j_values = cp.arange(1, ny_f + 1, dtype=cp.float64)
    grid_i, grid_j = cp.meshgrid(i_values, j_values, indexing="ij")
    r = float(xmin) + (grid_i - 1.0) * float(spacing)
    z = float(ymin) + (grid_j - 1.0) * float(spacing)
    shifts = cp.asarray(
        [(i_s, j_s) for j_s in (-1, 0, 1) for i_s in (-1, 0, 1)],
        dtype=cp.float64,
    )
    sample_r = r[None, :, :] + 0.5 * float(spacing) * shifts[:, 0, None, None]
    sample_z = z[None, :, :] + 0.5 * float(spacing) * shifts[:, 1, None, None]
    district = district_for_points_cupy(
        reference,
        sample_r,
        sample_z,
        rho_min=rho_min,
        exclusion_polygon=exclusion_polygon,
    )
    include = cp.any(points_inside_cupy(district, extend_beyond_wall=extend_beyond_wall), axis=0)
    include_host = cp.asnumpy(include)
    if not np.any(include_host):
        raise ValueError("generated PARALLAX mesh has no active points")
    active_j0, active_i0 = np.nonzero(include_host.T)
    active = np.column_stack((active_i0 + 1, active_j0 + 1)).astype(np.int32)
    padded = np.zeros((nx_f + 6, ny_f + 6), dtype=bool)
    padded[3 : nx_f + 3, 3 : ny_f + 3] = include_host
    return active, padded


def _has_cupy_spline(reference: NumericalEquilibriumReference) -> bool:
    return type(reference.psi_spline).__name__ == "ParallaxBSpline2DCuPy"


def district_for_points(
    reference: NumericalEquilibriumReference,
    r: np.ndarray,
    z: np.ndarray,
    *,
    rho_min: float,
    exclusion_polygon: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    """Classify ``(r, z)`` points into PARALLAX magnetic-topology district codes."""
    r_arr = np.asarray(r, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    fields = evaluate_fields(reference, r_arr, z_arr)
    rho = fields["rho"]
    on_grid = (
        (r_arr >= reference.spline_r_min)
        & (r_arr <= reference.spline_r_max)
        & (z_arr >= reference.spline_z_min)
        & (z_arr <= reference.spline_z_max)
    )
    if exclusion_polygon is not None:
        poly_r, poly_z = exclusion_polygon
        on_grid &= points_inside_polygon(r_arr, z_arr, poly_r, poly_z)

    district = np.full(rho.shape, DISTRICT_OUT, dtype=np.int32)
    district[on_grid & (rho < rho_min)] = DISTRICT_CORE
    district[on_grid & (rho >= rho_min) & (rho < 1.0)] = DISTRICT_CLOSED
    district[on_grid & (rho >= 1.0) & (rho <= reference.rho_max)] = DISTRICT_SOL
    district[on_grid & (rho > reference.rho_max)] = DISTRICT_WALL

    for region in reference.flux_regions:
        inside = points_inside_polygon(r_arr, z_arr, region.r, region.z)
        if region.use_local_min:
            local_min = max(region.local_rho_min, rho_min)
            private = on_grid & inside & (rho < 1.0) & (rho > local_min) & (rho < reference.rho_max)
            dome = on_grid & inside & (rho < 1.0) & ~private
            district[private] = DISTRICT_PRIVFLUX
            district[dome] = DISTRICT_DOME
        if region.use_local_max:
            local_max = min(region.local_rho_max, reference.rho_max)
            private = on_grid & inside & (rho >= 1.0) & (rho > rho_min) & (rho < local_max)
            dome = on_grid & inside & (rho >= 1.0) & ~private
            district[private] = DISTRICT_PRIVFLUX
            district[dome] = DISTRICT_DOME
    return district


def district_for_points_cupy(
    reference: NumericalEquilibriumReference,
    r,
    z,
    *,
    rho_min: float,
    exclusion_polygon: tuple[np.ndarray, np.ndarray] | None,
):
    """CuPy-accelerated PARALLAX district classification for ``(r, z)`` arrays."""
    import cupy as cp

    psi = reference.psi_spline.ev_many(r, z, ((0, 0),), return_cupy=True)[0]
    rho_squared = (psi - reference.psi_axis) / (reference.psi_separatrix - reference.psi_axis)
    rho = cp.sqrt(cp.maximum(rho_squared, 0.0))
    on_grid = (
        (r >= reference.spline_r_min)
        & (r <= reference.spline_r_max)
        & (z >= reference.spline_z_min)
        & (z <= reference.spline_z_max)
    )
    if exclusion_polygon is not None:
        poly_r, poly_z = exclusion_polygon
        on_grid &= points_inside_polygon_cupy(r, z, poly_r, poly_z)

    district = cp.full(rho.shape, DISTRICT_OUT, dtype=cp.int32)
    district = cp.where(on_grid & (rho < float(rho_min)), DISTRICT_CORE, district)
    district = cp.where(
        on_grid & (rho >= float(rho_min)) & (rho < 1.0),
        DISTRICT_CLOSED,
        district,
    )
    district = cp.where(
        on_grid & (rho >= 1.0) & (rho <= reference.rho_max),
        DISTRICT_SOL,
        district,
    )
    district = cp.where(on_grid & (rho > reference.rho_max), DISTRICT_WALL, district)

    for region in reference.flux_regions:
        inside = points_inside_polygon_cupy(r, z, region.r, region.z)
        if region.use_local_min:
            local_min = max(region.local_rho_min, rho_min)
            private = on_grid & inside & (rho < 1.0) & (rho > local_min) & (rho < reference.rho_max)
            dome = on_grid & inside & (rho < 1.0) & ~private
            district = cp.where(private, DISTRICT_PRIVFLUX, district)
            district = cp.where(dome, DISTRICT_DOME, district)
        if region.use_local_max:
            local_max = min(region.local_rho_max, reference.rho_max)
            private = on_grid & inside & (rho >= 1.0) & (rho > rho_min) & (rho < local_max)
            dome = on_grid & inside & (rho >= 1.0) & ~private
            district = cp.where(private, DISTRICT_PRIVFLUX, district)
            district = cp.where(dome, DISTRICT_DOME, district)
    return district


def points_inside(district: np.ndarray, *, extend_beyond_wall: bool) -> np.ndarray:
    """Return boolean mask of points belonging to active plasma districts."""
    inside = np.isin(district, [DISTRICT_CLOSED, DISTRICT_SOL, DISTRICT_PRIVFLUX])
    if extend_beyond_wall:
        inside |= np.isin(district, [DISTRICT_WALL, DISTRICT_DOME])
    return inside


def points_inside_cupy(district, *, extend_beyond_wall: bool):
    """CuPy equivalent of ``points_inside`` over district code arrays."""

    inside = (
        (district == DISTRICT_CLOSED)
        | (district == DISTRICT_SOL)
        | (district == DISTRICT_PRIVFLUX)
    )
    if extend_beyond_wall:
        inside |= (district == DISTRICT_WALL) | (district == DISTRICT_DOME)
    return inside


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


def cart_index_neighbor(cart_i: np.ndarray, cart_j: np.ndarray, *, size_neighbor: int) -> np.ndarray:
    """Build the 1-based ``(2*size_neighbor+1)^2`` Cartesian stencil neighbor table."""
    min_i = int(np.min(cart_i)) - int(size_neighbor)
    max_i = int(np.max(cart_i)) + int(size_neighbor)
    min_j = int(np.min(cart_j)) - int(size_neighbor)
    max_j = int(np.max(cart_j)) + int(size_neighbor)
    lookup = np.zeros((max_i - min_i + 1, max_j - min_j + 1), dtype=np.int32)
    lookup[cart_i.astype(np.int64) - min_i, cart_j.astype(np.int64) - min_j] = np.arange(
        1,
        cart_i.size + 1,
        dtype=np.int32,
    )
    width = 2 * size_neighbor + 1
    out = np.zeros((cart_i.size, width, width), dtype=np.int32)
    base_i = cart_i.astype(np.int64) - min_i
    base_j = cart_j.astype(np.int64) - min_j
    for i_shift in range(-size_neighbor, size_neighbor + 1):
        for j_shift in range(-size_neighbor, size_neighbor + 1):
            out[:, j_shift + size_neighbor, i_shift + size_neighbor] = lookup[
                base_i + i_shift,
                base_j + j_shift,
            ]
    return out


def permute_index_neighbor(index_neighbor: np.ndarray, permutation: np.ndarray) -> np.ndarray:
    """Re-label a 1-based neighbor table after point permutation."""

    perm = np.asarray(permutation, dtype=np.int64)
    old_to_new = np.zeros(perm.size + 1, dtype=np.int32)
    old_to_new[perm + 1] = np.arange(1, perm.size + 1, dtype=np.int32)
    return old_to_new[np.asarray(index_neighbor, dtype=np.int64)[perm]]


def corrected_district(
    *,
    reference: NumericalEquilibriumReference,
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    pinfo: np.ndarray,
    index_neighbor: np.ndarray,
    xmin: float,
    ymin: float,
    spacing: float,
    rho_min: float,
    exclusion_polygon: tuple[np.ndarray, np.ndarray] | None,
    extend_beyond_wall: bool,
) -> np.ndarray:
    """Re-evaluate district codes for inner/boundary points displaced slightly off the domain edge."""
    inv_sqrt2 = np.sqrt(2.0) / 2.0
    r = xmin + (cart_i.astype(np.float64) - 1.0) * spacing
    z = ymin + (cart_j.astype(np.float64) - 1.0) * spacing
    district = district_for_points(reference, r, z, rho_min=rho_min, exclusion_polygon=exclusion_polygon)
    out = np.asarray(district, dtype=np.int32).copy()

    inner_fix = np.flatnonzero((pinfo == 1) & ~points_inside(out, extend_beyond_wall=extend_beyond_wall))
    if inner_fix.size:
        nbx, nby = normals_to_boundary(index_neighbor, pinfo, inner_fix)
        norm = np.sqrt(nbx.astype(np.float64) * nbx + nby.astype(np.float64) * nby)
        out[inner_fix] = district_for_points(
            reference,
            r[inner_fix] + nbx / norm * spacing * inv_sqrt2,
            z[inner_fix] + nby / norm * spacing * inv_sqrt2,
            rho_min=rho_min,
            exclusion_polygon=exclusion_polygon,
        )

    boundary_fix = np.flatnonzero((pinfo == 2) & points_inside(out, extend_beyond_wall=extend_beyond_wall))
    if boundary_fix.size:
        nbx, nby = normals_to_boundary(index_neighbor, pinfo, boundary_fix)
        norm = np.sqrt(nbx.astype(np.float64) * nbx + nby.astype(np.float64) * nby)
        out[boundary_fix] = district_for_points(
            reference,
            r[boundary_fix] - nbx / norm * spacing * inv_sqrt2,
            z[boundary_fix] - nby / norm * spacing * inv_sqrt2,
            rho_min=rho_min,
            exclusion_polygon=exclusion_polygon,
        )
    return out


def normals_to_boundary(
    index_neighbor: np.ndarray,
    pinfo: np.ndarray,
    indices: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate discrete inward boundary normal components ``(nbx, nby)`` from neighbor ``pinfo``."""
    selected = np.asarray(indices, dtype=np.int64)
    neighbors = np.asarray(index_neighbor[selected, 1:4, 1:4], dtype=np.int64)
    disc = np.zeros(neighbors.shape, dtype=np.int32)
    valid = neighbors > 0
    point_types = np.zeros(neighbors.shape, dtype=np.int32)
    point_types[valid] = pinfo[neighbors[valid] - 1]
    disc[point_types == 1] = 2
    disc[point_types == 2] = 1
    nbx = disc[:, 1, 2] - disc[:, 1, 0]
    nby = disc[:, 2, 1] - disc[:, 0, 1]
    invalid = np.flatnonzero((nbx == 0) & (nby == 0))
    if invalid.size:
        idx0 = int(selected[int(invalid[0])])
        raise RuntimeError(f"boundary normal could not be determined for mesh point {idx0 + 1}")
    return nbx.astype(np.float64), nby.astype(np.float64)


def patch_boundary_points(pinfo: np.ndarray, index_neighbor: np.ndarray) -> np.ndarray:
    """Reclassify boundary points with no adjacent inner point as ghost points."""
    patched = np.asarray(pinfo, dtype=np.int32).copy()
    patch_indices: list[int] = []
    for idx0 in np.flatnonzero(patched == 2):
        has_inner = False
        for j_shift in (-1, 0, 1):
            for i_shift in (-1, 0, 1):
                neighbor = int(index_neighbor[idx0, j_shift + 2, i_shift + 2])
                if neighbor > 0 and patched[neighbor - 1] == 1:
                    has_inner = True
        if not has_inner:
            patch_indices.append(int(idx0))
    patched[patch_indices] = 3
    return patched


def redblack_indices_for_topology(cart_i: np.ndarray, cart_j: np.ndarray, pinfo: np.ndarray) -> np.ndarray:
    """Return 1-based point ordering with red inner, black inner, boundary, then ghost indices."""
    inner0 = np.flatnonzero(pinfo == 1)
    red = inner0[((cart_i[inner0] + cart_j[inner0]) % 2) == 0] + 1
    black = inner0[((cart_i[inner0] + cart_j[inner0]) % 2) == 1] + 1
    boundary = np.flatnonzero(pinfo == 2) + 1
    ghost = np.flatnonzero(pinfo == 3) + 1
    return np.concatenate((red, black, boundary, ghost)).astype(np.int32)
