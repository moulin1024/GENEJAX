"""Pure mesh-topology builders for preprocessing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from refactor.preprocessing.equilibrium import (
    NumericalEquilibriumReference,
    evaluate_fields,
    points_inside_polygon,
)
from refactor.preprocessing.equilibrium.types import (
    DISTRICT_CLOSED,
    DISTRICT_CORE,
    DISTRICT_DOME,
    DISTRICT_OUT,
    DISTRICT_PRIVFLUX,
    DISTRICT_SOL,
    DISTRICT_WALL,
    GridLimits,
)
from refactor.runtime.config import read_namelist_subset


def mesh_cart_topology(
    *,
    reference: NumericalEquilibriumReference,
    grid_limits: GridLimits,
    params_path: Path,
    spacing: float,
    flip_z: bool,
) -> dict[str, np.ndarray]:
    if spacing <= 0.0:
        raise ValueError("spacing_RZ must be positive for mesh generation")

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

    active = build_cart_points(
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
    active_set = set(active)
    boundary = []
    inner = []
    for idx, (i, j) in enumerate(active, start=1):
        if all((i + di, j + dj) in active_set for di, dj in ((0, -1), (-1, 0), (1, 0), (0, 1))):
            inner.append(idx)
        else:
            boundary.append(idx)

    ghost_set: set[tuple[int, int]] = set()
    for idx in inner:
        i, j = active[idx - 1]
        for j_shift in range(-3, 4):
            for i_shift in range(-3, 4):
                candidate = (i + i_shift, j + j_shift)
                if candidate not in active_set:
                    ghost_set.add(candidate)
    ghosts = sorted(ghost_set, key=lambda item: (item[1], item[0]))
    cart = list(active) + ghosts

    cart_i = np.asarray([item[0] for item in cart], dtype=np.int32)
    cart_j = np.asarray([item[1] for item in cart], dtype=np.int32)
    pinfo = np.zeros(len(cart), dtype=np.int32)
    pinfo[np.asarray(inner, dtype=np.int32) - 1] = 1
    pinfo[np.asarray(boundary, dtype=np.int32) - 1] = 2
    if ghosts:
        pinfo[len(active) :] = 3

    index_neighbor = cart_index_neighbor(cart_i, cart_j, size_neighbor=2)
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
    index_neighbor = cart_index_neighbor(cart_i, cart_j, size_neighbor=2)
    inner_indices = (np.flatnonzero(pinfo == 1) + 1).astype(np.int32)
    boundary_indices = (np.flatnonzero(pinfo == 2) + 1).astype(np.int32)
    ghost_indices = (np.flatnonzero(pinfo == 3) + 1).astype(np.int32)

    r = xmin + (cart_i.astype(np.float64) - 1.0) * spacing
    z = ymin + (cart_j.astype(np.float64) - 1.0) * spacing
    redblack_indices = redblack_indices_for_topology(cart_i, cart_j, pinfo)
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
    }


def params_exclusion_polygon(numerical: dict[str, object], *, flip_z: bool) -> tuple[np.ndarray, np.ndarray] | None:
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
) -> list[tuple[int, int]]:
    i_values = np.arange(1, nx_f + 1, dtype=np.int32)
    j_values = np.arange(1, ny_f + 1, dtype=np.int32)
    grid_i, grid_j = np.meshgrid(i_values, j_values, indexing="ij")
    r = xmin + (grid_i.astype(np.float64) - 1.0) * spacing
    z = ymin + (grid_j.astype(np.float64) - 1.0) * spacing
    include = np.zeros(grid_i.shape, dtype=bool)
    for j_s in (-1, 0, 1):
        for i_s in (-1, 0, 1):
            district = district_for_points(
                reference,
                r + 0.5 * i_s * spacing,
                z + 0.5 * j_s * spacing,
                rho_min=rho_min,
                exclusion_polygon=exclusion_polygon,
            )
            include |= points_inside(district, extend_beyond_wall=extend_beyond_wall)
    if not np.any(include):
        raise ValueError("generated PARALLAX mesh has no active points")
    return [
        (int(i), int(j))
        for j in range(1, ny_f + 1)
        for i in range(1, nx_f + 1)
        if bool(include[i - 1, j - 1])
    ]


def district_for_points(
    reference: NumericalEquilibriumReference,
    r: np.ndarray,
    z: np.ndarray,
    *,
    rho_min: float,
    exclusion_polygon: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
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


def point_inside(district: int, *, extend_beyond_wall: bool) -> bool:
    if district in (DISTRICT_CLOSED, DISTRICT_SOL, DISTRICT_PRIVFLUX):
        return True
    if district in (DISTRICT_WALL, DISTRICT_DOME):
        return bool(extend_beyond_wall)
    return False


def points_inside(district: np.ndarray, *, extend_beyond_wall: bool) -> np.ndarray:
    inside = np.isin(district, [DISTRICT_CLOSED, DISTRICT_SOL, DISTRICT_PRIVFLUX])
    if extend_beyond_wall:
        inside |= np.isin(district, [DISTRICT_WALL, DISTRICT_DOME])
    return inside


def cart_index_neighbor(cart_i: np.ndarray, cart_j: np.ndarray, *, size_neighbor: int) -> np.ndarray:
    lookup = {(int(i), int(j)): idx for idx, (i, j) in enumerate(zip(cart_i, cart_j, strict=True), start=1)}
    width = 2 * size_neighbor + 1
    out = np.zeros((cart_i.size, width, width), dtype=np.int32)
    for row, (i, j) in enumerate(zip(cart_i, cart_j, strict=True)):
        for i_shift in range(-size_neighbor, size_neighbor + 1):
            for j_shift in range(-size_neighbor, size_neighbor + 1):
                out[row, j_shift + size_neighbor, i_shift + size_neighbor] = lookup.get(
                    (int(i) + i_shift, int(j) + j_shift),
                    0,
                )
    return out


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
    inv_sqrt2 = np.sqrt(2.0) / 2.0
    r = xmin + (cart_i.astype(np.float64) - 1.0) * spacing
    z = ymin + (cart_j.astype(np.float64) - 1.0) * spacing
    district = district_for_points(reference, r, z, rho_min=rho_min, exclusion_polygon=exclusion_polygon)
    out = np.asarray(district, dtype=np.int32).copy()

    for idx0 in np.flatnonzero(pinfo == 1):
        if not point_inside(int(out[idx0]), extend_beyond_wall=extend_beyond_wall):
            nbx, nby = normal_to_boundary(index_neighbor, pinfo, int(idx0))
            norm = np.sqrt(float(nbx * nbx + nby * nby))
            shifted = district_for_points(
                reference,
                np.asarray(r[idx0] + nbx / norm * spacing * inv_sqrt2),
                np.asarray(z[idx0] + nby / norm * spacing * inv_sqrt2),
                rho_min=rho_min,
                exclusion_polygon=exclusion_polygon,
            ).item()
            out[idx0] = int(shifted)

    for idx0 in np.flatnonzero(pinfo == 2):
        if point_inside(int(out[idx0]), extend_beyond_wall=extend_beyond_wall):
            nbx, nby = normal_to_boundary(index_neighbor, pinfo, int(idx0))
            norm = np.sqrt(float(nbx * nbx + nby * nby))
            shifted = district_for_points(
                reference,
                np.asarray(r[idx0] - nbx / norm * spacing * inv_sqrt2),
                np.asarray(z[idx0] - nby / norm * spacing * inv_sqrt2),
                rho_min=rho_min,
                exclusion_polygon=exclusion_polygon,
            ).item()
            out[idx0] = int(shifted)
    return out


def normal_to_boundary(index_neighbor: np.ndarray, pinfo: np.ndarray, idx0: int) -> tuple[int, int]:
    disc = np.zeros((3, 3), dtype=np.int32)
    for i_shift in (-1, 0, 1):
        for j_shift in (-1, 0, 1):
            neighbor = int(index_neighbor[idx0, j_shift + 2, i_shift + 2])
            if neighbor == 0:
                value = 0
            else:
                point_type = int(pinfo[neighbor - 1])
                if point_type == 1:
                    value = 2
                elif point_type == 2:
                    value = 1
                else:
                    value = 0
            disc[j_shift + 1, i_shift + 1] = value
    nbx = int(disc[1, 2] - disc[1, 0])
    nby = int(disc[2, 1] - disc[0, 1])
    if nbx == 0 and nby == 0:
        raise RuntimeError(f"boundary normal could not be determined for mesh point {idx0 + 1}")
    return nbx, nby


def patch_boundary_points(pinfo: np.ndarray, index_neighbor: np.ndarray) -> np.ndarray:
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
    inner0 = np.flatnonzero(pinfo == 1)
    red = inner0[((cart_i[inner0] + cart_j[inner0]) % 2) == 0] + 1
    black = inner0[((cart_i[inner0] + cart_j[inner0]) % 2) == 1] + 1
    boundary = np.flatnonzero(pinfo == 2) + 1
    ghost = np.flatnonzero(pinfo == 3) + 1
    return np.concatenate((red, black, boundary, ghost)).astype(np.int32)
