"""Adapt an equilibrium-domain HDF5 mask mesh to the paccx_py mesh interface."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import h5py
import numpy as np

from paccx_py.field_eq import PINFO_BOUNDARY, PINFO_GHOST, PINFO_INNER


DISTRICT_WALL = 817


def _read_metadata(h5: h5py.File) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if "metadata_json" in h5:
        raw = h5["metadata_json"][()]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        metadata.update(json.loads(str(raw)))
    for key, value in h5.attrs.items():
        metadata.setdefault(key, value.item() if hasattr(value, "item") else value)
    return metadata


def _uniform_spacing(axis: np.ndarray, name: str) -> float:
    axis = np.asarray(axis, dtype=np.float64)
    diffs = np.diff(axis)
    if axis.ndim != 1 or axis.size < 2 or np.any(diffs <= 0.0):
        raise ValueError(f"{name} axis must be a strictly increasing 1D array.")
    spacing = float(np.mean(diffs))
    if not np.allclose(diffs, spacing, rtol=1.0e-10, atol=1.0e-13):
        raise ValueError(f"{name} axis is not uniformly spaced.")
    return spacing


def _neighbor_connectivity(
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    *,
    size_neighbor: int,
) -> np.ndarray:
    n_points = int(cart_i.size)
    width = 2 * int(size_neighbor) + 1
    imin = int(cart_i.min())
    imax = int(cart_i.max())
    jmin = int(cart_j.min())
    jmax = int(cart_j.max())

    lut = np.zeros((jmax - jmin + 1, imax - imin + 1), dtype=np.int32)
    lut[cart_j - jmin, cart_i - imin] = np.arange(1, n_points + 1, dtype=np.int32)

    shifts = np.arange(-size_neighbor, size_neighbor + 1, dtype=np.int32)
    gi = cart_i[:, None, None] + shifts[None, None, :]
    gj = cart_j[:, None, None] + shifts[None, :, None]
    gi_full = np.broadcast_to(gi, (n_points, width, width))
    gj_full = np.broadcast_to(gj, (n_points, width, width))
    valid = (gi_full >= imin) & (gi_full <= imax) & (gj_full >= jmin) & (gj_full <= jmax)

    index_neighbor = np.zeros((n_points, width, width), dtype=np.int32)
    index_neighbor[valid] = lut[gj_full[valid] - jmin, gi_full[valid] - imin]
    return index_neighbor


def _active_boundary_mask(active: np.ndarray) -> np.ndarray:
    padded = np.pad(active, 1, mode="constant", constant_values=False)
    center = padded[1:-1, 1:-1]
    direct_neighbors_active = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return center & ~direct_neighbors_active


def load_equilibrium_domain_as_paccx_mesh(
    path: Path,
    *,
    size_neighbor: int = 2,
    spacing_rtol: float = 5.0e-3,
) -> SimpleNamespace:
    """Load ``equilibrium_domain.h5`` as a paccx-compatible mesh object.

    The conversion maps:

    * active nodes with all four active direct neighbours -> ``PINFO_INNER``
    * active nodes touching the mask boundary -> ``PINFO_BOUNDARY``
    * ghost nodes -> ``PINFO_GHOST``

    Only ``active_mask | ghost_mask`` points are included in the paccx mesh.
    """
    path = Path(path)
    with h5py.File(path, "r") as h5:
        r = np.asarray(h5["r"], dtype=np.float64)
        z = np.asarray(h5["z"], dtype=np.float64)
        active = np.asarray(h5["active_mask"], dtype=bool)
        ghost = np.asarray(h5["ghost_mask"], dtype=bool)
        district_grid = np.asarray(h5["district"], dtype=np.int32) if "district" in h5 else None
        metadata = _read_metadata(h5)

    return build_paccx_mesh_from_arrays(
        r=r,
        z=z,
        active=active,
        ghost=ghost,
        district_grid=district_grid,
        metadata=metadata,
        size_neighbor=size_neighbor,
        spacing_rtol=spacing_rtol,
    )


def build_paccx_mesh_from_arrays(
    *,
    r: np.ndarray,
    z: np.ndarray,
    active: np.ndarray,
    ghost: np.ndarray,
    district_grid: np.ndarray | None,
    metadata: dict[str, Any],
    size_neighbor: int = 2,
    spacing_rtol: float = 5.0e-3,
) -> SimpleNamespace:
    if active.shape != (r.size, z.size) or ghost.shape != active.shape:
        raise ValueError("active_mask and ghost_mask must have shape (len(r), len(z)).")
    if np.any(active & ghost):
        raise ValueError("active_mask and ghost_mask overlap.")

    dr = _uniform_spacing(r, "r")
    dz = _uniform_spacing(z, "z")
    spacing = 0.5 * (dr + dz)
    rel_diff = abs(dr - dz) / max(abs(spacing), 1.0e-300)
    if rel_diff > spacing_rtol:
        raise ValueError(
            f"paccx assumes dx == dy, but dr={dr:.16e}, dz={dz:.16e} "
            f"(relative difference {rel_diff:.3e})."
        )

    included = active | ghost
    grid_i, grid_j = np.nonzero(included)
    cart_i = (grid_i + 1).astype(np.int32)
    cart_j = (grid_j + 1).astype(np.int32)
    index_neighbor = _neighbor_connectivity(cart_i, cart_j, size_neighbor=int(size_neighbor))

    local_active = active[grid_i, grid_j]
    local_boundary = _active_boundary_mask(active)[grid_i, grid_j]
    local_ghost = ghost[grid_i, grid_j]

    pinfo = np.zeros(cart_i.size, dtype=np.int32)
    pinfo[local_active & ~local_boundary] = PINFO_INNER
    pinfo[local_active & local_boundary] = PINFO_BOUNDARY
    pinfo[local_ghost] = PINFO_GHOST
    if np.any(pinfo == 0):
        raise RuntimeError("unclassified points found while building paccx mesh.")

    inner_indices = (np.nonzero(pinfo == PINFO_INNER)[0] + 1).astype(np.int32)
    boundary_indices = (np.nonzero(pinfo == PINFO_BOUNDARY)[0] + 1).astype(np.int32)
    ghost_indices = (np.nonzero(pinfo == PINFO_GHOST)[0] + 1).astype(np.int32)

    if district_grid is None:
        district = np.full(cart_i.size, DISTRICT_WALL, dtype=np.int32)
    else:
        district = np.asarray(district_grid[grid_i, grid_j], dtype=np.int32)
        district[pinfo == PINFO_BOUNDARY] = DISTRICT_WALL

    mesh = SimpleNamespace(
        lvl=1,
        lvst=1,
        spacing_f=float(spacing),
        spacing_c=float(spacing),
        size_neighbor=int(size_neighbor),
        size_ghost_layer=int(metadata.get("ghost_layers", 0)),
        xmin=float(r[0]),
        ymin=float(z[0]),
        nx_f=int(r.size),
        ny_f=int(z.size),
        cart_i=cart_i,
        cart_j=cart_j,
        pinfo=pinfo,
        district=district,
        inner_indices=inner_indices,
        boundary_indices=boundary_indices,
        ghost_indices=ghost_indices,
        index_neighbor=index_neighbor,
        n_points=int(cart_i.size),
        n_points_inner=int(inner_indices.size),
        n_points_boundary=int(boundary_indices.size),
        n_points_ghost=int(ghost_indices.size),
        metadata=metadata,
    )
    return mesh


def equilibrium_mesh_as_paccx_mesh(
    mesh: Any,
    *,
    size_neighbor: int = 2,
    spacing_rtol: float = 5.0e-3,
) -> SimpleNamespace:
    district_grid = np.full(mesh.active_mask.shape, DISTRICT_WALL, dtype=np.int32)
    district_grid[mesh.point_i, mesh.point_j] = np.asarray(mesh.point_district, dtype=np.int32)
    out = build_paccx_mesh_from_arrays(
        r=np.asarray(mesh.r, dtype=np.float64),
        z=np.asarray(mesh.z, dtype=np.float64),
        active=np.asarray(mesh.active_mask, dtype=bool),
        ghost=np.asarray(mesh.ghost_mask, dtype=bool),
        district_grid=district_grid,
        metadata=dict(mesh.metadata),
        size_neighbor=size_neighbor,
        spacing_rtol=spacing_rtol,
    )
    point_alpha = getattr(mesh, "point_immersed_alpha", None)
    if point_alpha is not None:
        point_alpha = np.asarray(point_alpha, dtype=np.float64)
        if point_alpha.shape[0] == out.n_points:
            out.immersed_dirichlet_alpha_by_boundary = point_alpha[
                np.asarray(out.boundary_indices, dtype=np.int64) - 1
            ]
    point_distance = getattr(mesh, "point_immersed_boundary_distance", None)
    if point_distance is not None:
        point_distance = np.asarray(point_distance, dtype=np.float64)
        if point_distance.shape[0] == out.n_points:
            out.immersed_boundary_distance_by_boundary = point_distance[
                np.asarray(out.boundary_indices, dtype=np.int64) - 1
            ]
    return out
