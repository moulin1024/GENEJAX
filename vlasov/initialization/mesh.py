"""Equilibrium-domain mesh loading for Vlasov initialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .types import EquilibriumMesh


STATIC_GEOMETRY_FIELD_NAMES = (
    "dabsBdx",
    "dabsBdy",
    "dabsBdz",
    "normb_R",
    "normb_Z",
    "inv_g",
    "dgyxdy_over_g",
    "dgyzdy_over_g",
    "dgyxdz_over_g",
    "dgyzdx_over_g",
)

SMOOTH_BOUNDARY_FIELD_NAMES = (
    "smooth_divertor_boundary",
    "smooth_exclusion_boundary",
)

NOT_BUF_ZONE = 0
BUF_ZONE_BOUNDARY_IN = 1
BUF_ZONE_BOUNDARY_OUT = 2
BUF_ZONE_AXIS = 3
BUF_ZONE_PARCON = 4


def read_metadata(h5: h5py.File) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    if "metadata_json" in h5:
        raw = h5["metadata_json"][()]
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        metadata.update(json.loads(str(raw)))
    for key, value in h5.attrs.items():
        metadata.setdefault(key, value.item() if hasattr(value, "item") else value)
    return metadata


def uniform_spacing(axis: np.ndarray, name: str) -> float:
    axis = np.asarray(axis, dtype=np.float64)
    if axis.ndim != 1 or axis.size < 2:
        raise ValueError(f"{name} axis must have at least two points")
    diffs = np.diff(axis)
    spacing = float(np.mean(diffs))
    if np.any(diffs <= 0.0) or not np.allclose(diffs, spacing, rtol=1.0e-10, atol=1.0e-13):
        raise ValueError(f"{name} axis must be uniformly spaced and increasing")
    return spacing


def active_boundary_mask(active: np.ndarray) -> np.ndarray:
    padded = np.pad(active, 1, mode="constant", constant_values=False)
    direct_neighbors_active = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return active & ~direct_neighbors_active


def _ray_segment_distance(origin: np.ndarray, direction: np.ndarray, curve: np.ndarray) -> float:
    """Return smallest positive ray/closed-polyline intersection distance."""

    pts = np.asarray(curve, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 2:
        return float("nan")
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack((pts, pts[0]))
    seg_a = pts[:-1]
    seg_b = pts[1:]
    seg = seg_b - seg_a
    rel = seg_a - origin[None, :]
    cross = direction[0] * seg[:, 1] - direction[1] * seg[:, 0]
    valid = np.abs(cross) > 1.0e-14
    if not np.any(valid):
        return float("nan")
    relv = rel[valid]
    segv = seg[valid]
    crossv = cross[valid]
    t = (relv[:, 0] * segv[:, 1] - relv[:, 1] * segv[:, 0]) / crossv
    u = (relv[:, 0] * direction[1] - relv[:, 1] * direction[0]) / crossv
    hit = (t >= 0.0) & (u >= -1.0e-12) & (u <= 1.0 + 1.0e-12)
    if not np.any(hit):
        return float("nan")
    return float(np.min(t[hit]))


def _boundary_outward_direction(active_mask: np.ndarray, i: int, j: int, dr: float, dz: float) -> np.ndarray | None:
    nr, nz = active_mask.shape
    vec = np.zeros(2, dtype=np.float64)
    for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ii = i + di
        jj = j + dj
        outside = ii < 0 or ii >= nr or jj < 0 or jj >= nz or not bool(active_mask[ii, jj])
        if outside:
            vec += np.array([di * dr, dj * dz], dtype=np.float64)
    if np.linalg.norm(vec) == 0.0:
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di == 0 and dj == 0:
                    continue
                ii = i + di
                jj = j + dj
                outside = ii < 0 or ii >= nr or jj < 0 or jj >= nz or not bool(active_mask[ii, jj])
                if outside:
                    vec += np.array([di * dr, dj * dz], dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm == 0.0:
        return None
    return vec / norm


def build_immersed_boundary_geometry(
    *,
    active_mask: np.ndarray,
    included_mask: np.ndarray,
    point_i: np.ndarray,
    point_j: np.ndarray,
    point_r: np.ndarray,
    point_z: np.ndarray,
    boundary_points: np.ndarray,
    spacing_r: float,
    spacing_z: float,
    smooth_boundary_curves: tuple[np.ndarray, ...],
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-point immersed Dirichlet geometry from smooth boundaries.

    ``alpha`` is the outward distance to the fitted boundary divided by the
    local grid spacing. Points whose outward normal does not intersect a fitted
    boundary keep ``NaN`` so the field solver can use its configured fallback.
    """

    alpha = np.full(point_i.size, np.nan, dtype=np.float64)
    distance = np.full(point_i.size, np.nan, dtype=np.float64)
    if not smooth_boundary_curves:
        return alpha, distance
    spacing = 0.5 * (float(spacing_r) + float(spacing_z))
    for p in np.asarray(boundary_points, dtype=np.int64):
        i = int(point_i[p])
        j = int(point_j[p])
        direction = _boundary_outward_direction(active_mask, i, j, spacing_r, spacing_z)
        if direction is None:
            continue
        origin = np.array([point_r[p], point_z[p]], dtype=np.float64)
        hits = [
            _ray_segment_distance(origin, direction, curve)
            for curve in smooth_boundary_curves
            if curve is not None and np.asarray(curve).size
        ]
        finite_hits = [hit for hit in hits if np.isfinite(hit)]
        if not finite_hits:
            continue
        dist = min(finite_hits)
        if dist <= 2.0 * max(spacing_r, spacing_z):
            distance[p] = dist
            alpha[p] = dist / max(spacing, 1.0e-300)
    return alpha, distance


def build_neighbor_indices(included_mask: np.ndarray, point_i: np.ndarray, point_j: np.ndarray) -> np.ndarray:
    """Return GENEX-style neighbor_indices(-2:2,-2:2,i) with self fallback.

    Indices are 0-based point indices in the compressed Vlasov mesh.
    """
    point_lookup = np.full(included_mask.shape, -1, dtype=np.int32)
    point_lookup[point_i, point_j] = np.arange(point_i.size, dtype=np.int32)
    neighbors = np.empty((5, 5, point_i.size), dtype=np.int32)
    nr, nz = included_mask.shape
    for p, (i, j) in enumerate(zip(point_i, point_j, strict=True)):
        for oi, di in enumerate(range(-2, 3)):
            ii = int(i) + di
            for oj, dj in enumerate(range(-2, 3)):
                jj = int(j) + dj
                if 0 <= ii < nr and 0 <= jj < nz:
                    candidate = int(point_lookup[ii, jj])
                    neighbors[oi, oj, p] = candidate if candidate >= 0 else p
                else:
                    neighbors[oi, oj, p] = p
    return neighbors


def build_buffer_zone(
    *,
    active_mask: np.ndarray,
    included_mask: np.ndarray,
    point_i: np.ndarray,
    point_j: np.ndarray,
    point_r: np.ndarray,
    point_z: np.ndarray,
    point_rho: np.ndarray,
    point_district: np.ndarray,
    metadata: dict[str, Any],
    neighbor_indices: np.ndarray,
) -> np.ndarray:
    """Build the single-plane GENEX buffer-zone classification.

    This mirrors the non-MPI pieces of ``mesh_5d_s.initialize_buf_zone``:
    boundary buffer points are grown using the 5x5 RZ stencil, then classified
    as inner/outer by core district and rho center. Axis and parcon categories
    are represented by the GENEX integer codes; parcon is left for the mapping
    target-connectivity pass.
    """
    n_points = point_i.size
    active_points = np.nonzero(active_mask[point_i, point_j])[0]
    active_point_mask = np.zeros(n_points, dtype=bool)
    active_point_mask[active_points] = True
    compute_mask = active_point_mask
    size_neighbor = 2
    size_bndry = int(metadata.get("buf_zone_size", size_neighbor))
    n_iter = max(1, int(np.ceil(size_bndry / size_neighbor)))
    buf_zone_bndry = np.zeros(n_points, dtype=np.int16)
    for i_iter in range(1, n_iter + 1):
        radius = min(size_neighbor, size_bndry - (i_iter - 1) * size_neighbor)
        if radius <= 0:
            continue
        stencil = neighbor_indices[2 - radius : 2 + radius + 1, 2 - radius : 2 + radius + 1, :]
        for p in active_points:
            neighbor_idxs = stencil[:, :, p].ravel()
            if i_iter == 1:
                if np.any(~compute_mask[neighbor_idxs]):
                    buf_zone_bndry[p] = i_iter
            elif buf_zone_bndry[p] == 0 and np.any(buf_zone_bndry[neighbor_idxs] == i_iter - 1):
                buf_zone_bndry[p] = i_iter

    district_codes = metadata.get("district_codes", {})
    core_codes = {
        int(district_codes.get("core", 813)),
        int(district_codes.get("closed", 814)),
    }
    rho_min = float(metadata.get("rho_min", 0.0))
    rho_max = float(metadata.get("rho_max", 1.0))
    rho_center = 0.5 * (rho_min + rho_max)
    axis_r = float(metadata.get("magnetic_axis_r", np.nan))
    axis_z = float(metadata.get("magnetic_axis_z", 0.0))
    axis_threshold = float(metadata.get("buf_zone_size_axis", 0.0)) * max(
        float(metadata.get("dr", 0.0)),
        float(metadata.get("dz", 0.0)),
    )

    buf_zone = np.full(n_points, NOT_BUF_ZONE, dtype=np.int16)
    for p in active_points:
        if buf_zone_bndry[p] > 0:
            is_core = int(point_district[p]) in core_codes
            buf_zone[p] = BUF_ZONE_BOUNDARY_IN if is_core and point_rho[p] <= rho_center else BUF_ZONE_BOUNDARY_OUT
        elif np.isfinite(axis_r) and axis_threshold > 0.0:
            dist_to_axis = np.hypot(point_r[p] - axis_r, point_z[p] - axis_z)
            if dist_to_axis < axis_threshold:
                buf_zone[p] = BUF_ZONE_AXIS
    return buf_zone


def build_equilibrium_mesh(
    *,
    path: Path,
    r: np.ndarray,
    z: np.ndarray,
    rr: np.ndarray,
    zz: np.ndarray,
    rho: np.ndarray,
    psi_norm: np.ndarray | None,
    absB: np.ndarray | None,
    normb_tor_times_r: np.ndarray | None,
    curl_normb_y: np.ndarray | None,
    district: np.ndarray | None,
    target_mask: np.ndarray | None,
    active_mask: np.ndarray,
    ghost_mask: np.ndarray,
    metadata: dict[str, Any],
    dabsBdx: np.ndarray | None = None,
    dabsBdy: np.ndarray | None = None,
    dabsBdz: np.ndarray | None = None,
    normb_R: np.ndarray | None = None,
    normb_Z: np.ndarray | None = None,
    inv_g: np.ndarray | None = None,
    dgyxdy_over_g: np.ndarray | None = None,
    dgyzdy_over_g: np.ndarray | None = None,
    dgyxdz_over_g: np.ndarray | None = None,
    dgyzdx_over_g: np.ndarray | None = None,
    smooth_boundary_curves: tuple[np.ndarray, ...] = (),
) -> EquilibriumMesh:
    path = Path(path)
    r = np.asarray(r, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    rr = np.asarray(rr, dtype=np.float64)
    zz = np.asarray(zz, dtype=np.float64)
    rho = np.asarray(rho, dtype=np.float64)
    active_mask = np.asarray(active_mask, dtype=bool)
    ghost_mask = np.asarray(ghost_mask, dtype=bool)
    district = None if district is None else np.asarray(district, dtype=np.int16)
    target_mask = None if target_mask is None else np.asarray(target_mask, dtype=bool)
    if active_mask.shape != (r.size, z.size):
        raise ValueError("active_mask shape must be (len(r), len(z))")
    if rho.shape != active_mask.shape:
        raise ValueError("rho shape must match active_mask")
    if ghost_mask.shape != active_mask.shape:
        raise ValueError("ghost_mask shape must match active_mask")
    if district is not None and district.shape != active_mask.shape:
        raise ValueError("district shape must match active_mask")
    if target_mask is not None and target_mask.shape != active_mask.shape:
        raise ValueError("target_mask shape must match active_mask")
    required_fields = {
        "psi_norm": psi_norm,
        "absB": absB,
        "normb_tor_times_r": normb_tor_times_r,
        "curl_normb_y": curl_normb_y,
    }
    missing = [name for name, array in required_fields.items() if array is None]
    if missing:
        raise ValueError(
            f"{path} is missing required GENEX non-spectral geometry field(s): {', '.join(missing)}"
        )
    for name, array in required_fields.items():
        if array is not None and array.shape != active_mask.shape:
            raise ValueError(f"{name} shape must match active_mask")
    optional_static_fields = {
        "dabsBdx": dabsBdx,
        "dabsBdy": dabsBdy,
        "dabsBdz": dabsBdz,
        "normb_R": normb_R,
        "normb_Z": normb_Z,
        "inv_g": inv_g,
        "dgyxdy_over_g": dgyxdy_over_g,
        "dgyzdy_over_g": dgyzdy_over_g,
        "dgyxdz_over_g": dgyxdz_over_g,
        "dgyzdx_over_g": dgyzdx_over_g,
    }
    for name, array in optional_static_fields.items():
        if array is not None and np.asarray(array).shape != active_mask.shape:
            raise ValueError(f"{name} shape must match active_mask")
    if np.any(active_mask & ghost_mask):
        raise ValueError("active and ghost masks overlap")

    included_mask = active_mask | ghost_mask
    point_i, point_j = np.nonzero(included_mask)
    active_points = np.nonzero(active_mask[point_i, point_j])[0].astype(np.int64)
    ghost_points = np.nonzero(ghost_mask[point_i, point_j])[0].astype(np.int64)
    boundary_mask = active_boundary_mask(active_mask)
    boundary_points = np.nonzero(boundary_mask[point_i, point_j])[0].astype(np.int64)
    inner_points = np.nonzero(active_mask[point_i, point_j] & ~boundary_mask[point_i, point_j])[0].astype(np.int64)
    if target_mask is None:
        point_not_in_target = np.ones(point_i.size, dtype=np.int16)
    else:
        point_not_in_target = np.where(target_mask[included_mask], 0, 1).astype(np.int16)

    if district is None:
        point_district = np.zeros(point_i.size, dtype=np.int16)
        point_profile_rho = rho[included_mask].astype(np.float64)
    else:
        point_district = district[included_mask].astype(np.int16)
        district_codes = metadata.get("district_codes", {})
        outside_inner_codes = {
            int(district_codes.get("sol", 815)),
            int(district_codes.get("privflux", 816)),
            int(district_codes.get("wall", 817)),
            int(district_codes.get("dome", 818)),
            int(district_codes.get("out", 819)),
        }
        raw_point_rho = rho[included_mask].astype(np.float64)
        point_profile_rho = np.where(np.isin(point_district, list(outside_inner_codes)), 1.0, raw_point_rho)

    point_psi_norm = np.asarray(psi_norm[included_mask], dtype=np.float64)
    point_absB = np.asarray(absB[included_mask], dtype=np.float64)
    point_normb_tor_times_r = np.asarray(normb_tor_times_r[included_mask], dtype=np.float64)
    point_curl_normb_y = np.asarray(curl_normb_y[included_mask], dtype=np.float64)
    point_static_fields = {
        f"point_{name}": None if values is None else np.asarray(values[included_mask], dtype=np.float64)
        for name, values in optional_static_fields.items()
    }
    spacing_r = uniform_spacing(r, "r")
    spacing_z = uniform_spacing(z, "z")
    neighbor_indices = build_neighbor_indices(included_mask, point_i, point_j)
    point_immersed_alpha, point_immersed_boundary_distance = build_immersed_boundary_geometry(
        active_mask=active_mask,
        included_mask=included_mask,
        point_i=point_i,
        point_j=point_j,
        point_r=rr[included_mask].astype(np.float64),
        point_z=zz[included_mask].astype(np.float64),
        boundary_points=boundary_points,
        spacing_r=spacing_r,
        spacing_z=spacing_z,
        smooth_boundary_curves=tuple(
            np.asarray(curve, dtype=np.float64)
            for curve in smooth_boundary_curves
            if curve is not None and np.asarray(curve).size
        ),
    )
    buf_zone = build_buffer_zone(
        active_mask=active_mask,
        included_mask=included_mask,
        point_i=point_i,
        point_j=point_j,
        point_r=rr[included_mask].astype(np.float64),
        point_z=zz[included_mask].astype(np.float64),
        point_rho=rho[included_mask].astype(np.float64),
        point_district=point_district,
        metadata=metadata,
        neighbor_indices=neighbor_indices,
    )
    metadata = {
        **metadata,
        "buf_zone_codes": {
            "not": NOT_BUF_ZONE,
            "boundary_in": BUF_ZONE_BOUNDARY_IN,
            "boundary_out": BUF_ZONE_BOUNDARY_OUT,
            "axis": BUF_ZONE_AXIS,
            "parcon": BUF_ZONE_PARCON,
        },
        "neighbor_stencil": {"radius": 2, "axis_order": "dR,dZ,point", "index_base": 0},
        "immersed_boundary": {
            "available": bool(np.any(np.isfinite(point_immersed_alpha[boundary_points]))),
            "alpha_source": "smooth equilibrium boundary ray intersection",
            "fallback": "field_solve.immersed_dirichlet_alpha",
            "finite_boundary_points": int(np.count_nonzero(np.isfinite(point_immersed_alpha[boundary_points]))),
            "total_boundary_points": int(boundary_points.size),
        },
    }

    return EquilibriumMesh(
        path=path,
        r=r,
        z=z,
        rr=rr,
        zz=zz,
        active_mask=active_mask,
        ghost_mask=ghost_mask,
        boundary_mask=boundary_mask,
        included_mask=included_mask,
        point_i=point_i.astype(np.int32),
        point_j=point_j.astype(np.int32),
        point_r=rr[included_mask].astype(np.float64),
        point_z=zz[included_mask].astype(np.float64),
        point_rho=rho[included_mask].astype(np.float64),
        point_profile_rho=point_profile_rho,
        point_district=point_district,
        point_psi_norm=point_psi_norm,
        point_absB=point_absB,
        point_normb_tor_times_r=point_normb_tor_times_r,
        point_curl_normb_y=point_curl_normb_y,
        point_not_in_target=point_not_in_target,
        active_points=active_points,
        ghost_points=ghost_points,
        boundary_points=boundary_points,
        inner_points=inner_points,
        spacing_r=spacing_r,
        spacing_z=spacing_z,
        metadata=metadata,
        point_immersed_alpha=point_immersed_alpha,
        point_immersed_boundary_distance=point_immersed_boundary_distance,
        neighbor_indices=neighbor_indices,
        buf_zone=buf_zone,
        **point_static_fields,
    )


def mesh_from_domain(path: Path, domain: dict[str, Any]) -> EquilibriumMesh:
    static_kwargs = {
        name: np.asarray(domain[name], dtype=np.float64) if name in domain else None
        for name in STATIC_GEOMETRY_FIELD_NAMES
    }
    smooth_curves = tuple(
        np.asarray(domain[name], dtype=np.float64)
        for name in SMOOTH_BOUNDARY_FIELD_NAMES
        if name in domain and domain[name] is not None
    )
    return build_equilibrium_mesh(
        path=path,
        r=np.asarray(domain["r"], dtype=np.float64),
        z=np.asarray(domain["z"], dtype=np.float64),
        rr=np.asarray(domain["rr"], dtype=np.float64),
        zz=np.asarray(domain["zz"], dtype=np.float64),
        rho=np.asarray(domain["rho"], dtype=np.float64),
        psi_norm=np.asarray(domain["psi_norm"], dtype=np.float64) if "psi_norm" in domain else None,
        absB=np.asarray(domain["absB"], dtype=np.float64) if "absB" in domain else None,
        normb_tor_times_r=(
            np.asarray(domain["normb_tor_times_r"], dtype=np.float64)
            if "normb_tor_times_r" in domain
            else None
        ),
        curl_normb_y=np.asarray(domain["curl_normb_y"], dtype=np.float64) if "curl_normb_y" in domain else None,
        district=np.asarray(domain["district"], dtype=np.int16) if "district" in domain else None,
        target_mask=np.asarray(domain["target_mask"], dtype=bool) if "target_mask" in domain else None,
        active_mask=np.asarray(domain["active_mask"], dtype=bool),
        ghost_mask=np.asarray(domain["ghost_mask"], dtype=bool),
        metadata=dict(domain.get("metadata", {})),
        smooth_boundary_curves=smooth_curves,
        **static_kwargs,
    )


def load_equilibrium_mesh(path: Path) -> EquilibriumMesh:
    path = Path(path)
    with h5py.File(path, "r") as h5:
        static_kwargs = {
            name: np.asarray(h5[name], dtype=np.float64) if name in h5 else None
            for name in STATIC_GEOMETRY_FIELD_NAMES
        }
        smooth_curves = tuple(
            np.asarray(h5[name], dtype=np.float64)
            for name in SMOOTH_BOUNDARY_FIELD_NAMES
            if name in h5
        )
        return build_equilibrium_mesh(
            path=path,
            r=np.asarray(h5["r"], dtype=np.float64),
            z=np.asarray(h5["z"], dtype=np.float64),
            rr=np.asarray(h5["rr"], dtype=np.float64),
            zz=np.asarray(h5["zz"], dtype=np.float64),
            rho=np.asarray(h5["rho"], dtype=np.float64),
            psi_norm=np.asarray(h5["psi_norm"], dtype=np.float64) if "psi_norm" in h5 else None,
            absB=np.asarray(h5["absB"], dtype=np.float64) if "absB" in h5 else None,
            normb_tor_times_r=(
                np.asarray(h5["normb_tor_times_r"], dtype=np.float64)
                if "normb_tor_times_r" in h5
                else None
            ),
            curl_normb_y=np.asarray(h5["curl_normb_y"], dtype=np.float64) if "curl_normb_y" in h5 else None,
            district=np.asarray(h5["district"], dtype=np.int16) if "district" in h5 else None,
            target_mask=np.asarray(h5["target_mask"], dtype=bool) if "target_mask" in h5 else None,
            active_mask=np.asarray(h5["active_mask"], dtype=bool),
            ghost_mask=np.asarray(h5["ghost_mask"], dtype=bool),
            metadata=read_metadata(h5),
            smooth_boundary_curves=smooth_curves,
            **static_kwargs,
        )
