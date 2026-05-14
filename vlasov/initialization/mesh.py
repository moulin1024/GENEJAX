"""Equilibrium-domain mesh loading for Vlasov initialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from .types import EquilibriumMesh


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
    active_mask: np.ndarray,
    ghost_mask: np.ndarray,
    metadata: dict[str, Any],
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
    if active_mask.shape != (r.size, z.size):
        raise ValueError("active_mask shape must be (len(r), len(z))")
    if rho.shape != active_mask.shape:
        raise ValueError("rho shape must match active_mask")
    if ghost_mask.shape != active_mask.shape:
        raise ValueError("ghost_mask shape must match active_mask")
    if district is not None and district.shape != active_mask.shape:
        raise ValueError("district shape must match active_mask")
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
    if np.any(active_mask & ghost_mask):
        raise ValueError("active and ghost masks overlap")

    included_mask = active_mask | ghost_mask
    point_i, point_j = np.nonzero(included_mask)
    active_points = np.nonzero(active_mask[point_i, point_j])[0].astype(np.int64)
    ghost_points = np.nonzero(ghost_mask[point_i, point_j])[0].astype(np.int64)
    boundary_mask = active_boundary_mask(active_mask)
    boundary_points = np.nonzero(boundary_mask[point_i, point_j])[0].astype(np.int64)
    inner_points = np.nonzero(active_mask[point_i, point_j] & ~boundary_mask[point_i, point_j])[0].astype(np.int64)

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
        active_points=active_points,
        ghost_points=ghost_points,
        boundary_points=boundary_points,
        inner_points=inner_points,
        spacing_r=uniform_spacing(r, "r"),
        spacing_z=uniform_spacing(z, "z"),
        metadata=metadata,
    )


def mesh_from_domain(path: Path, domain: dict[str, Any]) -> EquilibriumMesh:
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
        active_mask=np.asarray(domain["active_mask"], dtype=bool),
        ghost_mask=np.asarray(domain["ghost_mask"], dtype=bool),
        metadata=dict(domain.get("metadata", {})),
    )


def load_equilibrium_mesh(path: Path) -> EquilibriumMesh:
    path = Path(path)
    with h5py.File(path, "r") as h5:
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
            active_mask=np.asarray(h5["active_mask"], dtype=bool),
            ghost_mask=np.asarray(h5["ghost_mask"], dtype=bool),
            metadata=read_metadata(h5),
        )
