"""Build regular solve-domain grids from numerical 2D equilibria."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

_cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
(_cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

# Matplotlib reads cache directories at import time.
from matplotlib.path import Path as MplPath  # noqa: E402
from scipy.interpolate import RegularGridInterpolator  # noqa: E402

from .types import (  # noqa: E402
    DISTRICT_CLOSED,
    DISTRICT_CORE,
    DISTRICT_DOME,
    DISTRICT_OUT,
    DISTRICT_PRIVFLUX,
    DISTRICT_SOL,
    DISTRICT_WALL,
    SOLVED_DISTRICTS,
    DomainGrid,
    NumericalEquilibrium2D,
)


def _freeze_metadata(metadata: dict[str, Any]) -> tuple[tuple[str, Any], ...]:
    return tuple(sorted(metadata.items(), key=lambda item: item[0]))


def polygon_mask(points: np.ndarray, polygon: np.ndarray | None, *, invert: bool = False) -> np.ndarray:
    """Return a point-in-polygon mask, or all true when no polygon is present."""

    if polygon is None:
        return np.ones(points.shape[0], dtype=bool)
    inside = MplPath(np.asarray(polygon, dtype=np.float64)).contains_points(
        np.asarray(points, dtype=np.float64),
        radius=1.0e-12,
    )
    return ~inside if invert else inside


def psi_interpolator(eq: NumericalEquilibrium2D) -> RegularGridInterpolator:
    """Build a ``psi(Z, R)`` interpolator for the source equilibrium grid."""

    return RegularGridInterpolator(
        (eq.z_src, eq.r_src),
        eq.psi_zr,
        bounds_error=False,
        fill_value=np.nan,
    )


def sample_psi(eq: NumericalEquilibrium2D, r: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Sample ``psi`` at matching R/Z arrays."""

    r_arr = np.asarray(r, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    if r_arr.shape != z_arr.shape:
        raise ValueError(f"r and z shapes differ: {r_arr.shape} vs {z_arr.shape}")
    points_zr = np.column_stack((z_arr.ravel(), r_arr.ravel()))
    return psi_interpolator(eq)(points_zr).reshape(r_arr.shape)


def rho_from_psi(eq: NumericalEquilibrium2D, psi: np.ndarray) -> np.ndarray:
    rho_squared = (np.asarray(psi, dtype=np.float64) - eq.psi_axis) / (
        eq.psi_separatrix - eq.psi_axis
    )
    return np.sqrt(np.maximum(rho_squared, 0.0))


def grid_from_spacing(
    eq: NumericalEquilibrium2D,
    spacing: float,
    ghost_layers: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a uniform R/Z grid covering ``Grid_limits`` plus ghost padding."""

    if spacing <= 0.0:
        raise ValueError("spacing must be positive")
    if ghost_layers < 0:
        raise ValueError("ghost_layers must be non-negative")

    limits = eq.grid_limits
    rmin = limits.grid_rmin - ghost_layers * spacing
    rmax = limits.grid_rmax + ghost_layers * spacing
    zmin = limits.grid_zmin - ghost_layers * spacing
    zmax = limits.grid_zmax + ghost_layers * spacing
    nr = int(np.ceil((rmax - rmin) / spacing)) + 1
    nz = int(np.ceil((zmax - zmin) / spacing)) + 1
    return (
        rmin + spacing * np.arange(nr, dtype=np.float64),
        zmin + spacing * np.arange(nz, dtype=np.float64),
    )


def ghost_node_mask(active: np.ndarray, layers: int) -> np.ndarray:
    """Dilate active nodes by ``layers`` and return only the surrounding ghosts."""

    if layers < 0:
        raise ValueError("ghost_layers must be non-negative")
    active = np.asarray(active, dtype=bool)
    if layers == 0:
        return np.zeros_like(active, dtype=bool)

    padded = np.pad(active, layers, mode="constant", constant_values=False)
    expanded = np.zeros_like(active, dtype=bool)
    nr, nz = active.shape
    for di in range(-layers, layers + 1):
        for dj in range(-layers, layers + 1):
            expanded |= padded[
                layers + di : layers + di + nr,
                layers + dj : layers + dj + nz,
            ]
    return expanded & ~active


def classify_districts(
    eq: NumericalEquilibrium2D,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    *,
    require_vessel: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Classify a regular grid into GENEX-style region/district codes."""

    rr, zz = np.meshgrid(r_grid, z_grid, indexing="ij")
    points = np.column_stack((rr.ravel(), zz.ravel()))
    psi = sample_psi(eq, rr, zz)
    rho = rho_from_psi(eq, psi)

    limits = eq.grid_limits
    in_box = (
        (points[:, 0] >= limits.grid_rmin)
        & (points[:, 0] <= limits.grid_rmax)
        & (points[:, 1] >= limits.grid_zmin)
        & (points[:, 1] <= limits.grid_zmax)
    )
    allowed_by_exclusion = polygon_mask(
        points,
        eq.exclusion_polygon,
        invert=eq.exclusion_polygon_invert,
    )
    in_vessel = polygon_mask(points, eq.vessel_polygon, invert=eq.vessel_polygon_invert)

    geometric = (in_box & allowed_by_exclusion).reshape(rr.shape)
    if require_vessel:
        geometric &= in_vessel.reshape(rr.shape)
    geometric &= np.isfinite(psi)

    district = np.full(rr.shape, DISTRICT_OUT, dtype=np.int16)
    district[geometric & (rho < eq.rho_min)] = DISTRICT_CORE
    district[geometric & (rho >= eq.rho_min) & (rho < 1.0)] = DISTRICT_CLOSED
    district[geometric & (rho >= 1.0) & (rho <= eq.rho_max)] = DISTRICT_SOL
    district[geometric & (rho > eq.rho_max)] = DISTRICT_WALL

    for region in eq.flux_regions:
        inside = MplPath(region.polygon).contains_points(points, radius=1.0e-12).reshape(rr.shape)
        if region.use_local_min:
            local_min = max(region.local_rho_min, eq.rho_min)
            private = geometric & inside & (rho > local_min) & (rho < eq.rho_max)
            dome = geometric & inside & ~private
            district[private] = DISTRICT_PRIVFLUX
            district[dome] = DISTRICT_DOME
        if region.use_local_max:
            local_max = min(region.local_rho_max, eq.rho_max)
            private = geometric & inside & (rho > eq.rho_min) & (rho < local_max)
            dome = geometric & inside & ~private
            district[private] = DISTRICT_PRIVFLUX
            district[dome] = DISTRICT_DOME

    return district, rho, psi


def build_domain_grid(
    eq: NumericalEquilibrium2D,
    *,
    spacing: float,
    ghost_layers: int = 2,
    require_vessel: bool = True,
) -> DomainGrid:
    """Build the regular solve-domain grid for a numerical 2D equilibrium."""

    r, z = grid_from_spacing(eq, spacing, ghost_layers)
    rr, zz = np.meshgrid(r, z, indexing="ij")
    district, rho, psi = classify_districts(eq, r, z, require_vessel=require_vessel)
    unclipped_district, _, _ = classify_districts(eq, r, z, require_vessel=False)

    points = np.column_stack((rr.ravel(), zz.ravel()))
    in_vessel = polygon_mask(points, eq.vessel_polygon, invert=eq.vessel_polygon_invert).reshape(
        rr.shape
    )
    target_mask = (~in_vessel) & np.isin(unclipped_district, [DISTRICT_SOL, DISTRICT_PRIVFLUX])

    active = np.isin(district, SOLVED_DISTRICTS)
    ghost = ghost_node_mask(active, ghost_layers)
    computational = active | ghost

    metadata = {
        "schema": "genejax.domain_grid.v1",
        "spacing": float(spacing),
        "ghost_layers": int(ghost_layers),
        "require_vessel": bool(require_vessel),
        "nr": int(r.size),
        "nz": int(z.size),
        "r_min": float(r[0]),
        "r_max": float(r[-1]),
        "z_min": float(z[0]),
        "z_max": float(z[-1]),
        "active_nodes": int(np.count_nonzero(active)),
        "ghost_nodes": int(np.count_nonzero(ghost)),
        "computational_nodes": int(np.count_nonzero(computational)),
        "target_nodes": int(np.count_nonzero(target_mask)),
        "source_equilibrium": dict(eq.metadata).get("source_path", ""),
    }
    return DomainGrid(
        r=r,
        z=z,
        rr=rr,
        zz=zz,
        psi=psi,
        rho=rho,
        district=district,
        active_mask=active,
        ghost_mask=ghost,
        computational_mask=computational,
        target_mask=target_mask,
        metadata=_freeze_metadata(metadata),
    )
