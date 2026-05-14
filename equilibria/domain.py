#!/usr/bin/env python3
"""Build Cartesian solve-region masks from a NetCDF equilibrium."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import netCDF4
import numpy as np
from scipy.interpolate import RegularGridInterpolator

_cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
(_cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

import matplotlib.pyplot as plt
from matplotlib.path import Path as MplPath


DISTRICT_CORE = 813
DISTRICT_CLOSED = 814
DISTRICT_SOL = 815
DISTRICT_PRIVFLUX = 816
DISTRICT_WALL = 817
DISTRICT_DOME = 818
DISTRICT_OUT = 819

DISTRICT_LABELS = {
    DISTRICT_CORE: "813 CORE: rho < rho_min, not solved",
    DISTRICT_CLOSED: "814 CLOSED: closed field lines, solved",
    DISTRICT_SOL: "815 SOL: scrape-off layer, solved",
    DISTRICT_PRIVFLUX: "816 PRIVFLUX: private flux, solved",
    DISTRICT_WALL: "817 WALL: outside rho_max, not solved",
    DISTRICT_DOME: "818 DOME: divertor dome, not solved",
    DISTRICT_OUT: "819 OUT: outside mask/grid, not solved",
}


@dataclass(frozen=True)
class FluxRegion:
    polygon: np.ndarray
    local_rho_min: float
    local_rho_max: float
    use_local_min: bool
    use_local_max: bool


@dataclass(frozen=True)
class EquilibriumData:
    r: np.ndarray
    z: np.ndarray
    psi: np.ndarray
    psi_axis: float
    psi_separatrix: float
    magnetic_axis_r: float
    axis_btor: float
    poloidal_field_factor: float
    rho_min: float
    rho_max: float
    grid_limits: dict[str, float]
    divertor_polygon: np.ndarray | None
    divertor_invert: bool
    exclusion_polygon: np.ndarray | None
    exclusion_invert: bool
    flux_regions: tuple[FluxRegion, ...]


def _attrs(group: netCDF4.Group) -> dict[str, Any]:
    return {name: group.getncattr(name) for name in group.ncattrs()}


def _read_polygon(group: netCDF4.Group) -> np.ndarray:
    return np.column_stack((
        np.asarray(group.variables["R_points"][:], dtype=float),
        np.asarray(group.variables["Z_points"][:], dtype=float),
    ))


def _optional_double_attr(attrs: dict[str, Any], corrected: str, legacy: str) -> float:
    if corrected in attrs:
        return float(attrs[corrected])
    return float(attrs[legacy])


def read_equilibrium(path: Path) -> EquilibriumData:
    with netCDF4.Dataset(path, "r") as ds:
        geom = ds.groups["Magnetic_geometry"]
        psi_limits_group = ds.groups["Psi_limits"]
        grid_limits_group = ds.groups["Grid_limits"]

        r = np.asarray(geom.variables["R"][:], dtype=float)
        z = np.asarray(geom.variables["Z"][:], dtype=float)
        psi = np.asarray(geom.variables["psi"][:], dtype=float)
        geom_attrs = _attrs(geom)
        psi_attrs = _attrs(psi_limits_group)
        grid_limits = {name: float(value) for name, value in _attrs(grid_limits_group).items()}

        divertor_polygon = None
        divertor_invert = False
        if "divertor_polygon" in ds.groups:
            group = ds.groups["divertor_polygon"]
            divertor_polygon = _read_polygon(group)
            divertor_invert = bool(int(group.getncattr("invert")))

        exclusion_polygon = None
        exclusion_invert = False
        if "exclusion_polygon" in ds.groups:
            group = ds.groups["exclusion_polygon"]
            exclusion_polygon = _read_polygon(group)
            exclusion_invert = bool(int(group.getncattr("invert")))

        flux_regions = []
        for group in psi_limits_group.groups.values():
            attrs = _attrs(group)
            flux_regions.append(
                FluxRegion(
                    polygon=_read_polygon(group),
                    local_rho_min=float(attrs.get("local_rho_min", 0.0)),
                    local_rho_max=float(attrs.get("local_rho_max", 0.0)),
                    use_local_min=bool(int(attrs.get("use_local_min", 0))),
                    use_local_max=bool(int(attrs.get("use_local_max", 0))),
                )
            )

    return EquilibriumData(
        r=r,
        z=z,
        psi=psi,
        psi_axis=float(psi_attrs["psi_axis"]),
        psi_separatrix=_optional_double_attr(psi_attrs, "psi_separatrix", "psi_seperatrix"),
        magnetic_axis_r=float(geom_attrs["magnetic_axis_R"]),
        axis_btor=abs(float(geom_attrs["axis_Btor"])),
        poloidal_field_factor=float(geom_attrs.get("poloidal_field_factor", 1.0)),
        rho_min=float(psi_attrs["rho_min"]),
        rho_max=float(psi_attrs["rho_max"]),
        grid_limits=grid_limits,
        divertor_polygon=divertor_polygon,
        divertor_invert=divertor_invert,
        exclusion_polygon=exclusion_polygon,
        exclusion_invert=exclusion_invert,
        flux_regions=tuple(flux_regions),
    )


def polygon_mask(points: np.ndarray, polygon: np.ndarray | None, *, invert: bool = False) -> np.ndarray:
    if polygon is None:
        return np.ones(points.shape[0], dtype=bool)
    inside = MplPath(polygon).contains_points(points, radius=1.0e-12)
    return ~inside if invert else inside


def _chaikin_closed_curve(polygon: np.ndarray | None, *, iterations: int = 2) -> np.ndarray | None:
    """Return a closed, piecewise-smooth boundary curve sampled from a polygon.

    This is intentionally conservative: it smooths the polygon used by the
    equilibrium file without changing the mask classification.  Sharp vessel
    features can be recovered later by lowering ``iterations`` or adding
    corner-preservation metadata.
    """

    if polygon is None:
        return None
    pts = np.asarray(polygon, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] < 3:
        return None
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    curve = pts.copy()
    for _ in range(max(0, int(iterations))):
        nxt = np.roll(curve, -1, axis=0)
        q = 0.75 * curve + 0.25 * nxt
        r = 0.25 * curve + 0.75 * nxt
        curve = np.empty((2 * curve.shape[0], 2), dtype=np.float64)
        curve[0::2] = q
        curve[1::2] = r
    return np.vstack((curve, curve[0]))


def ghost_node_mask(active: np.ndarray, layers: int) -> np.ndarray:
    if layers < 0:
        raise ValueError("ghost_layers must be non-negative")
    if layers == 0:
        return np.zeros_like(active, dtype=bool)
    padded = np.pad(active, layers, mode="constant", constant_values=False)
    expanded = np.zeros_like(active, dtype=bool)
    nx, ny = active.shape
    for di in range(-layers, layers + 1):
        for dj in range(-layers, layers + 1):
            expanded |= padded[
                layers + di : layers + di + nx,
                layers + dj : layers + dj + ny,
            ]
    return expanded & ~active


def classify_districts(
    eq: EquilibriumData,
    r_grid: np.ndarray,
    z_grid: np.ndarray,
    *,
    require_vessel: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    rr, zz = np.meshgrid(r_grid, z_grid, indexing="ij")
    points = np.column_stack((rr.ravel(), zz.ravel()))
    shape = rr.shape

    interpolator = RegularGridInterpolator(
        (eq.z, eq.r),
        eq.psi,
        bounds_error=False,
        fill_value=np.nan,
    )
    psi = interpolator(np.column_stack((points[:, 1], points[:, 0]))).reshape(shape)
    rho_squared = (psi - eq.psi_axis) / (eq.psi_separatrix - eq.psi_axis)
    rho = np.sqrt(np.maximum(rho_squared, 0.0))

    limits = eq.grid_limits
    in_box = (
        (points[:, 0] >= limits["grid_rmin"])
        & (points[:, 0] <= limits["grid_rmax"])
        & (points[:, 1] >= limits["grid_zmin"])
        & (points[:, 1] <= limits["grid_zmax"])
    )
    in_exclusion_allowed = polygon_mask(points, eq.exclusion_polygon, invert=eq.exclusion_invert)
    in_vessel = polygon_mask(points, eq.divertor_polygon, invert=eq.divertor_invert)
    geometric = (in_box & in_exclusion_allowed).reshape(shape)
    if require_vessel:
        geometric &= in_vessel.reshape(shape)
    geometric &= np.isfinite(psi)

    district = np.full(shape, DISTRICT_OUT, dtype=np.int16)
    district[geometric & (rho < eq.rho_min)] = DISTRICT_CORE
    district[geometric & (rho >= eq.rho_min) & (rho < 1.0)] = DISTRICT_CLOSED
    district[geometric & (rho >= 1.0) & (rho <= eq.rho_max)] = DISTRICT_SOL
    district[geometric & (rho > eq.rho_max)] = DISTRICT_WALL

    flat_points = points
    for region in eq.flux_regions:
        region_inside = MplPath(region.polygon).contains_points(flat_points, radius=1.0e-12).reshape(shape)
        if region.use_local_min:
            local_min = max(region.local_rho_min, eq.rho_min)
            in_private = geometric & region_inside & (rho > local_min) & (rho < eq.rho_max)
            in_dome = geometric & region_inside & ~in_private
            district[in_private] = DISTRICT_PRIVFLUX
            district[in_dome] = DISTRICT_DOME
        if region.use_local_max:
            local_max = min(region.local_rho_max, eq.rho_max)
            in_private = geometric & region_inside & (rho > eq.rho_min) & (rho < local_max)
            in_dome = geometric & region_inside & ~in_private
            district[in_private] = DISTRICT_PRIVFLUX
            district[in_dome] = DISTRICT_DOME

    return district, rho


def _canonical_equilibrium_fields(eq: EquilibriumData, r_grid: np.ndarray, z_grid: np.ndarray) -> dict[str, np.ndarray | float]:
    rr, zz = np.meshgrid(r_grid, z_grid, indexing="ij")
    points_zr = np.column_stack((zz.ravel(), rr.ravel()))

    psi_interpolator = RegularGridInterpolator(
        (eq.z, eq.r),
        eq.psi,
        bounds_error=False,
        fill_value=np.nan,
    )
    psi = psi_interpolator(points_zr).reshape(rr.shape)

    dpsi_dz, dpsi_dr = np.gradient(eq.psi, eq.z, eq.r, edge_order=2)
    dpsi_dr_interp = RegularGridInterpolator((eq.z, eq.r), dpsi_dr, bounds_error=False, fill_value=np.nan)
    dpsi_dz_interp = RegularGridInterpolator((eq.z, eq.r), dpsi_dz, bounds_error=False, fill_value=np.nan)
    psi_r = dpsi_dr_interp(points_zr).reshape(rr.shape)
    psi_z = dpsi_dz_interp(points_zr).reshape(rr.shape)

    safe_r = np.maximum(rr, 1.0e-12)
    b_r = -eq.poloidal_field_factor * psi_z / (2.0 * np.pi * safe_r)
    b_z = eq.poloidal_field_factor * psi_r / (2.0 * np.pi * safe_r)
    b_tor = eq.axis_btor * eq.magnetic_axis_r / safe_r
    abs_b = np.sqrt(b_r * b_r + b_z * b_z + b_tor * b_tor)
    normb_tor_times_r = b_tor / np.maximum(abs_b, 1.0e-300) * safe_r
    metric_fields = _genex_metric_fields(eq, rr, zz)

    psi_norm_fac = 2.0 * np.pi * eq.magnetic_axis_r * eq.magnetic_axis_r * eq.axis_btor
    return {
        "psi_norm": psi / psi_norm_fac,
        "absB": abs_b,
        "normb_tor_times_r": normb_tor_times_r,
        **metric_fields,
        "absB_max": float(np.nanmax(abs_b)),
        "psi_norm_fac": float(psi_norm_fac),
        "psi_lo": float(eq.psi_axis / psi_norm_fac),
        "psi_up": float(eq.psi_separatrix / psi_norm_fac),
    }


def _genex_metric_fields(eq: EquilibriumData, rr: np.ndarray, zz: np.ndarray) -> dict[str, np.ndarray]:
    """GENEX initialize_dB geometry fields for an axisymmetric numerical equilibrium."""

    safe_r = np.maximum(rr, 1.0e-12)
    h = 1.0e-5
    delta_phi = 2.0 * np.pi * 1.0e-6

    eq_psi_z, eq_psi_r = np.gradient(eq.psi, eq.z, eq.r, edge_order=2)
    psi_r_interp = RegularGridInterpolator((eq.z, eq.r), eq_psi_r, bounds_error=False, fill_value=np.nan)
    psi_z_interp = RegularGridInterpolator((eq.z, eq.r), eq_psi_z, bounds_error=False, fill_value=np.nan)

    def cyl_field(r_val: np.ndarray, z_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts = np.column_stack((np.asarray(z_val).ravel(), np.asarray(r_val).ravel()))
        shape = np.asarray(r_val).shape
        r_safe = np.maximum(np.asarray(r_val, dtype=np.float64), 1.0e-12)
        pr = psi_r_interp(pts).reshape(shape)
        pz = psi_z_interp(pts).reshape(shape)
        br = -eq.poloidal_field_factor * pz / (2.0 * np.pi * r_safe)
        bz = eq.poloidal_field_factor * pr / (2.0 * np.pi * r_safe)
        btor = eq.axis_btor * eq.magnetic_axis_r / r_safe
        abs_b = np.sqrt(br * br + bz * bz + btor * btor)
        return br, bz, btor, abs_b

    def norm_cart(xc: np.ndarray, yc: np.ndarray, zc: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        cyl_r = np.maximum(np.sqrt(xc * xc + yc * yc), 1.0e-12)
        br, bz, btor, abs_b = cyl_field(cyl_r, zc)
        bx = (xc * br - yc * btor) / (cyl_r * abs_b)
        by = (yc * br + xc * btor) / (cyl_r * abs_b)
        bzc = bz / abs_b
        return bx, by, bzc

    def abs_b_at(r_val: np.ndarray, z_val: np.ndarray) -> np.ndarray:
        return cyl_field(r_val, z_val)[3]

    def trace_rk4(r0: np.ndarray, z0: np.ndarray, dphi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        def rhs(r_val: np.ndarray, z_val: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            br, bz, btor, abs_b = cyl_field(r_val, z_val)
            safe_btor = np.where(np.abs(btor) > 1.0e-300, btor, np.copysign(1.0e-300, btor))
            dr_dphi = r_val * br / safe_btor
            dz_dphi = r_val * bz / safe_btor
            ds_dphi = r_val * abs_b / np.abs(safe_btor)
            return dr_dphi, dz_dphi, ds_dphi

        k1r, k1z, k1s = rhs(r0, z0)
        k2r, k2z, k2s = rhs(r0 + 0.5 * dphi * k1r, z0 + 0.5 * dphi * k1z)
        k3r, k3z, k3s = rhs(r0 + 0.5 * dphi * k2r, z0 + 0.5 * dphi * k2z)
        k4r, k4z, k4s = rhs(r0 + dphi * k3r, z0 + dphi * k3z)
        r1 = r0 + dphi * (k1r + 2.0 * k2r + 2.0 * k3r + k4r) / 6.0
        z1 = z0 + dphi * (k1z + 2.0 * k2z + 2.0 * k3z + k4z) / 6.0
        ds = np.abs(dphi * (k1s + 2.0 * k2s + 2.0 * k3s + k4s) / 6.0)
        return r1, z1, ds

    normb_r, normb_tor, normb_z = norm_cart(safe_r, np.zeros_like(safe_r), zz)
    g = np.abs(normb_tor)
    inv_g = 1.0 / np.maximum(g, 1.0e-300)

    dabsBdx = (abs_b_at(safe_r + h, zz) - abs_b_at(safe_r - h, zz)) / (2.0 * h)
    dabsBdz = (abs_b_at(safe_r, zz + h) - abs_b_at(safe_r, zz - h)) / (2.0 * h)

    _, _, bzc_plus = norm_cart(safe_r + h, np.zeros_like(safe_r), zz)
    _, _, bzc_minus = norm_cart(safe_r - h, np.zeros_like(safe_r), zz)
    dgyzdx = (bzc_plus - bzc_minus) / (2.0 * h)

    bx_plus, _, _ = norm_cart(safe_r, np.zeros_like(safe_r), zz + h)
    bx_minus, _, _ = norm_cart(safe_r, np.zeros_like(safe_r), zz - h)
    dgyxdz = (bx_plus - bx_minus) / (2.0 * h)

    r_plus, z_plus, ds_plus = trace_rk4(safe_r, zz, delta_phi)
    r_minus, z_minus, ds_minus = trace_rk4(safe_r, zz, -delta_phi)

    xc_plus = r_plus * np.cos(delta_phi)
    yc_plus = r_plus * np.sin(delta_phi)
    xc_minus = r_minus * np.cos(-delta_phi)
    yc_minus = r_minus * np.sin(-delta_phi)
    denom = np.maximum(ds_plus + ds_minus, 1.0e-300)
    dabsBdy = (abs_b_at(r_plus, z_plus) - abs_b_at(r_minus, z_minus)) / denom

    _, _, bzc_plus_y = norm_cart(xc_plus, yc_plus, z_plus)
    _, _, bzc_minus_y = norm_cart(xc_minus, yc_minus, z_minus)
    dgyzdy = (bzc_plus_y - bzc_minus_y) / denom

    bx_plus_y, _, _ = norm_cart(xc_plus, yc_plus, z_plus)
    bx_minus_y, _, _ = norm_cart(xc_minus, yc_minus, z_minus)
    dgyxdy = (bx_plus_y - bx_minus_y) / denom

    curl = ((dgyzdy * normb_r) - (dgyxdy * normb_z) + (dgyxdz - dgyzdx)) * inv_g
    return {
        "curl_normb_y": np.asarray(curl, dtype=np.float64),
        "normb_R": np.asarray(normb_r, dtype=np.float64),
        "normb_Z": np.asarray(normb_z, dtype=np.float64),
        "inv_g": np.asarray(inv_g, dtype=np.float64),
        "dgyxdy_over_g": np.asarray(dgyxdy * inv_g, dtype=np.float64),
        "dgyzdy_over_g": np.asarray(dgyzdy * inv_g, dtype=np.float64),
        "dgyxdz_over_g": np.asarray(dgyxdz * inv_g, dtype=np.float64),
        "dgyzdx_over_g": np.asarray(dgyzdx * inv_g, dtype=np.float64),
        "dabsBdx": np.asarray(dabsBdx, dtype=np.float64),
        "dabsBdy": np.asarray(dabsBdy, dtype=np.float64),
        "dabsBdz": np.asarray(dabsBdz, dtype=np.float64),
    }


def grid_from_spacing(eq: EquilibriumData, spacing: float, ghost_layers: int) -> tuple[np.ndarray, np.ndarray]:
    if spacing <= 0.0:
        raise ValueError("spacing must be positive")
    limits = eq.grid_limits
    rmin = limits["grid_rmin"] - ghost_layers * spacing
    rmax = limits["grid_rmax"] + ghost_layers * spacing
    zmin = limits["grid_zmin"] - ghost_layers * spacing
    zmax = limits["grid_zmax"] + ghost_layers * spacing
    nr = int(np.ceil((rmax - rmin) / spacing)) + 1
    nz = int(np.ceil((zmax - zmin) / spacing)) + 1
    return (
        rmin + spacing * np.arange(nr, dtype=np.float64),
        zmin + spacing * np.arange(nz, dtype=np.float64),
    )


def build_equilibrium_domain(
    path: Path,
    *,
    spacing: float,
    ghost_layers: int = 2,
    require_vessel: bool = True,
) -> dict[str, np.ndarray | dict]:
    eq = read_equilibrium(path)
    r, z = grid_from_spacing(eq, spacing, ghost_layers)
    rr, zz = np.meshgrid(r, z, indexing="ij")
    district, rho = classify_districts(eq, r, z, require_vessel=require_vessel)
    district_without_vessel_clip, _ = classify_districts(eq, r, z, require_vessel=False)
    points = np.column_stack((rr.ravel(), zz.ravel()))
    in_vessel = polygon_mask(points, eq.divertor_polygon, invert=eq.divertor_invert).reshape(rr.shape)
    target_mask = (~in_vessel) & np.isin(district_without_vessel_clip, [DISTRICT_SOL, DISTRICT_PRIVFLUX])
    canonical = _canonical_equilibrium_fields(eq, r, z)
    smooth_divertor_boundary = _chaikin_closed_curve(eq.divertor_polygon, iterations=2)
    smooth_exclusion_boundary = _chaikin_closed_curve(eq.exclusion_polygon, iterations=2)
    active = np.isin(district, [DISTRICT_CLOSED, DISTRICT_SOL, DISTRICT_PRIVFLUX])
    ghost = ghost_node_mask(active, ghost_layers)
    computational = active | ghost
    metadata = {
        "schema": "genejax.equilibrium_domain.v1",
        "source_equilibrium": str(path),
        "spacing": float(spacing),
        "ghost_layers": int(ghost_layers),
        "require_vessel": bool(require_vessel),
        "nr": int(len(r)),
        "nz": int(len(z)),
        "r_min": float(r[0]),
        "r_max": float(r[-1]),
        "z_min": float(z[0]),
        "z_max": float(z[-1]),
        "dr": float(np.diff(r).mean()) if len(r) > 1 else float("nan"),
        "dz": float(np.diff(z).mean()) if len(z) > 1 else float("nan"),
        "active_nodes": int(np.count_nonzero(active)),
        "ghost_nodes": int(np.count_nonzero(ghost)),
        "computational_nodes": int(np.count_nonzero(computational)),
        "target_nodes": int(np.count_nonzero(target_mask)),
        "target_mask_policy": "GENEX axisymmetric: outside vessel and district in {SOL, PRIVFLUX}",
        "smooth_boundary": {
            "available": bool(smooth_divertor_boundary is not None or smooth_exclusion_boundary is not None),
            "source": "equilibrium polygon",
            "fit": "closed Chaikin piecewise-smooth curve",
            "chaikin_iterations": 2,
            "alpha_policy": "ray intersection from Cartesian boundary point along discrete outward normal",
        },
        "rho_min": eq.rho_min,
        "rho_max": eq.rho_max,
        "psi_axis": eq.psi_axis,
        "psi_separatrix": eq.psi_separatrix,
        "magnetic_axis_r": eq.magnetic_axis_r,
        "axis_btor": eq.axis_btor,
        "canonical_rho": {
            "available": True,
            "psi_norm_fac": canonical["psi_norm_fac"],
            "psi_lo": canonical["psi_lo"],
            "psi_up": canonical["psi_up"],
            "absB_max": canonical["absB_max"],
            "formula": "sqrt(max((psi_norm + rho_ref/L_ref/charge*sqrt(2*mass*temp_scaling)*(normb_tor_times_r*vp - vp_bar) - psi_lo)/(psi_up-psi_lo), 0))",
        },
        "district_codes": {
            "core": DISTRICT_CORE,
            "closed": DISTRICT_CLOSED,
            "sol": DISTRICT_SOL,
            "privflux": DISTRICT_PRIVFLUX,
            "wall": DISTRICT_WALL,
            "dome": DISTRICT_DOME,
            "out": DISTRICT_OUT,
        },
    }
    return {
        "r": r,
        "z": z,
        "rr": rr,
        "zz": zz,
        "rho": rho,
        "psi_norm": canonical["psi_norm"],
        "absB": canonical["absB"],
        "normb_tor_times_r": canonical["normb_tor_times_r"],
        "curl_normb_y": canonical["curl_normb_y"],
        "normb_R": canonical["normb_R"],
        "normb_Z": canonical["normb_Z"],
        "inv_g": canonical["inv_g"],
        "dgyxdy_over_g": canonical["dgyxdy_over_g"],
        "dgyzdy_over_g": canonical["dgyzdy_over_g"],
        "dgyxdz_over_g": canonical["dgyxdz_over_g"],
        "dgyzdx_over_g": canonical["dgyzdx_over_g"],
        "dabsBdx": canonical["dabsBdx"],
        "dabsBdy": canonical["dabsBdy"],
        "dabsBdz": canonical["dabsBdz"],
        "district": district,
        "target_mask": target_mask,
        "active_mask": active,
        "ghost_mask": ghost,
        "computational_mask": computational,
        "metadata": metadata,
        "divertor_polygon": eq.divertor_polygon,
        "exclusion_polygon": eq.exclusion_polygon,
        "smooth_divertor_boundary": smooth_divertor_boundary,
        "smooth_exclusion_boundary": smooth_exclusion_boundary,
    }


def write_domain_h5(path: Path, domain: dict[str, np.ndarray | dict]) -> None:
    metadata = dict(domain["metadata"])
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = metadata["schema"]
        h5.attrs["source_equilibrium"] = metadata["source_equilibrium"]
        h5.attrs["spacing"] = metadata["spacing"]
        h5.attrs["ghost_layers"] = metadata["ghost_layers"]
        for name in (
            "r",
            "z",
            "rr",
            "zz",
            "rho",
            "psi_norm",
            "absB",
            "normb_tor_times_r",
            "curl_normb_y",
            "normb_R",
            "normb_Z",
            "inv_g",
            "dgyxdy_over_g",
            "dgyzdy_over_g",
            "dgyxdz_over_g",
            "dgyzdx_over_g",
            "dabsBdx",
            "dabsBdy",
            "dabsBdz",
        ):
            h5.create_dataset(name, data=np.asarray(domain[name]))
        h5.create_dataset("district", data=np.asarray(domain["district"], dtype=np.int16))
        for name in ("active_mask", "ghost_mask", "computational_mask", "target_mask"):
            h5.create_dataset(name, data=np.asarray(domain[name], dtype=np.uint8))
        if domain["divertor_polygon"] is not None:
            h5.create_dataset("divertor_polygon", data=np.asarray(domain["divertor_polygon"]))
        if domain["exclusion_polygon"] is not None:
            h5.create_dataset("exclusion_polygon", data=np.asarray(domain["exclusion_polygon"]))
        if domain["smooth_divertor_boundary"] is not None:
            h5.create_dataset("smooth_divertor_boundary", data=np.asarray(domain["smooth_divertor_boundary"]))
        if domain["smooth_exclusion_boundary"] is not None:
            h5.create_dataset("smooth_exclusion_boundary", data=np.asarray(domain["smooth_exclusion_boundary"]))
        h5.create_dataset("metadata_json", data=json.dumps(metadata, indent=2), dtype=h5py.string_dtype("utf-8"))


def plot_domain(path: Path, domain: dict[str, np.ndarray | dict]) -> None:
    rr = np.asarray(domain["rr"], dtype=float)
    zz = np.asarray(domain["zz"], dtype=float)
    district = np.asarray(domain["district"], dtype=float)
    active = np.asarray(domain["active_mask"], dtype=bool)
    ghost = np.asarray(domain["ghost_mask"], dtype=bool)
    metadata = domain["metadata"]

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.6), dpi=220, constrained_layout=True)
    pc = axes[0].pcolormesh(rr, zz, district, shading="nearest", cmap="tab10")
    fig.colorbar(pc, ax=axes[0], label="district")
    axes[0].set_title("Equilibrium districts")
    district_text = "\n".join(DISTRICT_LABELS[code] for code in sorted(DISTRICT_LABELS))
    axes[0].text(
        0.02,
        0.02,
        district_text,
        transform=axes[0].transAxes,
        ha="left",
        va="bottom",
        fontsize=6.4,
        color="#111111",
        bbox={"facecolor": "white", "edgecolor": "#666666", "alpha": 0.82, "linewidth": 0.4},
    )

    inactive = ~(active | ghost)
    axes[1].scatter(rr[inactive], zz[inactive], s=0.5, color="#d0d0d0", linewidths=0)
    axes[1].scatter(rr[ghost], zz[ghost], s=0.8, color="#ff7f0e", linewidths=0, label="ghost")
    axes[1].scatter(rr[active], zz[active], s=0.9, color="#1f77b4", linewidths=0, label="active")
    axes[1].set_title("Solve and ghost masks")
    axes[1].legend(loc="upper right", fontsize=7)

    for ax in axes:
        for polygon, color in (
            (domain["divertor_polygon"], "#111111"),
            (domain["exclusion_polygon"], "#9467bd"),
        ):
            if polygon is None:
                continue
            poly = np.asarray(polygon)
            closed = np.vstack((poly, poly[0]))
            ax.plot(closed[:, 0], closed[:, 1], color=color, lw=0.8)
        ax.set_xlabel("R")
        ax.set_ylabel("Z")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.25, alpha=0.35)

    fig.suptitle(
        f"spacing={metadata['spacing']}, ghosts={metadata['ghost_layers']}, "
        f"active={metadata['active_nodes']}"
    )
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/iter/ITER_q10.nc"))
    parser.add_argument("--spacing", type=float, required=True)
    parser.add_argument("--ghost-layers", type=int, choices=(0, 1, 2), default=2)
    parser.add_argument("--no-vessel", action="store_true", help="Do not require points to be inside divertor_polygon.")
    parser.add_argument("--output-h5", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()

    suffix = f"spacing{args.spacing:.4g}_ghost{args.ghost_layers}"
    output_h5 = args.output_h5 or Path(f"equilibrium_domain_{suffix}.h5")
    plot_path = args.plot or Path(f"equilibrium_domain_{suffix}.png")
    domain = build_equilibrium_domain(
        args.input,
        spacing=args.spacing,
        ghost_layers=args.ghost_layers,
        require_vessel=not args.no_vessel,
    )
    write_domain_h5(output_h5, domain)
    plot_domain(plot_path, domain)
    print(json.dumps({"domain": str(output_h5), "plot": str(plot_path), **domain["metadata"]}, indent=2))


if __name__ == "__main__":
    main()
