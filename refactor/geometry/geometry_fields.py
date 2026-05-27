"""Sample magnetic and metric geometry fields from numerical 2D equilibria."""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from .domain_grid import rho_from_psi, sample_psi
from .types import DomainGrid, GeometryFields, NumericalEquilibrium2D


def _psi_gradient_interpolators(eq: NumericalEquilibrium2D):
    dpsi_dz, dpsi_dr = np.gradient(eq.psi_zr, eq.z_src, eq.r_src, edge_order=2)
    return (
        RegularGridInterpolator((eq.z_src, eq.r_src), dpsi_dr, bounds_error=False, fill_value=np.nan),
        RegularGridInterpolator((eq.z_src, eq.r_src), dpsi_dz, bounds_error=False, fill_value=np.nan),
    )


def _cylindrical_field(
    eq: NumericalEquilibrium2D,
    psi_r_interp: RegularGridInterpolator,
    psi_z_interp: RegularGridInterpolator,
    r: np.ndarray,
    z: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r_arr = np.asarray(r, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    shape = r_arr.shape
    points_zr = np.column_stack((z_arr.ravel(), r_arr.ravel()))
    safe_r = np.maximum(r_arr, 1.0e-12)
    psi_r = psi_r_interp(points_zr).reshape(shape)
    psi_z = psi_z_interp(points_zr).reshape(shape)
    b_r = -eq.poloidal_field_factor * psi_z / (2.0 * np.pi * safe_r)
    b_z = eq.poloidal_field_factor * psi_r / (2.0 * np.pi * safe_r)
    b_tor = eq.axis_btor * eq.magnetic_axis_r / safe_r
    abs_b = np.sqrt(b_r * b_r + b_z * b_z + b_tor * b_tor)
    return b_r, b_z, b_tor, abs_b


def _metric_fields(
    eq: NumericalEquilibrium2D,
    psi_r_interp: RegularGridInterpolator,
    psi_z_interp: RegularGridInterpolator,
    r: np.ndarray,
    z: np.ndarray,
) -> dict[str, np.ndarray]:
    """GENEX initialize_dB-style metric fields for axisymmetric equilibria."""

    r_arr = np.asarray(r, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    safe_r = np.maximum(r_arr, 1.0e-12)
    h = 1.0e-5
    delta_phi = 2.0 * np.pi * 1.0e-6

    def cyl(r_val: np.ndarray, z_val: np.ndarray):
        return _cylindrical_field(eq, psi_r_interp, psi_z_interp, r_val, z_val)

    def norm_cart(xc: np.ndarray, yc: np.ndarray, zc: np.ndarray):
        cyl_r = np.maximum(np.sqrt(xc * xc + yc * yc), 1.0e-12)
        br, bz, btor, abs_b = cyl(cyl_r, zc)
        bx = (xc * br - yc * btor) / (cyl_r * abs_b)
        by = (yc * br + xc * btor) / (cyl_r * abs_b)
        bzc = bz / abs_b
        return bx, by, bzc

    def abs_b_at(r_val: np.ndarray, z_val: np.ndarray):
        return cyl(r_val, z_val)[3]

    def trace_rk4(r0: np.ndarray, z0: np.ndarray, dphi: float):
        def rhs(r_val: np.ndarray, z_val: np.ndarray):
            br, bz, btor, abs_b = cyl(r_val, z_val)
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

    normb_r, normb_tor, normb_z = norm_cart(safe_r, np.zeros_like(safe_r), z_arr)
    g = np.abs(normb_tor)
    inv_g = 1.0 / np.maximum(g, 1.0e-300)

    dabs_b_dr = (abs_b_at(safe_r + h, z_arr) - abs_b_at(safe_r - h, z_arr)) / (2.0 * h)
    dabs_b_dz = (abs_b_at(safe_r, z_arr + h) - abs_b_at(safe_r, z_arr - h)) / (2.0 * h)

    _, _, bzc_plus = norm_cart(safe_r + h, np.zeros_like(safe_r), z_arr)
    _, _, bzc_minus = norm_cart(safe_r - h, np.zeros_like(safe_r), z_arr)
    dgyzdx = (bzc_plus - bzc_minus) / (2.0 * h)

    bx_plus, _, _ = norm_cart(safe_r, np.zeros_like(safe_r), z_arr + h)
    bx_minus, _, _ = norm_cart(safe_r, np.zeros_like(safe_r), z_arr - h)
    dgyxdz = (bx_plus - bx_minus) / (2.0 * h)

    r_plus, z_plus, ds_plus = trace_rk4(safe_r, z_arr, delta_phi)
    r_minus, z_minus, ds_minus = trace_rk4(safe_r, z_arr, -delta_phi)
    x_plus = r_plus * np.cos(delta_phi)
    y_plus = r_plus * np.sin(delta_phi)
    x_minus = r_minus * np.cos(-delta_phi)
    y_minus = r_minus * np.sin(-delta_phi)
    denom = np.maximum(ds_plus + ds_minus, 1.0e-300)

    dabs_b_dy = (abs_b_at(r_plus, z_plus) - abs_b_at(r_minus, z_minus)) / denom
    _, _, bzc_plus_y = norm_cart(x_plus, y_plus, z_plus)
    _, _, bzc_minus_y = norm_cart(x_minus, y_minus, z_minus)
    dgyzdy = (bzc_plus_y - bzc_minus_y) / denom
    bx_plus_y, _, _ = norm_cart(x_plus, y_plus, z_plus)
    bx_minus_y, _, _ = norm_cart(x_minus, y_minus, z_minus)
    dgyxdy = (bx_plus_y - bx_minus_y) / denom

    curl = ((dgyzdy * normb_r) - (dgyxdy * normb_z) + (dgyxdz - dgyzdx)) * inv_g
    return {
        "normb_r": np.asarray(normb_r, dtype=np.float64),
        "normb_z": np.asarray(normb_z, dtype=np.float64),
        "normb_tor": np.asarray(normb_tor, dtype=np.float64),
        "curl_normb_y": np.asarray(curl, dtype=np.float64),
        "inv_g": np.asarray(inv_g, dtype=np.float64),
        "dgyxdy_over_g": np.asarray(dgyxdy * inv_g, dtype=np.float64),
        "dgyzdy_over_g": np.asarray(dgyzdy * inv_g, dtype=np.float64),
        "dgyxdz_over_g": np.asarray(dgyxdz * inv_g, dtype=np.float64),
        "dgyzdx_over_g": np.asarray(dgyzdx * inv_g, dtype=np.float64),
        "dabs_b_dr": np.asarray(dabs_b_dr, dtype=np.float64),
        "dabs_b_dy": np.asarray(dabs_b_dy, dtype=np.float64),
        "dabs_b_dz": np.asarray(dabs_b_dz, dtype=np.float64),
    }


def sample_geometry_fields(
    eq: NumericalEquilibrium2D,
    r: np.ndarray,
    z: np.ndarray,
) -> GeometryFields:
    """Sample all runtime geometry fields at matching R/Z coordinates."""

    r_arr = np.asarray(r, dtype=np.float64)
    z_arr = np.asarray(z, dtype=np.float64)
    if r_arr.shape != z_arr.shape:
        raise ValueError(f"r and z shapes differ: {r_arr.shape} vs {z_arr.shape}")

    psi_r_interp, psi_z_interp = _psi_gradient_interpolators(eq)
    psi = sample_psi(eq, r_arr, z_arr)
    rho = rho_from_psi(eq, psi)
    b_r, b_z, b_tor, abs_b = _cylindrical_field(eq, psi_r_interp, psi_z_interp, r_arr, z_arr)
    metric = _metric_fields(eq, psi_r_interp, psi_z_interp, r_arr, z_arr)

    safe_abs_b = np.maximum(abs_b, 1.0e-300)
    safe_r = np.maximum(r_arr, 1.0e-12)
    psi_norm_fac = 2.0 * np.pi * eq.magnetic_axis_r * eq.magnetic_axis_r * eq.axis_btor
    psi_norm = psi / psi_norm_fac

    return GeometryFields(
        r=r_arr,
        z=z_arr,
        psi=psi,
        psi_norm=psi_norm,
        rho=rho,
        b_r=b_r,
        b_z=b_z,
        b_tor=b_tor,
        abs_b=abs_b,
        normb_r=b_r / safe_abs_b,
        normb_z=b_z / safe_abs_b,
        normb_tor=b_tor / safe_abs_b,
        normb_tor_times_r=b_tor / safe_abs_b * safe_r,
        curl_normb_y=metric["curl_normb_y"],
        inv_g=metric["inv_g"],
        dgyxdy_over_g=metric["dgyxdy_over_g"],
        dgyzdy_over_g=metric["dgyzdy_over_g"],
        dgyxdz_over_g=metric["dgyxdz_over_g"],
        dgyzdx_over_g=metric["dgyzdx_over_g"],
        dabs_b_dr=metric["dabs_b_dr"],
        dabs_b_dy=metric["dabs_b_dy"],
        dabs_b_dz=metric["dabs_b_dz"],
        psi_norm_fac=float(psi_norm_fac),
        psi_lo=float(eq.psi_axis / psi_norm_fac),
        psi_up=float(eq.psi_separatrix / psi_norm_fac),
        abs_b_max=float(np.nanmax(abs_b)),
    )


def sample_domain_geometry(eq: NumericalEquilibrium2D, domain: DomainGrid) -> GeometryFields:
    """Sample geometry on every node of a ``DomainGrid``."""

    return sample_geometry_fields(eq, domain.rr, domain.zz)
