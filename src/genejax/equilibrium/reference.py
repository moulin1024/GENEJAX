"""PARALLAX-compatible numerical-equilibrium helpers for preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset
from scipy.interpolate import RectBivariateSpline

from genejax.numerics.time_integration import CLASSICAL_RK4_STEPPER

TWO_PI = 2.0 * np.pi


@dataclass(frozen=True)
class FluxRegion:
    """Polygonal sub-region carrying local normalized flux-surface bounds."""

    r: np.ndarray
    z: np.ndarray
    local_rho_min: float
    local_rho_max: float
    use_local_min: bool
    use_local_max: bool


@dataclass(frozen=True)
class NumericalEquilibriumReference:
    """Loaded 2D axisymmetric numerical equilibrium spline, limits, and vessel polygons."""

    psi_spline: Any
    r0: float
    z0: float
    axis_btor: float
    psi_axis: float
    psi_separatrix: float
    rho_max: float
    poloidal_field_factor: float
    psi_dump_norm_fac: float
    spline_r_min: float
    spline_r_max: float
    spline_z_min: float
    spline_z_max: float
    divertor_polygon_r: np.ndarray
    divertor_polygon_z: np.ndarray
    invert_divertor_polygon: bool
    flux_regions: tuple[FluxRegion, ...]


def read_reference_equilibrium(
    path: Path,
    *,
    flip_z: bool,
    poloidal_field_factor: float,
    spline_degree: int,
    psi_dump_norm_fac: float,
    spline_backend: str,
) -> NumericalEquilibriumReference:
    """Read a 2D numerical equilibrium with PARALLAX's conventions."""

    with Dataset(path) as ds:
        geom = ds["Magnetic_geometry"]
        r_axis = np.asarray(geom["R"][:], dtype=np.float64)
        z_axis = np.asarray(geom["Z"][:], dtype=np.float64)
        psi_raw = np.asarray(geom["psi"][:], dtype=np.float64)

        r0 = float(geom.getncattr("magnetic_axis_R"))
        axis_z = float(geom.getncattr("magnetic_axis_Z"))
        axis_btor = abs(float(geom.getncattr("axis_Btor")))

        psi_limits = ds["Psi_limits"]
        psi_axis = float(psi_limits.getncattr("psi_axis"))
        if "psi_separatrix" in psi_limits.ncattrs():
            psi_sep_attr = psi_limits.getncattr("psi_separatrix")
        else:
            psi_sep_attr = psi_limits.getncattr("psi_seperatrix")
        psi_sep = float(np.max(np.atleast_1d(psi_sep_attr)))
        rho_max = float(psi_limits.getncattr("rho_max")) if "rho_max" in psi_limits.ncattrs() else np.inf
        div_group = ds["divertor_polygon"]
        divertor_r = np.asarray(div_group["R_points"][:], dtype=np.float64)
        divertor_z = np.asarray(div_group["Z_points"][:], dtype=np.float64)
        invert_divertor = bool(int(div_group.getncattr("invert"))) if "invert" in div_group.ncattrs() else False
        flux_regions_raw = []
        for group in psi_limits.groups.values():
            region_r = np.asarray(group["R_points"][:], dtype=np.float64)
            region_z = np.asarray(group["Z_points"][:], dtype=np.float64)
            flux_regions_raw.append(
                (
                    region_r,
                    region_z,
                    float(group.getncattr("local_rho_min")),
                    float(group.getncattr("local_rho_max")),
                    bool(int(group.getncattr("use_local_min"))),
                    bool(int(group.getncattr("use_local_max"))),
                )
            )

    if flip_z:
        z_spline = -z_axis[::-1]
        psi_spline_values = psi_raw.T[:, ::-1]
        z0 = -axis_z / r0
        divertor_r = divertor_r[::-1]
        divertor_z = -divertor_z[::-1]
        flux_regions = tuple(
            FluxRegion(
                r=region_r[::-1],
                z=-region_z[::-1],
                local_rho_min=local_min,
                local_rho_max=local_max,
                use_local_min=use_min,
                use_local_max=use_max,
            )
            for region_r, region_z, local_min, local_max, use_min, use_max in flux_regions_raw
        )
    else:
        z_spline = z_axis
        psi_spline_values = psi_raw.T
        z0 = axis_z / r0
        flux_regions = tuple(
            FluxRegion(
                r=region_r,
                z=region_z,
                local_rho_min=local_min,
                local_rho_max=local_max,
                use_local_min=use_min,
                use_local_max=use_max,
            )
            for region_r, region_z, local_min, local_max, use_min, use_max in flux_regions_raw
        )

    if spline_backend == "scipy":
        psi_spline = RectBivariateSpline(
            r_axis,
            z_spline,
            psi_spline_values,
            kx=spline_degree,
            ky=spline_degree,
            s=0.0,
        )
    elif spline_backend == "parallax-numpy":
        from genejax.numerics.bspline import ParallaxBSpline2D

        psi_spline = ParallaxBSpline2D(
            r_axis,
            z_spline,
            psi_spline_values,
            order_x=spline_degree + 1,
            order_y=spline_degree + 1,
        )
    elif spline_backend == "parallax-cupy":
        from genejax.numerics.bspline import ParallaxBSpline2DCuPy

        psi_spline = ParallaxBSpline2DCuPy(
            r_axis,
            z_spline,
            psi_spline_values,
            order_x=spline_degree + 1,
            order_y=spline_degree + 1,
        )
    else:
        raise ValueError(f"unknown spline backend: {spline_backend}")

    return NumericalEquilibriumReference(
        psi_spline=psi_spline,
        r0=r0,
        z0=z0,
        axis_btor=axis_btor,
        psi_axis=psi_axis,
        psi_separatrix=psi_sep,
        rho_max=rho_max,
        poloidal_field_factor=float(poloidal_field_factor),
        psi_dump_norm_fac=float(psi_dump_norm_fac),
        spline_r_min=float(np.min(r_axis)),
        spline_r_max=float(np.max(r_axis)),
        spline_z_min=float(np.min(z_spline)),
        spline_z_max=float(np.max(z_spline)),
        divertor_polygon_r=divertor_r,
        divertor_polygon_z=divertor_z,
        invert_divertor_polygon=invert_divertor,
        flux_regions=flux_regions,
    )


def evaluate_components(
    eq: NumericalEquilibriumReference,
    r: np.ndarray,
    z: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate raw poloidal flux ``psi`` and normalized magnetic-field components at ``(r, z)``."""
    r = np.asarray(r, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    if hasattr(eq.psi_spline, "ev_many"):
        psi, psi_r, psi_z = eq.psi_spline.ev_many(r, z, ((0, 0), (1, 0), (0, 1)))
    else:
        psi = eq.psi_spline.ev(r, z, dx=0, dy=0)
        psi_r = eq.psi_spline.ev(r, z, dx=1, dy=0)
        psi_z = eq.psi_spline.ev(r, z, dx=0, dy=1)

    denom = TWO_PI * r * eq.r0 * eq.r0 * eq.axis_btor
    edge_dist = np.minimum.reduce(
        (
            r - eq.spline_r_min,
            eq.spline_r_max - r,
            z - eq.spline_z_min,
            eq.spline_z_max - z,
        )
    )
    edge_factor = 1.0 - _parallax_step_hermite(edge_dist / 20.0)
    b_r = -eq.poloidal_field_factor * psi_z / denom * edge_factor
    b_z = eq.poloidal_field_factor * psi_r / denom * edge_factor
    b_tor = 1.0 / r
    abs_b = np.sqrt(b_r * b_r + b_z * b_z + b_tor * b_tor)

    return {"psi_raw": psi, "b_r": b_r, "b_z": b_z, "b_tor": b_tor, "absB": abs_b}


def evaluate_fields(
    eq: NumericalEquilibriumReference,
    r: np.ndarray,
    z: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate normalized equilibrium flux, magnetic unit vector, and cylindrical Jacobian."""
    components = evaluate_components(eq, r, z)
    psi = components["psi_raw"]
    b_r = components["b_r"]
    b_z = components["b_z"]
    b_tor = components["b_tor"]
    abs_b = components["absB"]
    rho_squared = (psi - eq.psi_axis) / (eq.psi_separatrix - eq.psi_axis)
    rho = np.sqrt(np.maximum(rho_squared, 0.0))
    return {
        "psi": psi / eq.psi_dump_norm_fac,
        "psi_raw": psi,
        "rho": rho,
        "theta": poloidal_theta(eq, r, z),
        "absB": abs_b,
        "normb_R": b_r / abs_b,
        "normb_Z": b_z / abs_b,
        "normb_tor": b_tor / abs_b,
        "jacobian": np.asarray(r, dtype=np.float64),
    }


def poloidal_theta(
    eq: NumericalEquilibriumReference,
    r: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """PARALLAX numerical-equilibrium geometric poloidal angle."""

    return np.arctan2(np.asarray(z, dtype=np.float64) - eq.z0, np.asarray(r, dtype=np.float64) - 1.0)


def points_inside_polygon(
    x: np.ndarray,
    y: np.ndarray,
    polygon_x: np.ndarray,
    polygon_y: np.ndarray,
) -> np.ndarray:
    """Vectorized ray-casting point-in-polygon test matching PARALLAX masks."""

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    px = np.asarray(polygon_x, dtype=np.float64)
    py = np.asarray(polygon_y, dtype=np.float64)
    inside = np.zeros(x.shape, dtype=bool)
    j = px.size - 1
    for i in range(px.size):
        yi = py[i]
        yj = py[j]
        crosses = (yi > y) != (yj > y)
        x_intersect = np.empty_like(x, dtype=np.float64)
        np.divide(
            (px[j] - px[i]) * (y - yi),
            yj - yi,
            out=x_intersect,
            where=crosses,
        )
        x_intersect += px[i]
        inside ^= crosses & (x < x_intersect)
        j = i
    return inside


def in_divertor_vessel(
    eq: NumericalEquilibriumReference,
    r: np.ndarray,
    z: np.ndarray,
    district: np.ndarray,
) -> np.ndarray:
    """PARALLAX divertor-equilibrium in-vessel predicate for dumped districts."""

    district = np.asarray(district, dtype=np.int64)
    inside_divertor = points_inside_polygon(r, z, eq.divertor_polygon_r, eq.divertor_polygon_z)
    inside_divertor = inside_divertor != bool(eq.invert_divertor_polygon)
    return inside_divertor & (district != 817) & (district != 818)


def numerical_target_mask(
    eq: NumericalEquilibriumReference,
    r: np.ndarray,
    z: np.ndarray,
) -> np.ndarray:
    """PARALLAX target predicate for axisymmetric numerical equilibria."""

    rho = evaluate_fields(eq, r, z)["rho"]
    local_min_exists = np.zeros(rho.shape, dtype=bool)
    local_max_exists = np.zeros(rho.shape, dtype=bool)
    local_rho_min = np.zeros(rho.shape, dtype=np.float64)
    local_rho_max = np.full(rho.shape, float(eq.rho_max), dtype=np.float64)

    for region in eq.flux_regions:
        inside = points_inside_polygon(r, z, region.r, region.z)
        if region.use_local_min:
            local_rho_min = np.where(inside, np.maximum(local_rho_min, region.local_rho_min), local_rho_min)
            local_min_exists |= inside
        if region.use_local_max:
            local_rho_max = np.where(inside, np.minimum(local_rho_max, region.local_rho_max), local_rho_max)
            local_max_exists |= inside

    privflux = ((rho < 1.0) & local_min_exists & (rho > local_rho_min) & (rho < eq.rho_max)) | (
        (rho >= 1.0) & local_max_exists & (rho > 0.0) & (rho < local_rho_max)
    )
    sol = (rho >= 1.0) & (~local_max_exists) & (rho <= eq.rho_max)
    inside_divertor = points_inside_polygon(r, z, eq.divertor_polygon_r, eq.divertor_polygon_z)
    inside_divertor = inside_divertor != bool(eq.invert_divertor_polygon)
    return (~inside_divertor) & (privflux | sol)


def rk4_trace(
    eq: NumericalEquilibriumReference,
    r0: np.ndarray,
    z0: np.ndarray,
    dphi: float,
    *,
    substeps: int,
    phi0: float = 0.0,
) -> dict[str, np.ndarray]:
    """Trace magnetic field lines toroidally by ``dphi`` using fixed-step classical RK4."""
    r = np.asarray(r0, dtype=np.float64).copy()
    z = np.asarray(z0, dtype=np.float64).copy()
    phi = np.full_like(r, float(phi0), dtype=np.float64)
    length = np.zeros_like(r)
    h = float(dphi) / float(substeps)

    def rhs(r_eval: np.ndarray, z_eval: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fields = evaluate_components(eq, r_eval, z_eval)
        b_r = fields["b_r"]
        b_z = fields["b_z"]
        b_tor = fields["b_tor"]
        jac = r_eval
        dr = b_r / b_tor * jac
        dz = b_z / b_tor * jac
        ds = np.sqrt((b_r / b_tor) ** 2 + (b_z / b_tor) ** 2 + 1.0) * jac
        return dr, dz, ds

    def term(_phi, state, _args, *, stage_index):
        r_eval, z_eval, _length_eval = state
        return rhs(r_eval, z_eval), None

    def state_update(state, derivative, scale, _time):
        state_r, state_z, state_length = state
        dr, dz, ds = derivative
        return (
            state_r + scale * dr,
            state_z + scale * dz,
            state_length + scale * ds,
        )

    for _ in range(substeps):
        result = CLASSICAL_RK4_STEPPER.step(
            term,
            (r, z, length),
            t0=phi,
            dt=h,
            args=None,
            state_update=state_update,
        )
        r, z, length = result.state
        phi += h

    return {"r": r, "z": z, "phi": phi, "arclength": np.abs(length)}


def norm_b_cartesian(
    eq: NumericalEquilibriumReference,
    xc: np.ndarray,
    yc: np.ndarray,
    zc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the Cartesian magnetic unit vector ``(b_x, b_y, b_z)`` at ``(xc, yc, zc)``."""
    xc = np.asarray(xc, dtype=np.float64)
    yc = np.asarray(yc, dtype=np.float64)
    zc = np.asarray(zc, dtype=np.float64)
    r = np.sqrt(xc * xc + yc * yc)
    fields = evaluate_components(eq, r, zc)
    abs_b = fields["absB"]
    bxc = (xc * fields["b_r"] - yc * fields["b_tor"]) / (r * abs_b)
    byc = (yc * fields["b_r"] + xc * fields["b_tor"]) / (r * abs_b)
    bzc = fields["b_z"] / abs_b
    return bxc, byc, bzc


def evaluate_derived_geometry(
    eq: NumericalEquilibriumReference,
    r: np.ndarray,
    z: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute finite-difference metric and field-curvature derivatives required by the Vlasov operator."""
    if type(eq.psi_spline).__name__ == "ParallaxBSpline2DCuPy":
        return _evaluate_derived_geometry_cupy(eq, r, z)

    h = 1.0e-5
    delta_phi = TWO_PI * 1.0e-6

    normb_r, normb_tor, normb_z = norm_b_cartesian(eq, r, 0.0, z)
    g = np.abs(normb_tor)

    _, _, b_plus = norm_b_cartesian(eq, r + h, 0.0, z)
    _, _, b_minus = norm_b_cartesian(eq, r - h, 0.0, z)
    dgyzdx = (b_plus - b_minus) / (2.0 * h)

    b_plus, _, _ = norm_b_cartesian(eq, r, 0.0, z + h)
    b_minus, _, _ = norm_b_cartesian(eq, r, 0.0, z - h)
    dgyxdz = (b_plus - b_minus) / (2.0 * h)

    dabs_bdx = (
        evaluate_components(eq, r + h, z)["absB"]
        - evaluate_components(eq, r - h, z)["absB"]
    ) / (2.0 * h)
    dabs_bdz = (
        evaluate_components(eq, r, z + h)["absB"]
        - evaluate_components(eq, r, z - h)["absB"]
    ) / (2.0 * h)

    plus = rk4_trace(eq, r, z, delta_phi, substeps=1, phi0=0.0)
    minus = rk4_trace(eq, r, z, -delta_phi, substeps=1, phi0=0.0)
    xc_plus = plus["r"] * np.cos(delta_phi)
    yc_plus = plus["r"] * np.sin(delta_phi)
    xc_minus = minus["r"] * np.cos(-delta_phi)
    yc_minus = minus["r"] * np.sin(-delta_phi)
    denom = plus["arclength"] + minus["arclength"]

    b_plus_x, _, b_plus_z = norm_b_cartesian(eq, xc_plus, yc_plus, plus["z"])
    b_minus_x, _, b_minus_z = norm_b_cartesian(eq, xc_minus, yc_minus, minus["z"])
    dgyzdy = (b_plus_z - b_minus_z) / denom
    dgyxdy = (b_plus_x - b_minus_x) / denom
    dabs_bdy = (
        evaluate_components(eq, plus["r"], plus["z"])["absB"]
        - evaluate_components(eq, minus["r"], minus["z"])["absB"]
    ) / denom

    return {
        "inv_g": 1.0 / g,
        "dgyxdy_over_g": dgyxdy / g,
        "dgyzdy_over_g": dgyzdy / g,
        "dgyxdz_over_g": dgyxdz / g,
        "dgyzdx_over_g": dgyzdx / g,
        "dabsBdx": dabs_bdx,
        "dabsBdz": dabs_bdz,
        "dabsBdy": dabs_bdy,
        "curl_normb_y": (dgyzdy * normb_r - dgyxdy * normb_z + (dgyxdz - dgyzdx)) / g,
    }


def _evaluate_derived_geometry_cupy(
    eq: NumericalEquilibriumReference,
    r: np.ndarray,
    z: np.ndarray,
) -> dict[str, np.ndarray]:
    import cupy as cp

    r_gpu = cp.asarray(r, dtype=cp.float64)
    z_gpu = cp.asarray(z, dtype=cp.float64)
    h = 1.0e-5
    delta_phi = 2.0 * cp.pi * 1.0e-6

    normb_r, normb_tor, normb_z = _norm_b_cartesian_cupy(eq, r_gpu, 0.0, z_gpu)
    g = cp.abs(normb_tor)

    _, _, b_plus = _norm_b_cartesian_cupy(eq, r_gpu + h, 0.0, z_gpu)
    _, _, b_minus = _norm_b_cartesian_cupy(eq, r_gpu - h, 0.0, z_gpu)
    dgyzdx = (b_plus - b_minus) / (2.0 * h)

    b_plus, _, _ = _norm_b_cartesian_cupy(eq, r_gpu, 0.0, z_gpu + h)
    b_minus, _, _ = _norm_b_cartesian_cupy(eq, r_gpu, 0.0, z_gpu - h)
    dgyxdz = (b_plus - b_minus) / (2.0 * h)

    dabs_bdx = (
        _evaluate_components_cupy(eq, r_gpu + h, z_gpu)["absB"]
        - _evaluate_components_cupy(eq, r_gpu - h, z_gpu)["absB"]
    ) / (2.0 * h)
    dabs_bdz = (
        _evaluate_components_cupy(eq, r_gpu, z_gpu + h)["absB"]
        - _evaluate_components_cupy(eq, r_gpu, z_gpu - h)["absB"]
    ) / (2.0 * h)

    plus = _rk4_trace_cupy(eq, r_gpu, z_gpu, delta_phi, substeps=1, phi0=0.0)
    minus = _rk4_trace_cupy(eq, r_gpu, z_gpu, -delta_phi, substeps=1, phi0=0.0)
    xc_plus = plus["r"] * cp.cos(delta_phi)
    yc_plus = plus["r"] * cp.sin(delta_phi)
    xc_minus = minus["r"] * cp.cos(-delta_phi)
    yc_minus = minus["r"] * cp.sin(-delta_phi)
    denom = plus["arclength"] + minus["arclength"]

    b_plus_x, _, b_plus_z = _norm_b_cartesian_cupy(eq, xc_plus, yc_plus, plus["z"])
    b_minus_x, _, b_minus_z = _norm_b_cartesian_cupy(eq, xc_minus, yc_minus, minus["z"])
    dgyzdy = (b_plus_z - b_minus_z) / denom
    dgyxdy = (b_plus_x - b_minus_x) / denom
    dabs_bdy = (
        _evaluate_components_cupy(eq, plus["r"], plus["z"])["absB"]
        - _evaluate_components_cupy(eq, minus["r"], minus["z"])["absB"]
    ) / denom

    out = {
        "inv_g": 1.0 / g,
        "dgyxdy_over_g": dgyxdy / g,
        "dgyzdy_over_g": dgyzdy / g,
        "dgyxdz_over_g": dgyxdz / g,
        "dgyzdx_over_g": dgyzdx / g,
        "dabsBdx": dabs_bdx,
        "dabsBdz": dabs_bdz,
        "dabsBdy": dabs_bdy,
        "curl_normb_y": (dgyzdy * normb_r - dgyxdy * normb_z + (dgyxdz - dgyzdx)) / g,
    }
    return {name: cp.asnumpy(values) for name, values in out.items()}


def _norm_b_cartesian_cupy(
    eq: NumericalEquilibriumReference,
    xc,
    yc,
    zc,
):
    import cupy as cp

    xc = cp.asarray(xc, dtype=cp.float64)
    yc = cp.asarray(yc, dtype=cp.float64)
    zc = cp.asarray(zc, dtype=cp.float64)
    r = cp.sqrt(xc * xc + yc * yc)
    fields = _evaluate_components_cupy(eq, r, zc)
    abs_b = fields["absB"]
    bxc = (xc * fields["b_r"] - yc * fields["b_tor"]) / (r * abs_b)
    byc = (yc * fields["b_r"] + xc * fields["b_tor"]) / (r * abs_b)
    bzc = fields["b_z"] / abs_b
    return bxc, byc, bzc


def _rk4_trace_cupy(
    eq: NumericalEquilibriumReference,
    r0,
    z0,
    dphi,
    *,
    substeps: int,
    phi0: float = 0.0,
):
    import cupy as cp

    r = cp.asarray(r0, dtype=cp.float64).copy()
    z = cp.asarray(z0, dtype=cp.float64).copy()
    phi = cp.full_like(r, float(phi0), dtype=cp.float64)
    length = cp.zeros_like(r)
    h = dphi / float(substeps)

    def rhs(r_eval, z_eval):
        fields = _evaluate_components_cupy(eq, r_eval, z_eval)
        b_r = fields["b_r"]
        b_z = fields["b_z"]
        b_tor = fields["b_tor"]
        jac = r_eval
        dr = b_r / b_tor * jac
        dz = b_z / b_tor * jac
        ds = cp.sqrt((b_r / b_tor) ** 2 + (b_z / b_tor) ** 2 + 1.0) * jac
        return dr, dz, ds

    for _ in range(int(substeps)):
        k1 = rhs(r, z)
        k2 = rhs(r + 0.5 * h * k1[0], z + 0.5 * h * k1[1])
        k3 = rhs(r + 0.5 * h * k2[0], z + 0.5 * h * k2[1])
        k4 = rhs(r + h * k3[0], z + h * k3[1])
        r = r + h / 6.0 * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
        z = z + h / 6.0 * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
        length = length + h / 6.0 * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
        phi = phi + h

    return {"r": r, "z": z, "phi": phi, "arclength": cp.abs(length)}


def _evaluate_components_cupy(eq: NumericalEquilibriumReference, r, z) -> dict[str, object]:
    import cupy as cp

    psi, psi_r, psi_z = eq.psi_spline.ev_many(
        r,
        z,
        ((0, 0), (1, 0), (0, 1)),
        return_cupy=True,
    )
    denom = 2.0 * cp.pi * r * eq.r0 * eq.r0 * eq.axis_btor
    edge_dist = cp.minimum(
        cp.minimum(r - eq.spline_r_min, eq.spline_r_max - r),
        cp.minimum(z - eq.spline_z_min, eq.spline_z_max - z),
    )
    edge_factor = 1.0 - _parallax_step_hermite_cupy(edge_dist / 20.0)
    b_r = -eq.poloidal_field_factor * psi_z / denom * edge_factor
    b_z = eq.poloidal_field_factor * psi_r / denom * edge_factor
    b_tor = 1.0 / r
    abs_b = cp.sqrt(b_r * b_r + b_z * b_z + b_tor * b_tor)
    return {"psi_raw": psi, "b_r": b_r, "b_z": b_z, "b_tor": b_tor, "absB": abs_b}


def _parallax_step_hermite_cupy(xn):
    import cupy as cp

    x = cp.asarray(xn, dtype=cp.float64)
    return cp.where(
        x <= 0.0,
        0.0,
        cp.where(x >= 1.0, 1.0, x**3 * (10.0 - 15.0 * x + 6.0 * x * x)),
    )


def _parallax_step_hermite(xn: np.ndarray) -> np.ndarray:
    x = np.asarray(xn, dtype=np.float64)
    return np.where(
        x <= 0.0,
        0.0,
        np.where(x >= 1.0, 1.0, x**3 * (10.0 - 15.0 * x + 6.0 * x * x)),
    )
