"""Field-line tracing helpers for preprocessing mesh products."""

from __future__ import annotations

import numpy as np

from refactor.numerics.time_integration import CLASSICAL_RK4_STEPPER
from refactor.preprocessing.equilibrium import NumericalEquilibriumReference, evaluate_components


def trace_fieldline(
    eq: NumericalEquilibriumReference,
    r0: np.ndarray,
    z0: np.ndarray,
    dphi: float,
    *,
    substeps: int,
    phi0: float = 0.0,
    return_cupy: bool = False,
) -> dict[str, np.ndarray]:
    if _has_cupy_spline(eq):
        return _trace_fieldline_cupy(
            eq,
            r0,
            z0,
            dphi,
            substeps=substeps,
            phi0=phi0,
            return_cupy=return_cupy,
        )
    if return_cupy:
        raise ValueError("return_cupy=True requires a CuPy-backed equilibrium spline")

    r = np.asarray(r0, dtype=np.float64).copy()
    z = np.asarray(z0, dtype=np.float64).copy()
    phi = np.full_like(r, float(phi0), dtype=np.float64)
    length = np.zeros_like(r)
    h = float(dphi) / float(substeps)

    def term(_phi, state, _args, *, stage_index):
        r_eval, z_eval, _length_eval = state
        fields = evaluate_components(eq, r_eval, z_eval)
        b_r = fields["b_r"]
        b_z = fields["b_z"]
        b_tor = fields["b_tor"]
        jac = r_eval
        dr = b_r / b_tor * jac
        dz = b_z / b_tor * jac
        ds = np.sqrt((b_r / b_tor) ** 2 + (b_z / b_tor) ** 2 + 1.0) * jac
        return (dr, dz, ds), None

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


def fieldline_length(
    eq: NumericalEquilibriumReference,
    r0: np.ndarray,
    z0: np.ndarray,
    dphi: float,
    *,
    substeps: int,
) -> np.ndarray:
    return trace_fieldline(eq, r0, z0, dphi, substeps=substeps)["arclength"]


def _has_cupy_spline(eq: NumericalEquilibriumReference) -> bool:
    return type(eq.psi_spline).__name__ == "ParallaxBSpline2DCuPy"


def _trace_fieldline_cupy(
    eq: NumericalEquilibriumReference,
    r0: np.ndarray,
    z0: np.ndarray,
    dphi: float,
    *,
    substeps: int,
    phi0: float = 0.0,
    return_cupy: bool = False,
) -> dict[str, object]:
    import cupy as cp

    r = cp.asarray(r0, dtype=cp.float64).copy()
    z = cp.asarray(z0, dtype=cp.float64).copy()
    phi = cp.full_like(r, float(phi0), dtype=cp.float64)
    length = cp.zeros_like(r)
    h = float(dphi) / float(substeps)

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

    arclength = cp.abs(length)
    if return_cupy:
        return {"r": r, "z": z, "phi": phi, "arclength": arclength}
    return {
        "r": cp.asnumpy(r),
        "z": cp.asnumpy(z),
        "phi": cp.asnumpy(phi),
        "arclength": cp.asnumpy(arclength),
    }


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
