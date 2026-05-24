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
) -> dict[str, np.ndarray]:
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
