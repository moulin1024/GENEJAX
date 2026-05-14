"""SymPy-generated circular helical MMS expressions.

The symbolic definitions here are the single source of truth for the circular
MMS runtime formulas.  They are lambdified to JAX functions so callers can
evaluate the expressions on normal JAX arrays.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Callable

import jax.numpy as jnp
import sympy as sp


def _lambdify(args: tuple[sp.Symbol, ...], expression: sp.Expr) -> Callable[..., Any]:
    return sp.lambdify(
        args,
        expression,
        modules=[
            {
                "sin": jnp.sin,
                "cos": jnp.cos,
                "sqrt": jnp.sqrt,
                "atan2": jnp.arctan2,
                "exp": jnp.exp,
            },
            "jax",
        ],
    )


@lru_cache(maxsize=1)
def circular_mms_callables() -> dict[str, Callable[..., Any]]:
    """Return JAX callables generated from symbolic helical MMS formulas."""

    R, Z, phi, t, vp, mu, sigma = sp.symbols("R Z phi t vp mu sigma")
    r0, rhomin, rhomax, q = sp.symbols("r0 rhomin rhomax q")
    nrad, npol, ntor, omega = sp.symbols("nrad npol ntor omega")
    phi_amp, apar_amp, bpar_amp, apar_phase = sp.symbols("phi_amp apar_amp bpar_amp apar_phase")
    flow_amp, temp_amp = sp.symbols("flow_amp temp_amp")
    m_pol, n_tor = sp.symbols("m_pol n_tor")
    ballooning_amp, ballooning_theta0 = sp.symbols("ballooning_amp ballooning_theta0")
    harmonic_amp, harmonic_phase = sp.symbols("harmonic_amp harmonic_phase")
    phi_phase, bpar_phase = sp.symbols("phi_phase bpar_phase")

    x = R - r0
    rho = sp.sqrt(x**2 + Z**2)
    theta = sp.atan2(Z, x)
    radial_coord = (rho - rhomin) / (rhomax - rhomin)
    maxwellian = sp.exp(-(vp**2) - mu * sp.sqrt(1 + rho**2 / q**2))

    base = sp.Float("8.979356106258328e-3", 17)
    amp = sp.Float("1.7060776601890824e-1", 17)
    radial_envelope = sp.sin(sp.pi * radial_coord) ** 2
    ballooning = 1 + ballooning_amp * sp.cos(theta - ballooning_theta0)
    alpha = m_pol * theta - n_tor * phi - omega * t
    phi_exact = phi_amp * radial_envelope * ballooning * (
        sp.cos(alpha + phi_phase) + harmonic_amp * sp.cos(2 * alpha + harmonic_phase)
    )
    apar_exact = apar_amp * radial_envelope * (
        sp.cos(alpha + apar_phase) + sp.Float("0.5", 17) * harmonic_amp * sp.cos(2 * alpha + harmonic_phase - sp.Float("0.4", 17))
    )
    bpar_exact = bpar_amp * radial_envelope * ballooning * sp.sin(alpha + bpar_phase)
    epar_exact = sp.diff(apar_exact, t)
    density_shape = radial_envelope * (1 + sp.Float("0.35", 17) * sp.cos(theta - ballooning_theta0)) * (
        1 + sp.Float("0.35", 17) * sp.cos(alpha)
    )
    flow_shape = radial_envelope * sp.sin(alpha + sp.Float("0.25", 17))
    temp_shape = radial_envelope * sp.cos(alpha - sp.Float("0.35", 17))
    distribution_exact = (base + amp * density_shape) * maxwellian * (
        1
        + sigma * flow_amp * vp * flow_shape
        + temp_amp * (mu / (1 + mu) - sp.Float("0.5", 17)) * temp_shape
    )
    distribution_dt = sp.diff(distribution_exact, t)

    field_derivatives = {
        "phi_R": sp.diff(phi_exact, R),
        "phi_Z": sp.diff(phi_exact, Z),
        "phi_RR": sp.diff(phi_exact, R, 2),
        "phi_ZZ": sp.diff(phi_exact, Z, 2),
        "apar_R": sp.diff(apar_exact, R),
        "apar_Z": sp.diff(apar_exact, Z),
        "apar_RR": sp.diff(apar_exact, R, 2),
        "apar_ZZ": sp.diff(apar_exact, Z, 2),
        "epar_R": sp.diff(epar_exact, R),
        "epar_Z": sp.diff(epar_exact, Z),
        "epar_RR": sp.diff(epar_exact, R, 2),
        "epar_ZZ": sp.diff(epar_exact, Z, 2),
    }

    spatial_args = (
        R,
        Z,
        phi,
        t,
        r0,
        rhomin,
        rhomax,
        nrad,
        npol,
        ntor,
        omega,
        phi_amp,
        apar_amp,
        bpar_amp,
        apar_phase,
        m_pol,
        n_tor,
        ballooning_amp,
        ballooning_theta0,
        harmonic_amp,
        harmonic_phase,
        phi_phase,
        bpar_phase,
    )
    distribution_args = (
        R,
        Z,
        phi,
        t,
        r0,
        rhomin,
        rhomax,
        nrad,
        npol,
        ntor,
        omega,
        q,
        flow_amp,
        temp_amp,
        m_pol,
        n_tor,
        ballooning_amp,
        ballooning_theta0,
        harmonic_amp,
        harmonic_phase,
        phi_phase,
        apar_phase,
        bpar_phase,
        sigma,
        vp,
        mu,
    )
    callables = {
        "phi": _lambdify(spatial_args, phi_exact),
        "apar": _lambdify(spatial_args, apar_exact),
        "bpar": _lambdify(spatial_args, bpar_exact),
        "epar": _lambdify(spatial_args, epar_exact),
        "distribution": _lambdify(distribution_args, distribution_exact),
        "distribution_dt": _lambdify(distribution_args, distribution_dt),
    }
    for name, expression in field_derivatives.items():
        callables[name] = _lambdify(spatial_args, expression)
    return callables
