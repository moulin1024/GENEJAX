"""Ohm-law moment operators."""

from __future__ import annotations

from genejax.jax.stage import compute_ohm_buffers
from genejax.jax.types import JaxStaticContext

from genejax.gyrokinetics.moments import OhmLawMoments
from genejax.jax.model_adapter import ohm_law_moments_from_backend
from genejax.gyrokinetics.state import PlasmaState
from genejax.jax.model_adapter import plasma_to_jax_state
from genejax.gyrokinetics.system import GyrokineticSystem
from genejax.jax.model_adapter import execution_static


SystemLike = GyrokineticSystem | JaxStaticContext


def ohms_law_moments(
    state: PlasmaState,
    pre_inductive_rhs,
    system: SystemLike,
    *,
    dfdvp=None,
):
    """Return moment buffers for the discrete Ohm-law equation."""

    lambda_parallel, rhs, dfdvp = compute_ohm_buffers(
        plasma_to_jax_state(state),
        pre_inductive_rhs,
        execution_static(system),
        dfdvp=dfdvp,
    )
    return ohm_law_moments_from_backend(lambda_parallel, rhs, dfdvp=dfdvp)


def ohms_law_sources(
    state: PlasmaState,
    pre_inductive_rhs,
    system: SystemLike,
    *,
    dfdvp=None,
):
    """Return the lambda and RHS buffers for the discrete Ohm-law equation."""

    moments = ohms_law_moments(
        state,
        pre_inductive_rhs,
        system,
        dfdvp=dfdvp,
    )
    return moments.lambda_parallel, moments.rhs, moments.dfdvp
