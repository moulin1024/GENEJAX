"""Collision operators."""

from __future__ import annotations

from refactor.runtime.jax_backend.operators import collision_moments_jax, collision_rhs_jax, coulomb_logarithm_jax
from refactor.runtime.jax_backend.types import JaxStaticContext

from ..state import PlasmaState
from ..system import GyrokineticSystem, backend_static


SystemLike = GyrokineticSystem | JaxStaticContext


def collision_rhs(
    state: PlasmaState,
    system: SystemLike,
    *,
    collision_context=None,
):
    """Return the BGK collision RHS for the current kinetic state."""

    return collision_rhs_jax(
        state.distribution.values,
        collision_context,
        backend_static(system),
    )


def collision_parameters(state: PlasmaState, system: SystemLike):
    """Return step-invariant collision parameters for the current state."""

    if isinstance(system, GyrokineticSystem) and system.numerics.collision_model != "bgk":
        return None
    static = backend_static(system)
    if static.config["coll_type"] != "bgk":
        return None
    return coulomb_logarithm_jax(
        collision_moments_jax(state.distribution.values, static),
        static,
    )
