"""Collision operators."""

from __future__ import annotations

from genejax.jax.operators import (
    collision_moments as _backend_collision_moments,
    collision_rhs as _backend_collision_rhs,
    coulomb_logarithm,
)
from genejax.jax.types import JaxStaticContext

from genejax.gyrokinetics.moments import CollisionMoments
from genejax.jax.model_adapter import collision_moments_from_backend
from genejax.gyrokinetics.state import PlasmaState
from genejax.gyrokinetics.system import GyrokineticSystem
from genejax.jax.model_adapter import execution_static


SystemLike = GyrokineticSystem | JaxStaticContext


def collision_moments(state: PlasmaState, system: SystemLike) -> CollisionMoments | None:
    """Return BGK collision moments for the current kinetic state."""

    if isinstance(system, GyrokineticSystem) and system.numerics.collision_model != "bgk":
        return None
    static = execution_static(system)
    if static.config.coll_type_id != 1:
        return None
    return collision_moments_from_backend(_backend_collision_moments(state.distribution.values, static))


def collision_rhs(
    state: PlasmaState,
    system: SystemLike,
    *,
    collision_context=None,
):
    """Return the BGK collision RHS for the current kinetic state."""

    return _backend_collision_rhs(
        state.distribution.values,
        collision_context,
        execution_static(system),
    )


def collision_parameters(state: PlasmaState, system: SystemLike):
    """Return step-invariant collision parameters for the current state."""

    if isinstance(system, GyrokineticSystem) and system.numerics.collision_model != "bgk":
        return None
    static = execution_static(system)
    if static.config.coll_type_id != 1:
        return None
    backend_moments = _backend_collision_moments(state.distribution.values, static)
    return coulomb_logarithm(
        backend_moments,
        static,
    )
