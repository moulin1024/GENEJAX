"""Moment reductions used by field equations."""

from __future__ import annotations

from refactor.execution.jax.moments import moments_jax
from refactor.execution.jax.operators import field_inputs_jax
from refactor.execution.jax.types import JaxStaticContext

from ..fields import MaxwellSources, maxwell_sources_from_moments
from ..moments import KineticMoments, MaxwellMoments, maxwell_moments_from_backend
from ..state import PlasmaState
from ..system import GyrokineticSystem, execution_static


SystemLike = GyrokineticSystem | JaxStaticContext


def kinetic_moments(state: PlasmaState, system: SystemLike) -> KineticMoments:
    """Return canonical kinetic moments from the distribution function."""

    backend_moments = moments_jax(state.distribution.values, execution_static(system))
    return KineticMoments(
        density=backend_moments.density,
        parallel_flow=backend_moments.parallel_flow,
        energy=backend_moments.energy,
        charge_density=backend_moments.charge_density,
    )


def maxwell_moments(state: PlasmaState, system: SystemLike) -> MaxwellMoments:
    """Return Maxwell source moments from the kinetic distribution."""

    return maxwell_moments_from_backend(
        field_inputs_jax(state.distribution.values, execution_static(system))
    )


def maxwell_sources(state: PlasmaState, system: SystemLike) -> MaxwellSources:
    """Return quasineutrality, Ampere, and B_parallel source moments."""

    return maxwell_sources_from_moments(maxwell_moments(state, system))
