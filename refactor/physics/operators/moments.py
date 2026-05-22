"""Moment reductions used by field equations."""

from __future__ import annotations

from refactor.execution.jax.operators import field_inputs_jax
from refactor.execution.jax.types import JaxStaticContext

from ..fields import MaxwellSources, maxwell_sources_from_backend
from ..state import PlasmaState
from ..system import GyrokineticSystem, execution_static


SystemLike = GyrokineticSystem | JaxStaticContext


def maxwell_sources(state: PlasmaState, system: SystemLike) -> MaxwellSources:
    """Return quasineutrality, Ampere, and B_parallel source moments."""

    return maxwell_sources_from_backend(
        field_inputs_jax(state.distribution.values, execution_static(system))
    )
