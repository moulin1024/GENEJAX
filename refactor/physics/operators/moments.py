"""Moment reductions used by field equations."""

from __future__ import annotations

from refactor.runtime.jax_backend.operators import field_inputs_jax
from refactor.runtime.jax_backend.types import JaxStaticContext

from ..fields import MaxwellSources, maxwell_sources_from_backend
from ..state import PlasmaState
from ..system import GyrokineticSystem, backend_static


SystemLike = GyrokineticSystem | JaxStaticContext


def maxwell_sources(state: PlasmaState, system: SystemLike) -> MaxwellSources:
    """Return quasineutrality, Ampere, and B_parallel source moments."""

    return maxwell_sources_from_backend(
        field_inputs_jax(state.distribution.values, backend_static(system))
    )
