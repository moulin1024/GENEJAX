"""Inductive parallel-acceleration operators."""

from __future__ import annotations

from typing import Any

from refactor.runtime.jax_backend.stage import finish_rhs_with_epar_jax
from refactor.runtime.jax_backend.types import JaxStaticContext

from ..state import PlasmaState, plasma_to_jax_state
from ..system import GyrokineticSystem, backend_static


SystemLike = GyrokineticSystem | JaxStaticContext


def inductive_parallel_acceleration(
    state: PlasmaState,
    pre_inductive_rhs,
    parallel_electric_field,
    system: SystemLike,
    *,
    dfdvp=None,
    collect_metrics: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Add the E_parallel acceleration term to complete df/dt."""

    return finish_rhs_with_epar_jax(
        plasma_to_jax_state(state),
        pre_inductive_rhs,
        parallel_electric_field,
        backend_static(system),
        dfdvp=dfdvp,
        collect_metrics=collect_metrics,
    )
