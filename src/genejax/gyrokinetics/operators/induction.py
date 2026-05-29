"""Inductive parallel-acceleration operators."""

from __future__ import annotations

from typing import Any

from genejax.jax.stage import finish_rhs_with_epar
from genejax.jax.types import JaxStaticContext

from genejax.gyrokinetics.state import PlasmaState
from genejax.jax.model_adapter import plasma_to_jax_state
from genejax.gyrokinetics.system import GyrokineticSystem
from genejax.jax.model_adapter import execution_static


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

    return finish_rhs_with_epar(
        plasma_to_jax_state(state),
        pre_inductive_rhs,
        parallel_electric_field,
        execution_static(system),
        dfdvp=dfdvp,
        collect_metrics=collect_metrics,
    )
