"""Ohm-law moment operators."""

from __future__ import annotations

from refactor.execution.jax.stage import compute_ohm_buffers_jax
from refactor.execution.jax.types import JaxStaticContext

from ..state import PlasmaState, plasma_to_jax_state
from ..system import GyrokineticSystem, execution_static


SystemLike = GyrokineticSystem | JaxStaticContext


def ohms_law_sources(
    state: PlasmaState,
    pre_inductive_rhs,
    system: SystemLike,
    *,
    dfdvp=None,
):
    """Return the lambda and RHS buffers for the discrete Ohm-law equation."""

    return compute_ohm_buffers_jax(
        plasma_to_jax_state(state),
        pre_inductive_rhs,
        execution_static(system),
        dfdvp=dfdvp,
    )
