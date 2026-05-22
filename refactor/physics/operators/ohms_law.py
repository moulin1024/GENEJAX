"""Ohm-law moment operators."""

from __future__ import annotations

from refactor.runtime.jax_backend.stage import compute_ohm_buffers_jax
from refactor.runtime.jax_backend.types import JaxStaticContext

from ..state import PlasmaState, plasma_to_jax_state
from ..system import GyrokineticSystem, backend_static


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
        backend_static(system),
        dfdvp=dfdvp,
    )
