"""Composite kinetic RHS operators."""

from __future__ import annotations

import jax.numpy as jnp

from refactor.execution.jax.mms import add_vlasov_sources
from refactor.execution.jax.types import JaxStaticContext

from ..state import PlasmaState
from ..system import GyrokineticSystem, execution_static
from .advection import static_phase_space_advection
from .collisions import collision_rhs


SystemLike = GyrokineticSystem | JaxStaticContext


def pre_inductive_gyrokinetic_rhs(
    state: PlasmaState,
    system: SystemLike,
    *,
    collision_context=None,
    dfdvp=None,
    hyp_vp=None,
    collect_metrics: bool = False,
):
    """Return static advection plus collision terms before Ohm-law coupling."""

    static_df = static_phase_space_advection(
        state,
        system,
        dfdvp=dfdvp,
        hyp_vp=hyp_vp,
    )
    collision_df = collision_rhs(
        state,
        system,
        collision_context=collision_context,
    )
    metrics = {}
    if collect_metrics:
        metrics = {
            "static_max_abs": jnp.max(jnp.abs(static_df)),
            "collision_max_abs": jnp.max(jnp.abs(collision_df)),
        }
    rhs = static_df + collision_df
    static = execution_static(system)
    if static.config.run_mms:
        rhs = add_vlasov_sources(rhs, static, state.time)
    return rhs, metrics
