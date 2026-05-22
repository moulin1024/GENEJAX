"""Phase-space advection operators."""

from __future__ import annotations

from refactor.execution.jax.operators import static_rhs_jax
from refactor.execution.jax.types import JaxStaticContext

from ..state import PlasmaState
from ..system import GyrokineticSystem, execution_static


SystemLike = GyrokineticSystem | JaxStaticContext


def static_phase_space_advection(
    state: PlasmaState,
    system: SystemLike,
    *,
    dfdvp=None,
    hyp_vp=None,
):
    """Return the static gyrokinetic phase-space advection RHS."""

    static = execution_static(system)
    return static_rhs_jax(
        state.distribution.values,
        state.electrostatic_potential,
        state.parallel_vector_potential,
        state.parallel_magnetic_perturbation,
        static,
        dfdvp=dfdvp,
        hyp_vp=hyp_vp,
    )
