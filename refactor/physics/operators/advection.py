"""Phase-space advection operators."""

from __future__ import annotations

from refactor.runtime.jax_backend.operators import static_rhs_jax
from refactor.runtime.jax_backend.types import JaxStaticContext

from ..state import PlasmaState
from ..system import GyrokineticSystem, backend_static


SystemLike = GyrokineticSystem | JaxStaticContext


def static_phase_space_advection(
    state: PlasmaState,
    system: SystemLike,
    *,
    dfdvp=None,
    hyp_vp=None,
):
    """Return the static gyrokinetic phase-space advection RHS."""

    static = backend_static(system)
    return static_rhs_jax(
        state.distribution.values,
        state.electrostatic_potential,
        state.parallel_vector_potential,
        state.parallel_magnetic_perturbation,
        static,
        dfdvp=dfdvp,
        hyp_vp=hyp_vp,
    )
