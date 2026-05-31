"""Host-in, host-out stepping through the JAX backend."""

from __future__ import annotations

from genejax.jax.integrator import make_solver_state, rk4_step
from genejax.jax.types import JaxStaticContext
from genejax.io.state import SimulationState, StaticContext

from .diagnostics import step_diagnostics_to_dict
from .state import from_jax_state, to_jax_state


def step_jax_first(
    state: SimulationState,
    host_context: StaticContext,
    static: JaxStaticContext,
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
    cached_collog=None,
) -> tuple[SimulationState, dict[str, object]]:
    """Compatibility boundary: host state in/out, JAX runtime inside."""

    solver_state = make_solver_state(
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
        cached_collog=cached_collog,
    )
    field_layout = "structured" if "jax_gmg_structured" in {field_solver, ohms_law_backend} else "compressed"
    jax_state = to_jax_state(state, host_context, field_layout=field_layout)
    out, typed_diagnostics = rk4_step(jax_state, static, solver_state)
    return from_jax_state(out, host_context), step_diagnostics_to_dict(typed_diagnostics)
