"""JAX-only runtime pipeline."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..context import build_static_context_from_ref, initialize_empty_state
from ..jax_backend import (
    build_jax_static_context,
    collision_moments_jax,
    coulomb_logarithm_jax,
    from_jax_state,
    make_solver_state,
    rk4_step_jax,
    solve_fields_for_state_jax,
    to_jax_state,
)
from ..jax_backend.integrator import _evolve_stage_jax
from ..state.distribution import with_initial_distribution
from ..types import FieldState, SimulationState, SpeciesState, StateDerivative, StaticContext


def initialize_simulation(
    *,
    solve_initial_fields: bool = True,
    field_solver: str = "jax_direct",
    **kwargs,
) -> tuple[StaticContext, SimulationState]:
    """Build static context and initial state for the JAX runtime."""

    _require_jax_solver(field_solver, name="field_solver")
    context = build_static_context_from_ref(**kwargs)
    state = with_initial_distribution(initialize_empty_state(context), context)
    if solve_initial_fields:
        static = _jax_static_context_for_state(state, context)
        jax_state = to_jax_state(state, context)
        solver_state = make_solver_state(
            context,
            field_solver=field_solver,
            ohms_law_backend="jax_direct",
        )
        solved, info = solve_fields_for_state_jax(jax_state, static, solver_state)
        state = from_jax_state(solved, context)
        state = replace(state, metadata={**state.metadata, "field_solve": info})
    return context, state


def rhs(
    state: SimulationState,
    context: StaticContext,
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
) -> StateDerivative:
    """Evaluate the current full Vlasov RHS through the JAX runtime path."""

    _require_jax_solver(field_solver, name="field_solver")
    _require_jax_solver(ohms_law_backend, name="ohms_law_backend")
    static = _jax_static_context_for_state(state, context)
    jax_state = to_jax_state(state, context)
    solver_state = make_solver_state(
        context,
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
    )
    collog = None
    if static.config["coll_type"] == "bgk":
        collog = coulomb_logarithm_jax(collision_moments_jax(jax_state.f, static), static)
    df, diagnostics = _evolve_stage_jax(
        jax_state,
        static,
        solver_state,
        solve_fields_before_rhs=False,
        collog=collog,
    )
    return _state_derivative_from_jax_df(
        state,
        df,
        metadata={"schema": "genejax.refactor.runtime.rhs.jax.v1", **diagnostics},
    )


def step(
    state: SimulationState,
    context: StaticContext,
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
) -> tuple[SimulationState, dict]:
    """Advance one timestep using the JAX runtime."""

    scheme = context.run.time_loop.time_stepping_scheme.lower()
    if scheme != "rk4":
        raise ValueError(f"unsupported runtime time_stepping_scheme: {scheme!r}")
    return rk4_step(
        state,
        context,
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
    )


def rk4_step(
    state: SimulationState,
    context: StaticContext,
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
) -> tuple[SimulationState, dict]:
    """Advance one GENEX-style RK4 step through the JAX backend only."""

    _require_jax_solver(field_solver, name="field_solver")
    _require_jax_solver(ohms_law_backend, name="ohms_law_backend")
    static = _jax_static_context_for_state(state, context)
    jax_state = to_jax_state(state, context)
    solver_state = make_solver_state(
        context,
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
    )
    out, _, diagnostics = rk4_step_jax(jax_state, static, solver_state)
    return from_jax_state(out, context), diagnostics


def _jax_static_context_for_state(state: SimulationState, context: StaticContext):
    first_distribution = np.asarray(state.species[0].distribution)
    n_phi = int(first_distribution.shape[0]) if first_distribution.ndim == 4 else 1
    cache = context.metadata.setdefault("_jax_backend_cache", {})
    static = cache.get("static_context")
    if static is None or int(static.n_phi) != n_phi:
        static = build_jax_static_context(context, n_phi=n_phi)
        cache["static_context"] = static
    return static


def _state_derivative_from_jax_df(state: SimulationState, df, *, metadata: dict) -> StateDerivative:
    df_np = np.asarray(df, dtype=np.float64)
    species: list[SpeciesState] = []
    for index, item in enumerate(state.species):
        values = df_np[:, index]
        if item.distribution.ndim == 3:
            values = values[0]
        species.append(replace(item, distribution=values))
    return StateDerivative(
        fields=FieldState(
            phi=np.zeros_like(state.fields.phi),
            apar=np.zeros_like(state.fields.apar),
            bpar=np.zeros_like(state.fields.bpar),
        ),
        species=tuple(species),
        metadata=metadata,
    )


def _require_jax_solver(value: str, *, name: str) -> None:
    if value != "jax_direct":
        raise ValueError(
            f"{name}={value!r} is no longer a runtime path; use 'jax_direct'. "
            "Host NumPy/SciPy/PyAMG solves are retained only inside audit modules."
        )
