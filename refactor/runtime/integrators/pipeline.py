"""Runtime boundary adapter for the math-first JAX physics layer."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..context import build_static_context_from_ref, initialize_empty_state
from ..adapters.jax_execution import build_jax_static_context, from_jax_state, to_jax_state
from ..state.distribution import with_initial_distribution
from ..types import FieldState, SimulationState, SpeciesState, StateDerivative, StaticContext


def initialize_simulation(
    *,
    solve_initial_fields: bool = True,
    field_solver: str = "jax_direct",
    **kwargs,
) -> tuple[StaticContext, SimulationState]:
    """Build static context and initial plasma state."""

    _require_jax_direct(field_solver, name="field_solver")
    context = build_static_context_from_ref(**kwargs)
    state = with_initial_distribution(initialize_empty_state(context), context)
    if solve_initial_fields:
        from refactor.physics import (
            plasma_from_jax_state,
            plasma_to_jax_state,
            solve_field_equations,
            system_from_static,
            with_fields,
        )

        static = _jax_static_context_for_state(state, context)
        system = system_from_static(static)
        plasma = plasma_from_jax_state(to_jax_state(state, context))
        fields, info = solve_field_equations(plasma, system)
        plasma = with_fields(plasma, fields)
        state = from_jax_state(plasma_to_jax_state(plasma), context)
        state = replace(state, metadata={**state.metadata, "field_equations": info.to_dict()})
    return context, state


def rhs(state: SimulationState, context: StaticContext) -> StateDerivative:
    """Evaluate df/dt using the math-first gyrokinetic equation facade."""

    from refactor.physics import gyrokinetic_rhs, plasma_from_jax_state, system_from_static

    static = _jax_static_context_for_state(state, context)
    system = system_from_static(static)
    plasma = plasma_from_jax_state(to_jax_state(state, context))
    df, diagnostics = gyrokinetic_rhs(
        plasma,
        system,
        solve_fields_before_rhs=False,
        collision_context=None,
    )
    return _state_derivative_from_jax_df(
        state,
        df,
        metadata={"schema": "genejax.refactor.runtime.rhs.physics.v1", **diagnostics.to_dict()},
    )


def step(
    state: SimulationState,
    context: StaticContext,
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
) -> tuple[SimulationState, dict]:
    """Advance one timestep using the math-first JAX physics layer."""

    _require_jax_direct(field_solver, name="field_solver")
    _require_jax_direct(ohms_law_backend, name="ohms_law_backend")
    scheme = context.run.time_loop.time_stepping_scheme.lower()
    if scheme != "rk4":
        raise ValueError(f"unsupported runtime time_stepping_scheme: {scheme!r}")
    return rk4_step(state, context)


def rk4_step(
    state: SimulationState,
    context: StaticContext,
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
) -> tuple[SimulationState, dict]:
    """Advance one GENEX-style RK4 step through mathematical equation facades."""

    from refactor.physics import (
        plasma_from_jax_state,
        plasma_to_jax_state,
        rk4_step as physics_rk4_step,
        system_from_static,
    )

    _require_jax_direct(field_solver, name="field_solver")
    _require_jax_direct(ohms_law_backend, name="ohms_law_backend")
    static = _jax_static_context_for_state(state, context)
    system = system_from_static(static)
    plasma = plasma_from_jax_state(to_jax_state(state, context))
    next_plasma, diagnostics = physics_rk4_step(plasma, system)
    return from_jax_state(plasma_to_jax_state(next_plasma), context), diagnostics.to_dict()


def _jax_static_context_for_state(state: SimulationState, context: StaticContext):
    first_distribution = np.asarray(state.species[0].distribution)
    n_phi = int(first_distribution.shape[0]) if first_distribution.ndim == 4 else 1
    cache = context.metadata.setdefault("_jax_execution_cache", {})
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


def _require_jax_direct(value: str, *, name: str) -> None:
    if value != "jax_direct":
        raise ValueError(f"{name}={value!r} is no longer supported; use 'jax_direct'.")
