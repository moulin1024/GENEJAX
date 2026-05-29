"""Runtime boundary adapter for the math-first JAX physics layer."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from genejax.workflows.context import build_static_context_from_ref
from genejax.workflows.jax_runtime import build_jax_static_context, from_jax_state, to_jax_state
from genejax.io.state import FieldState, SimulationState, SpeciesState, StateDerivative, StaticContext


def initialize_simulation(
    *,
    solve_initial_fields: bool = True,
    field_solver: str = "jax_direct",
    initial_perturbation_override: str | None = None,
    **kwargs,
) -> tuple[StaticContext, SimulationState]:
    """Build static context and initial plasma state."""

    _require_jax_direct(field_solver, name="field_solver")
    context = build_static_context_from_ref(**kwargs)
    if initial_perturbation_override is not None:
        initial_condition = replace(
            context.run.initial_condition,
            initial_perturbation=str(initial_perturbation_override),
            noise_level=0.0 if str(initial_perturbation_override) == "none" else context.run.initial_condition.noise_level,
        )
        context = replace(context, run=replace(context.run, initial_condition=initial_condition))
    from genejax.workflows.jax_runtime import initialize_jax_state

    static = build_jax_static_context(context, n_phi=int(context.run.mesh.n_points_phi))
    state = from_jax_state(initialize_jax_state(context, static), context)
    if solve_initial_fields:
        from genejax.jax.model_adapter import (
            plasma_from_jax_state,
            plasma_to_jax_state,
            system_from_static,
        )
        from genejax.gyrokinetics.state import with_fields
        from genejax.gyrokinetics import (
            solve_field_equations,
        )

        system = system_from_static(static)
        plasma = plasma_from_jax_state(to_jax_state(state, context))
        fields, info = solve_field_equations(plasma, system)
        plasma = with_fields(plasma, fields)
        state = from_jax_state(plasma_to_jax_state(plasma), context)
        state = replace(state, metadata={**state.metadata, "field_equations": info.to_dict()})
    return context, state


def rhs(state: SimulationState, context: StaticContext) -> StateDerivative:
    """Evaluate df/dt using the math-first gyrokinetic equation facade."""

    from genejax.jax.model_adapter import plasma_from_jax_state, system_from_static
    from genejax.gyrokinetics import gyrokinetic_rhs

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
        metadata={"schema": "genejax.workflows.rhs.physics.v1", **diagnostics.to_dict()},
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

    from genejax.jax.model_adapter import (
        plasma_from_jax_state,
        plasma_to_jax_state,
        system_from_static,
    )
    from genejax.gyrokinetics import rk4_step as physics_rk4_step

    _require_jax_direct(field_solver, name="field_solver")
    _require_jax_direct(ohms_law_backend, name="ohms_law_backend")
    static = _jax_static_context_for_state(state, context)
    system = system_from_static(static)
    plasma = plasma_from_jax_state(to_jax_state(state, context))
    next_plasma, diagnostics = physics_rk4_step(plasma, system)
    return from_jax_state(plasma_to_jax_state(next_plasma), context), diagnostics.to_dict()


def _jax_static_context_for_state(state: SimulationState, context: StaticContext):
    first_distribution = np.asarray(state.species[0].distribution)
    if first_distribution.ndim != 4:
        raise ValueError(
            "runtime state must be full toroidal: species distributions must have shape "
            "(n_phi, n_mesh, n_vp, n_mu)."
        )
    n_phi = int(first_distribution.shape[0])
    expected_n_phi = int(context.run.mesh.n_points_phi)
    if n_phi != expected_n_phi:
        raise ValueError(f"runtime state has n_phi={n_phi}, expected {expected_n_phi}.")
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
        if np.asarray(item.distribution).ndim != 4:
            raise ValueError("runtime derivatives require full toroidal input state")
        values = df_np[:, index]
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
