"""Pure functional runtime pipeline skeleton."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..state.boundary_conditions import apply_boundary_conditions
from ..operators.collisions import (
    compute_bgk_collision_rhs,
    compute_bgk_collision_rhs_jax,
    compute_collision_moments,
    compute_coulomb_logarithm,
)
from ..context import build_static_context_from_ref, initialize_empty_state
from ..state.distribution import with_initial_distribution
from ..fields.inputs import compute_field_equation_inputs
from ..fields.solve import solve_fields, solve_fields_direct
from ..fields.solve import (
    reset_field_solver_preconditioners,
    with_solved_fields,
    with_solved_fields_direct,
)
from ..state.moments import compute_moments
from ..fields.ohms_law import solve_ohms_law
from ..types import FieldState, SimulationState, StateDerivative, StaticContext
from ..operators.vlasov_rhs import (
    compute_vlasov_dynamic_rhs,
    compute_vlasov_static_rhs,
    compute_vlasov_static_rhs_jax,
)


def initialize_simulation(
    *,
    solve_initial_fields: bool = True,
    field_solver: str = "iterative",
    **kwargs,
) -> tuple[StaticContext, SimulationState]:
    """Build static context and initial state for the functional pipeline."""

    context = build_static_context_from_ref(**kwargs)
    state = with_initial_distribution(initialize_empty_state(context), context)
    if solve_initial_fields:
        state = _with_solved_fields_by_mode(state, context, field_solver=field_solver)
    return context, state


def rhs(
    state: SimulationState,
    context: StaticContext,
    *,
    static_rhs_backend: str = "jax",
) -> dict:
    """Evaluate the current RHS boundary for the JAX-native functional pipeline."""

    moments = compute_moments(state, context)
    field_inputs = compute_field_equation_inputs(state, context)
    field_state_candidate, field_solve_info = solve_fields(state, context, field_inputs)
    static_species = _compute_static_rhs_by_backend(
        state,
        context,
        static_rhs_backend=static_rhs_backend,
    )
    dynamic_species = compute_vlasov_dynamic_rhs(state, context)
    vlasov = StateDerivative(
        fields=FieldState(
            phi=np.zeros_like(state.fields.phi),
            apar=np.zeros_like(state.fields.apar),
            bpar=np.zeros_like(state.fields.bpar),
        ),
        species=tuple(
            replace(
                static_item,
                distribution=static_item.distribution + dynamic_item.distribution,
            )
            for static_item, dynamic_item in zip(static_species, dynamic_species, strict=True)
        ),
        metadata={
            "schema": "genejax.refactor.runtime.vlasov_rhs.v2",
            "static_backend": static_rhs_backend,
            "dynamic_induction": "op_rhs_vlasov_eq_dynamic_cpu_s",
        },
    )
    return {
        "schema": "genejax.refactor.runtime.rhs.v1",
        "time": float(state.time),
        "step_index": int(state.step_index),
        "n_species": len(state.species),
        "n_mesh": int(context.equilibrium.mesh_plane.r.size),
        "moments": moments,
        "field_inputs": field_inputs,
        "field_state_candidate": field_state_candidate,
        "field_solve": field_solve_info,
        "vlasov_rhs": vlasov,
    }


def step(
    state: SimulationState,
    context: StaticContext,
    *,
    backend: str = "jax",
    field_solver: str = "iterative",
    static_rhs_backend: str = "jax",
    collision_backend: str = "jax",
    ohms_law_backend: str = "iterative",
) -> tuple[SimulationState, dict]:
    """Advance one timestep using the configured scheme."""

    scheme = context.run.time_loop.time_stepping_scheme.lower()
    if scheme != "rk4":
        raise ValueError(f"unsupported runtime time_stepping_scheme: {scheme!r}")
    return rk4_step(
        state,
        context,
        backend=backend,
        field_solver=field_solver,
        static_rhs_backend=static_rhs_backend,
        collision_backend=collision_backend,
        ohms_law_backend=ohms_law_backend,
    )


def rk4_step(
    state: SimulationState,
    context: StaticContext,
    *,
    backend: str = "jax",
    field_solver: str = "iterative",
    static_rhs_backend: str = "jax",
    collision_backend: str = "jax",
    ohms_law_backend: str = "iterative",
) -> tuple[SimulationState, dict]:
    """Advance one GENEX-style RK4 step.

    This follows ``rk4_s.step_rk4`` and ``timestep_s.step_evolve``:
    stage 1 uses the fields already stored in the incoming state, while stages
    2-4 apply boundary conditions and solve Maxwell equations before evaluating
    the Vlasov RHS.  A final boundary/field solve is applied after the weighted
    distribution update.
    """

    if backend == "jax":
        from ..jax_backend import build_jax_static_context, step_jax_first

        static = _jax_static_context_for_state(state, context)
        return step_jax_first(
            state,
            context,
            static,
            field_solver=field_solver,
            ohms_law_backend=ohms_law_backend,
        )
    if backend != "host":
        raise ValueError(f"unsupported runtime backend: {backend!r}")

    dt = float(context.run.time_loop.dt)
    nodes = (0.0, 0.5, 0.5, 1.0)
    weights = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
    initial = state
    accumulated = state
    previous_k = None
    stage_reports = []
    collog = None
    if field_solver == "iterative":
        reset_field_solver_preconditioners(context, equation="quasineutrality")
    if ohms_law_backend == "iterative":
        reset_field_solver_preconditioners(context, equation="ohms_law")
    if context.run.collisions.coll_type == "bgk":
        collog = compute_coulomb_logarithm(compute_collision_moments(initial, context), context)

    for stage_index, (node, weight) in enumerate(zip(nodes, weights, strict=True), start=1):
        if stage_index == 1:
            stage_state = initial
        else:
            if previous_k is None:
                raise RuntimeError("RK4 previous stage derivative is missing")
            stage_state = _state_plus_derivative(
                initial,
                previous_k,
                scale=node * dt,
                time=float(initial.time + node * dt),
                step_index=int(initial.step_index),
            )
        stage_rhs, stage_report = _evolve_stage(
            stage_state,
            context,
            stage_index=stage_index,
            solve_fields_before_rhs=stage_index != 1,
            collog=collog,
            field_solver=field_solver,
            static_rhs_backend=static_rhs_backend,
            collision_backend=collision_backend,
            ohms_law_backend=ohms_law_backend,
        )
        accumulated = _state_plus_derivative(
            accumulated,
            stage_rhs,
            scale=weight * dt,
            time=float(initial.time),
            step_index=int(initial.step_index),
        )
        previous_k = stage_rhs
        stage_reports.append(stage_report)

    finished_input = replace(
        accumulated,
        time=float(initial.time + dt),
        step_index=int(initial.step_index + 1),
    )
    finished_after_boundary = apply_boundary_conditions(finished_input, context)
    final_fields, final_field_solve = _solve_fields_by_mode(
        finished_after_boundary,
        context,
        field_solver=field_solver,
    )
    finished = replace(
        finished_after_boundary,
        fields=final_fields,
        metadata={
            **finished_after_boundary.metadata,
            "time_integrator": "rk4",
            "field_solve": final_field_solve,
        },
    )
    diagnostics = {
        "schema": "genejax.refactor.runtime.rk4_step.v1",
        "dt": dt,
        "nodes": list(nodes),
        "weights": list(weights),
        "stages": stage_reports,
        "final_field_solve": final_field_solve,
        "static_rhs_backend": static_rhs_backend,
        "collision_backend": collision_backend,
        "ohms_law_backend": ohms_law_backend,
    }
    return finished, diagnostics


def _evolve_stage(
    state: SimulationState,
    context: StaticContext,
    *,
    stage_index: int,
    solve_fields_before_rhs: bool,
    collog: np.ndarray | None,
    field_solver: str,
    static_rhs_backend: str,
    collision_backend: str,
    ohms_law_backend: str,
):
    stage_state = apply_boundary_conditions(state, context) if solve_fields_before_rhs else state
    field_inputs = compute_field_equation_inputs(stage_state, context)
    solved_fields, field_solve_info = _solve_fields_by_mode(
        stage_state,
        context,
        field_inputs=field_inputs,
        field_solver=field_solver,
    )
    if solve_fields_before_rhs:
        stage_state = replace(
            stage_state,
            fields=solved_fields,
            metadata={**stage_state.metadata, "field_solve": field_solve_info},
        )
    moments = compute_moments(stage_state, context)
    static_species = _compute_static_rhs_by_backend(
        stage_state,
        context,
        static_rhs_backend=static_rhs_backend,
    )
    collision_species = _compute_collision_rhs_by_backend(
        stage_state,
        context,
        collog=collog,
        collision_backend=collision_backend,
    )
    pre_dynamic_species = tuple(
        replace(
            static_item,
            distribution=static_item.distribution + collision_item.distribution,
        )
        for static_item, collision_item in zip(static_species, collision_species, strict=True)
    )
    e_parallel, ohms_info = solve_ohms_law(
        stage_state,
        pre_dynamic_species,
        context,
        backend=ohms_law_backend,
    )
    dynamic_species = compute_vlasov_dynamic_rhs(
        stage_state,
        context,
        e_parallel=e_parallel,
    )
    derivative = StateDerivative(
        fields=FieldState(
            phi=np.zeros_like(stage_state.fields.phi),
            apar=np.zeros_like(stage_state.fields.apar),
            bpar=np.zeros_like(stage_state.fields.bpar),
        ),
        species=tuple(
            replace(
                pre_dynamic_item,
                distribution=pre_dynamic_item.distribution + dynamic_item.distribution,
            )
            for pre_dynamic_item, dynamic_item in zip(pre_dynamic_species, dynamic_species, strict=True)
        ),
        metadata={
            "schema": "genejax.refactor.runtime.vlasov_rhs.stage.v1",
            "static_terms": "op_rhs_vlasov_eq_static_cpu_s.structured_grid",
            "static_backend": static_rhs_backend,
            "collision_backend": collision_backend,
            "ohms_law_backend": ohms_law_backend,
            "dynamic_induction": "op_rhs_vlasov_eq_dynamic_cpu_s",
            "ohms_law": "direct_surrogate",
            "collisions": context.run.collisions.coll_type,
        },
    )
    report = {
        "stage": int(stage_index),
        "boundary_condition_applied": bool(solve_fields_before_rhs),
        "fields_used": "stage_solved" if solve_fields_before_rhs else "incoming_state",
        "field_solve": field_solve_info,
        "static_rhs_backend": static_rhs_backend,
        "collision_backend": collision_backend,
        "ohms_law_backend": ohms_law_backend,
        "ohms_law": ohms_info,
        "e_parallel_max_abs": float(np.max(np.abs(e_parallel))),
        "collision_species_max_abs": {
            item.name: float(np.max(np.abs(item.distribution)))
            for item in collision_species
        },
        "field_input_max_abs": {
            "b_qn": float(np.max(np.abs(field_inputs.b_qn))),
            "b_amps_law": float(np.max(np.abs(field_inputs.b_amps_law))),
            "b_bpar": float(np.max(np.abs(field_inputs.b_bpar))),
        },
        "moment_charge_density_max_abs": float(np.max(np.abs(moments.charge_density))),
        "rhs_species_max_abs": {
            item.name: float(np.max(np.abs(item.distribution)))
            for item in derivative.species
        },
    }
    return derivative, report


def _compute_static_rhs_by_backend(
    state: SimulationState,
    context: StaticContext,
    *,
    static_rhs_backend: str,
) -> tuple[SpeciesState, ...]:
    if static_rhs_backend == "numpy":
        return compute_vlasov_static_rhs(state, context)
    if static_rhs_backend == "jax":
        return compute_vlasov_static_rhs_jax(state, context)
    raise ValueError(f"unsupported static_rhs_backend: {static_rhs_backend!r}")


def _compute_collision_rhs_by_backend(
    state: SimulationState,
    context: StaticContext,
    *,
    collog: np.ndarray | None,
    collision_backend: str,
) -> tuple[SpeciesState, ...]:
    if collision_backend == "numpy":
        return compute_bgk_collision_rhs(state, context, collog=collog)
    if collision_backend == "jax":
        return compute_bgk_collision_rhs_jax(state, context, collog=collog)
    raise ValueError(f"unsupported collision_backend: {collision_backend!r}")


def _jax_static_context_for_state(state: SimulationState, context: StaticContext):
    from ..jax_backend import build_jax_static_context

    first_distribution = np.asarray(state.species[0].distribution)
    n_phi = int(first_distribution.shape[0]) if first_distribution.ndim == 4 else 1
    cache = context.metadata.setdefault("_jax_backend_cache", {})
    static = cache.get("static_context")
    if static is None or int(static.n_phi) != n_phi:
        static = build_jax_static_context(context, n_phi=n_phi)
        cache["static_context"] = static
    return static


def _solve_fields_by_mode(
    state: SimulationState,
    context: StaticContext,
    field_inputs=None,
    *,
    field_solver: str,
):
    if field_solver == "iterative":
        return solve_fields(state, context, field_inputs)
    if field_solver == "direct":
        return solve_fields_direct(state, context, field_inputs)
    raise ValueError(f"unsupported field_solver: {field_solver!r}")


def _with_solved_fields_by_mode(
    state: SimulationState,
    context: StaticContext,
    *,
    field_solver: str,
) -> SimulationState:
    if field_solver == "iterative":
        return with_solved_fields(state, context)
    if field_solver == "direct":
        return with_solved_fields_direct(state, context)
    raise ValueError(f"unsupported field_solver: {field_solver!r}")


def _state_plus_derivative(
    state: SimulationState,
    derivative,
    *,
    scale: float,
    time: float,
    step_index: int,
) -> SimulationState:
    by_name = {item.name: item.distribution for item in derivative.species}
    species = tuple(
        replace(
            item,
            distribution=np.asarray(item.distribution, dtype=np.float64)
            + float(scale) * by_name[item.name],
        )
        for item in state.species
    )
    return replace(
        state,
        time=float(time),
        step_index=int(step_index),
        species=species,
    )
