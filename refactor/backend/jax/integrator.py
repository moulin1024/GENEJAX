"""JAX-first RK4 pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np

from .field_assembly import solve_assembled_jax_direct_arrays
from .operators import collision_moments_jax, coulomb_logarithm_jax, field_inputs_jax
from .stage import (
    compute_ohm_buffers_jax,
    compute_pre_dynamic_rhs_jax,
    field_systems_for_stage_jax,
    finish_rhs_with_epar_jax,
    ohm_system_for_stage_jax,
)
from .types import (
    JaxFieldInputs,
    JaxSolveDiagnostics,
    JaxSolverState,
    JaxStageDiagnostics,
    JaxState,
    JaxStaticContext,
    JaxStepDiagnostics,
)


def make_solver_state(
    _deprecated_context=None,
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
) -> JaxSolverState:
    """Create solver state for the JAX runtime.

    The optional first positional argument is ignored and exists only for
    compatibility with older callers that passed a host runtime context.
    """

    _require_jax_direct(field_solver, name="field_solver")
    _require_jax_direct(ohms_law_backend, name="ohms_law_backend")
    return JaxSolverState(
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
    )


def rk4_step_jax(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
) -> tuple[JaxState, JaxSolverState, dict[str, Any]]:
    """Advance one GENEX-style RK4 step with JAX arrays throughout."""

    _require_jax_direct(solver_state.field_solver, name="field_solver")
    _require_jax_direct(solver_state.ohms_law_backend, name="ohms_law_backend")
    finished, diagnostics = rk4_step_jax_arrays(state, static)
    return finished, solver_state, _step_diagnostics_to_host(diagnostics)


def rk4_step_jax_arrays(
    state: JaxState,
    static: JaxStaticContext,
) -> tuple[JaxState, JaxStepDiagnostics]:
    """Advance one RK4 step and return fixed-shape JAX diagnostics."""

    import jax.numpy as jnp

    dt = static.config.dt
    nodes = (0.0, 0.5, 0.5, 1.0)
    weights = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
    initial = state
    accumulated = state
    previous_df = None
    stage_metrics = []
    collog = None
    if static.config.coll_type_id == 1:
        collog = coulomb_logarithm_jax(collision_moments_jax(initial.f, static), static)

    for stage_index, (node, weight) in enumerate(zip(nodes, weights, strict=True), start=1):
        if stage_index == 1:
            stage_state = initial
        else:
            if previous_df is None:
                raise RuntimeError("RK4 previous stage derivative is missing")
            stage_state = _state_plus_df(
                initial,
                previous_df,
                scale=jnp.asarray(node, dtype=jnp.float64) * dt,
                time=initial.time + jnp.asarray(node, dtype=jnp.float64) * dt,
                step_index=initial.step_index,
            )

        stage_df, metrics = _evolve_stage_jax(
            stage_state,
            static,
            solve_fields_before_rhs=stage_index != 1,
            collog=collog,
        )
        accumulated = _state_plus_df(
            accumulated,
            stage_df,
            scale=jnp.asarray(weight, dtype=jnp.float64) * dt,
            time=initial.time,
            step_index=initial.step_index,
        )
        previous_df = stage_df
        stage_metrics.append(metrics)

    finished_input = accumulated._replace(
        time=initial.time + dt,
        step_index=initial.step_index + 1,
    )
    final_inputs = field_inputs_jax(finished_input.f, static)
    phi, apar, bpar, final_info = _solve_fields_jax_direct(
        finished_input,
        static,
        final_inputs,
    )
    finished = replace_jax_fields(finished_input, phi=phi, apar=apar, bpar=bpar)
    diagnostics = JaxStepDiagnostics(
        dt=jnp.asarray(dt, dtype=jnp.float64),
        stages=_stack_stage_diagnostics(stage_metrics),
        final_field_solve=final_info,
        rhs_max_abs=jnp.max(jnp.abs(previous_df)) if previous_df is not None else jnp.asarray(0.0, dtype=jnp.float64),
    )
    return finished, diagnostics


def run_steps_jax(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
    *,
    n_steps: int,
) -> tuple[JaxState, JaxSolverState, list[dict[str, Any]]]:
    """Run multiple RK4 steps through the JAX backend."""

    _require_jax_direct(solver_state.field_solver, name="field_solver")
    _require_jax_direct(solver_state.ohms_law_backend, name="ohms_law_backend")
    current, diagnostics = run_steps_jax_arrays(state, static, n_steps=int(n_steps))
    return current, solver_state, _scan_diagnostics_to_host_list(diagnostics)


def run_steps_jax_arrays(
    state: JaxState,
    static: JaxStaticContext,
    *,
    n_steps: int,
) -> tuple[JaxState, JaxStepDiagnostics]:
    """Run multiple steps with a JAX scan-compatible state transition."""

    import jax
    import jax.numpy as jnp

    def body(current, _):
        next_state, diagnostics = rk4_step_jax_arrays(current, static)
        return next_state, diagnostics

    return jax.lax.scan(body, state, jnp.arange(int(n_steps), dtype=jnp.int32))


def run_production_jax(
    state: JaxState,
    static: JaxStaticContext,
    *,
    n_steps: int,
) -> tuple[JaxState, JaxStepDiagnostics]:
    """Production JAX runner: JAX state in, JAX state out, no host report."""

    return run_steps_jax_arrays(state, static, n_steps=int(n_steps))


def solve_fields_for_state_jax(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
) -> tuple[JaxState, dict[str, Any]]:
    """Return ``state`` with Maxwell fields solved through JAX sparse solve."""

    _require_jax_direct(solver_state.field_solver, name="field_solver")
    field_inputs = field_inputs_jax(state.f, static)
    phi, apar, bpar, info = _solve_fields_jax_direct(state, static, field_inputs)
    return replace_jax_fields(state, phi=phi, apar=apar, bpar=bpar), _solver_diagnostics_to_host(info)


def _evolve_stage_jax(
    stage_state: JaxState,
    static: JaxStaticContext,
    *,
    solve_fields_before_rhs: bool,
    collog,
):
    field_inputs = field_inputs_jax(stage_state.f, static)
    phi, apar, bpar, field_info = _solve_fields_jax_direct(stage_state, static, field_inputs)
    if solve_fields_before_rhs:
        stage_state = replace_jax_fields(stage_state, phi=phi, apar=apar, bpar=bpar)

    pre_dynamic_df, _pre_dynamic_metrics = compute_pre_dynamic_rhs_jax(
        stage_state,
        static,
        collog,
        collect_metrics=False,
    )
    lambda_ohm, b_ohm, dfdvp = compute_ohm_buffers_jax(
        stage_state,
        pre_dynamic_df,
        static,
    )
    e_parallel, ohms_info = _solve_ohms_jax_direct(
        stage_state,
        static,
        lambda_ohm,
        b_ohm,
    )
    rhs, _finish_metrics = finish_rhs_with_epar_jax(
        stage_state,
        pre_dynamic_df,
        e_parallel,
        static,
        dfdvp=dfdvp,
        collect_metrics=False,
    )
    return rhs, JaxStageDiagnostics(
        rhs_max_abs=_max_abs(rhs),
        field_solve=field_info,
        ohms_law=ohms_info,
    )


def replace_jax_fields(state: JaxState, *, phi, apar, bpar) -> JaxState:
    """Return ``state`` with field arrays replaced."""

    return state._replace(phi=phi, apar=apar, bpar=bpar)


def _solve_fields_jax_direct(
    state: JaxState,
    static: JaxStaticContext,
    field_inputs: JaxFieldInputs,
):
    import jax
    import jax.numpy as jnp

    n_phi = int(state.f.shape[0])

    def assemble_plane(phi_index):
        qn_data, qn_rhs, amp_data, amp_rhs = field_systems_for_stage_jax(
            field_inputs,
            static,
            phi_index,
        )
        if static.config.with_bpar:
            bpar = field_inputs.b_bpar[phi_index]
        else:
            bpar = jnp.zeros_like(field_inputs.b_bpar[phi_index])
        return qn_data, qn_rhs, amp_data, amp_rhs, bpar

    qn_data, qn_rhs, amp_data, amp_rhs, bpar_planes = jax.vmap(assemble_plane)(jnp.arange(n_phi, dtype=jnp.int32))
    phi_planes, qn_info = _map_direct_solves_jax(qn_data, qn_rhs, static)
    apar_planes, amp_info = _map_direct_solves_jax(amp_data, amp_rhs, static)
    residual_norms = jnp.stack([qn_info.max_residual_norm, amp_info.max_residual_norm], axis=-1)
    relative_residuals = jnp.stack([qn_info.max_relative_residual, amp_info.max_relative_residual], axis=-1)
    return (
        phi_planes,
        apar_planes,
        bpar_planes,
        _compact_solver_arrays_jax(residual_norms, relative_residuals),
    )


def _solve_ohms_jax_direct(
    state: JaxState,
    static: JaxStaticContext,
    lambda_ohm,
    b_ohm,
):
    import jax
    import jax.numpy as jnp

    n_phi = int(state.f.shape[0])

    data, rhs = jax.vmap(lambda phi_index: ohm_system_for_stage_jax(lambda_ohm, b_ohm, static, phi_index))(
        jnp.arange(n_phi, dtype=jnp.int32)
    )
    epar_planes, solver_info = _map_direct_solves_jax(data, rhs, static)
    return epar_planes, _compact_solver_arrays_jax(
        solver_info.max_residual_norm,
        solver_info.max_relative_residual,
    )


def _map_direct_solves_jax(data, rhs, static: JaxStaticContext):
    import jax

    def solve_one(items):
        plane_data, plane_rhs = items
        return solve_assembled_jax_direct_arrays(plane_data, plane_rhs, static)

    return jax.lax.map(solve_one, (data, rhs))


def _compact_solver_arrays_jax(residual_norms, relative_residuals) -> JaxSolveDiagnostics:
    import jax.numpy as jnp

    return JaxSolveDiagnostics(
        max_residual_norm=jnp.max(jnp.asarray(residual_norms)),
        max_relative_residual=jnp.max(jnp.asarray(relative_residuals)),
    )


def _stack_stage_diagnostics(stages: list[JaxStageDiagnostics]) -> JaxStageDiagnostics:
    import jax.numpy as jnp

    return JaxStageDiagnostics(
        rhs_max_abs=jnp.stack([stage.rhs_max_abs for stage in stages]),
        field_solve=JaxSolveDiagnostics(
            max_residual_norm=jnp.stack([stage.field_solve.max_residual_norm for stage in stages]),
            max_relative_residual=jnp.stack([stage.field_solve.max_relative_residual for stage in stages]),
        ),
        ohms_law=JaxSolveDiagnostics(
            max_residual_norm=jnp.stack([stage.ohms_law.max_residual_norm for stage in stages]),
            max_relative_residual=jnp.stack([stage.ohms_law.max_relative_residual for stage in stages]),
        ),
    )


def _max_abs(value):
    import jax.numpy as jnp

    return jnp.max(jnp.abs(value))


def _state_plus_df(state: JaxState, df, *, scale, time, step_index) -> JaxState:
    return state._replace(
        time=time,
        step_index=step_index,
        f=state.f + scale * df,
    )


def _step_diagnostics_to_host(value: JaxStepDiagnostics) -> dict[str, Any]:
    host = _host_diagnostics(value)
    stages = []
    for index in range(len(host["stages"]["rhs_max_abs"])):
        stages.append(
            {
                "stage": index + 1,
                "rhs_max_abs": host["stages"]["rhs_max_abs"][index],
                "field_solve": {
                    "max_residual_norm": host["stages"]["field_solve"]["max_residual_norm"][index],
                    "max_relative_residual": host["stages"]["field_solve"]["max_relative_residual"][index],
                },
                "ohms_law": {
                    "max_residual_norm": host["stages"]["ohms_law"]["max_residual_norm"][index],
                    "max_relative_residual": host["stages"]["ohms_law"]["max_relative_residual"][index],
                },
            }
        )
    return {
        "schema": "genejax.refactor.backend.jax.rk4_step.v3",
        "dt": host["dt"],
        "rhs_max_abs": host["rhs_max_abs"],
        "stages": stages,
        "final_field_solve": host["final_field_solve"],
    }


def _solver_diagnostics_to_host(value: JaxSolveDiagnostics) -> dict[str, Any]:
    host = _host_diagnostics(value)
    return {
        "schema": "genejax.refactor.backend.jax.solve_fields.v2",
        **host,
    }


def _scan_diagnostics_to_host_list(value: JaxStepDiagnostics) -> list[dict[str, Any]]:
    host = _host_diagnostics(value)
    n_steps = len(host["rhs_max_abs"])
    out = []
    for step_index in range(n_steps):
        stages = []
        for stage_index in range(len(host["stages"]["rhs_max_abs"][step_index])):
            stages.append(
                {
                    "stage": stage_index + 1,
                    "rhs_max_abs": host["stages"]["rhs_max_abs"][step_index][stage_index],
                    "field_solve": {
                        "max_residual_norm": host["stages"]["field_solve"]["max_residual_norm"][step_index][stage_index],
                        "max_relative_residual": host["stages"]["field_solve"]["max_relative_residual"][step_index][stage_index],
                    },
                    "ohms_law": {
                        "max_residual_norm": host["stages"]["ohms_law"]["max_residual_norm"][step_index][stage_index],
                        "max_relative_residual": host["stages"]["ohms_law"]["max_relative_residual"][step_index][stage_index],
                    },
                }
            )
        out.append(
            {
                "schema": "genejax.refactor.backend.jax.rk4_step.v3",
                "dt": host["dt"][step_index],
                "rhs_max_abs": host["rhs_max_abs"][step_index],
                "stages": stages,
                "final_field_solve": {
                    "max_residual_norm": host["final_field_solve"]["max_residual_norm"][step_index],
                    "max_relative_residual": host["final_field_solve"]["max_relative_residual"][step_index],
                },
            }
        )
    return out


def _host_diagnostics(value):
    if hasattr(value, "_asdict"):
        return {key: _host_diagnostics(item) for key, item in value._asdict().items()}
    if isinstance(value, dict):
        return {key: _host_diagnostics(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_host_diagnostics(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_host_diagnostics(item) for item in value)
    if hasattr(value, "shape"):
        arr = np.asarray(value)
        if arr.shape == ():
            return arr.item()
        return arr
    return value


def _require_jax_direct(value: str, *, name: str) -> None:
    if value != "jax_direct":
        raise ValueError(f"{name}={value!r} is no longer supported; use 'jax_direct'.")
