"""JAX-first RK4 pipeline."""

from __future__ import annotations

import jax
import jax.numpy as jnp

from refactor.numerics.time_integration import CLASSICAL_RK4_STEPPER

from .field_assembly import (
    solve_field_operator_gmg,
    solve_assembled_direct_arrays,
)
from .operators import collision_moments, coulomb_logarithm, field_inputs
from .stage import (
    compute_ohm_buffers,
    compute_pre_dynamic_rhs,
    field_operator_hierarchies_for_stage,
    field_systems_for_stage,
    finish_rhs_with_epar,
    ohm_operator_hierarchy_for_stage,
    ohm_system_for_stage,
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
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
    iterative_tol: float = 1.0e-10,
    iterative_atol: float = 1.0e-12,
    iterative_maxiter: int = 15,
) -> JaxSolverState:
    """Create solver state for the JAX runtime."""

    _require_supported_solver(field_solver, name="field_solver")
    _require_supported_solver(ohms_law_backend, name="ohms_law_backend")
    return JaxSolverState(
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
        iterative_tol=float(iterative_tol),
        iterative_atol=float(iterative_atol),
        iterative_maxiter=int(iterative_maxiter),
    )


def rk4_step(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState | None = None,
) -> tuple[JaxState, JaxStepDiagnostics]:
    """Advance one GENEX-style RK4 step and return typed JAX diagnostics."""


    if solver_state is None:
        solver_state = make_solver_state()
    _require_supported_solver(solver_state.field_solver, name="field_solver")
    _require_supported_solver(solver_state.ohms_law_backend, name="ohms_law_backend")

    dt = static.config.dt
    initial = state
    collog = None
    if static.config.coll_type_id == 1:
        collog = coulomb_logarithm(collision_moments(initial.f, static), static)

    def stage_term(_time, stage_state, _args, *, stage_index: int):
        return _evolve_stage(
            stage_state,
            static,
            solve_fields_before_rhs=stage_index != 1,
            collog=collog,
            solver_state=solver_state,
        )

    def stage_update(base, df, scale, time):
        return _state_plus_df(
            base,
            df,
            scale=scale,
            time=time,
            step_index=initial.step_index,
        )

    step_result = CLASSICAL_RK4_STEPPER.step(
        stage_term,
        initial,
        t0=initial.time,
        dt=dt,
        state_update=stage_update,
    )
    accumulated = step_result.state
    previous_df = step_result.derivative
    stage_metrics = step_result.stage_diagnostics

    finished_input = accumulated._replace(
        time=initial.time + dt,
        step_index=initial.step_index + 1,
    )
    final_inputs = field_inputs(finished_input.f, static)
    phi, apar, bpar, final_info = _solve_fields(
        finished_input,
        static,
        final_inputs,
        solver_state,
    )
    finished = replace_jax_fields(finished_input, phi=phi, apar=apar, bpar=bpar)
    diagnostics = JaxStepDiagnostics(
        dt=jnp.asarray(dt, dtype=jnp.float64),
        stages=_stack_stage_diagnostics(stage_metrics),
        final_field_solve=final_info,
        rhs_max_abs=jnp.max(jnp.abs(previous_df)) if previous_df is not None else jnp.asarray(0.0, dtype=jnp.float64),
    )
    return finished, diagnostics


def run_steps(
    state: JaxState,
    static: JaxStaticContext,
    *,
    solver_state: JaxSolverState | None = None,
    n_steps: int,
) -> tuple[JaxState, JaxStepDiagnostics]:
    """Run multiple steps with a JAX scan-compatible state transition."""


    if solver_state is None:
        solver_state = make_solver_state()
    _require_supported_solver(solver_state.field_solver, name="field_solver")
    _require_supported_solver(solver_state.ohms_law_backend, name="ohms_law_backend")

    def body(current, _):
        next_state, diagnostics = rk4_step(current, static, solver_state=solver_state)
        return next_state, diagnostics

    return jax.lax.scan(body, state, jnp.arange(int(n_steps), dtype=jnp.int32))


def run_production(
    state: JaxState,
    static: JaxStaticContext,
    *,
    solver_state: JaxSolverState | None = None,
    n_steps: int,
) -> tuple[JaxState, JaxStepDiagnostics]:
    """Production JAX runner: JAX state in, JAX state out, no host report."""

    return run_steps(state, static, solver_state=solver_state, n_steps=int(n_steps))


def compile_production_runner(
    state: JaxState,
    static: JaxStaticContext,
    *,
    solver_state: JaxSolverState | None = None,
    n_steps: int,
    donate_state: bool = True,
):
    """Lower and compile the production runner for fixed shapes/configuration."""

    if solver_state is None:
        solver_state = make_solver_state()
    _require_supported_solver(solver_state.field_solver, name="field_solver")
    _require_supported_solver(solver_state.ohms_law_backend, name="ohms_law_backend")

    def run(state_arg):
        return run_production(state_arg, static, solver_state=solver_state, n_steps=int(n_steps))

    donate_argnums = (0,) if bool(donate_state) else ()
    return jax.jit(run, donate_argnums=donate_argnums).lower(state).compile()


def solve_fields_for_state(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
) -> tuple[JaxState, JaxSolveDiagnostics]:
    """Return ``state`` with Maxwell fields solved through JAX sparse solve."""

    _require_supported_solver(solver_state.field_solver, name="field_solver")
    inputs = field_inputs(state.f, static)
    phi, apar, bpar, info = _solve_fields(state, static, inputs, solver_state)
    return replace_jax_fields(state, phi=phi, apar=apar, bpar=bpar), info


def _evolve_stage(
    stage_state: JaxState,
    static: JaxStaticContext,
    *,
    solve_fields_before_rhs: bool,
    collog,
    solver_state: JaxSolverState,
):
    inputs = field_inputs(stage_state.f, static)
    phi, apar, bpar, field_info = _solve_fields(stage_state, static, inputs, solver_state)
    if solve_fields_before_rhs:
        stage_state = replace_jax_fields(stage_state, phi=phi, apar=apar, bpar=bpar)

    pre_dynamic_df, _pre_dynamic_metrics = compute_pre_dynamic_rhs(
        stage_state,
        static,
        collog,
        collect_metrics=False,
    )
    lambda_ohm, b_ohm, dfdvp = compute_ohm_buffers(
        stage_state,
        pre_dynamic_df,
        static,
    )
    e_parallel, ohms_info = _solve_ohms(
        stage_state,
        static,
        lambda_ohm,
        b_ohm,
        solver_state,
    )
    rhs, _finish_metrics = finish_rhs_with_epar(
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


def _solve_fields(
    state: JaxState,
    static: JaxStaticContext,
    field_inputs: JaxFieldInputs,
    solver_state: JaxSolverState,
):

    n_phi = int(state.f.shape[0])
    if _uses_matrix_free_solver(solver_state.field_solver, static):
        def assemble_plane_iterative(phi_index):
            qn_coeffs, qn_rhs, qn_diag, qn_levels, amp_coeffs, amp_rhs, amp_diag, amp_levels = (
                field_operator_hierarchies_for_stage(field_inputs, static, phi_index)
            )
            if static.config.with_bpar:
                bpar = field_inputs.b_bpar[phi_index]
            else:
                bpar = jnp.zeros_like(field_inputs.b_bpar[phi_index])
            return qn_coeffs, qn_rhs, qn_diag, qn_levels, amp_coeffs, amp_rhs, amp_diag, amp_levels, bpar

        qn_coeffs, qn_rhs, qn_diag, qn_levels, amp_coeffs, amp_rhs, amp_diag, amp_levels, bpar_planes = jax.vmap(
            assemble_plane_iterative
        )(jnp.arange(n_phi, dtype=jnp.int32))
        phi_planes, qn_info = _map_matrix_free_solves(
            qn_coeffs, qn_rhs, qn_diag, static, solver_state, backend=solver_state.field_solver, level_operators=qn_levels
        )
        apar_planes, amp_info = _map_matrix_free_solves(
            amp_coeffs, amp_rhs, amp_diag, static, solver_state, backend=solver_state.field_solver, level_operators=amp_levels
        )
        residual_norms = jnp.stack([qn_info.max_residual_norm, amp_info.max_residual_norm], axis=-1)
        relative_residuals = jnp.stack([qn_info.max_relative_residual, amp_info.max_relative_residual], axis=-1)
        return (
            phi_planes,
            apar_planes,
            bpar_planes,
            _compact_solver_arrays(residual_norms, relative_residuals),
        )

    def assemble_plane(phi_index):
        qn_data, qn_rhs, amp_data, amp_rhs = field_systems_for_stage(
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
    phi_planes, qn_info = _map_direct_solves(qn_data, qn_rhs, static)
    apar_planes, amp_info = _map_direct_solves(amp_data, amp_rhs, static)
    residual_norms = jnp.stack([qn_info.max_residual_norm, amp_info.max_residual_norm], axis=-1)
    relative_residuals = jnp.stack([qn_info.max_relative_residual, amp_info.max_relative_residual], axis=-1)
    return (
        phi_planes,
        apar_planes,
        bpar_planes,
        _compact_solver_arrays(residual_norms, relative_residuals),
    )


def _solve_ohms(
    state: JaxState,
    static: JaxStaticContext,
    lambda_ohm,
    b_ohm,
    solver_state: JaxSolverState,
):

    n_phi = int(state.f.shape[0])
    if _uses_matrix_free_solver(solver_state.ohms_law_backend, static):
        coeffs, rhs, diag, levels = jax.vmap(
            lambda phi_index: ohm_operator_hierarchy_for_stage(lambda_ohm, b_ohm, static, phi_index)
        )(jnp.arange(n_phi, dtype=jnp.int32))
        epar_planes, solver_info = _map_matrix_free_solves(
            coeffs,
            rhs,
            diag,
            static,
            solver_state,
            backend=solver_state.ohms_law_backend,
            level_operators=levels,
        )
        return epar_planes, _compact_solver_arrays(
            solver_info.max_residual_norm,
            solver_info.max_relative_residual,
        )

    data, rhs = jax.vmap(lambda phi_index: ohm_system_for_stage(lambda_ohm, b_ohm, static, phi_index))(
        jnp.arange(n_phi, dtype=jnp.int32)
    )
    epar_planes, solver_info = _map_direct_solves(data, rhs, static)
    return epar_planes, _compact_solver_arrays(
        solver_info.max_residual_norm,
        solver_info.max_relative_residual,
    )


def _map_direct_solves(data, rhs, static: JaxStaticContext):

    def solve_one(items):
        plane_data, plane_rhs = items
        return solve_assembled_direct_arrays(plane_data, plane_rhs, static)

    return jax.lax.map(solve_one, (data, rhs))


def _map_matrix_free_solves(
    coeffs,
    rhs,
    diag,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
    *,
    backend: str,
    level_operators=None,
):

    def solve_one(items):
        if level_operators is None:
            plane_coeffs, plane_rhs, plane_diag = items
            plane_levels = None
        else:
            plane_coeffs, plane_rhs, plane_diag, plane_levels = items
        return solve_field_operator_gmg(
            plane_coeffs,
            plane_rhs,
            plane_diag,
            static,
            level_operators=plane_levels,
            tol=solver_state.iterative_tol,
            atol=solver_state.iterative_atol,
            maxiter=solver_state.iterative_maxiter,
        )

    if level_operators is None:
        return jax.lax.map(solve_one, (coeffs, rhs, diag))
    return jax.lax.map(solve_one, (coeffs, rhs, diag, level_operators))


def _uses_matrix_free_solver(backend: str, static: JaxStaticContext) -> bool:
    if backend == "jax_gmg":
        n_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
        if n_levels == 1:
            return False
        return True
    return False


def _compact_solver_arrays(residual_norms, relative_residuals) -> JaxSolveDiagnostics:

    return JaxSolveDiagnostics(
        max_residual_norm=jnp.max(jnp.asarray(residual_norms)),
        max_relative_residual=jnp.max(jnp.asarray(relative_residuals)),
    )


def _stack_stage_diagnostics(stages) -> JaxStageDiagnostics:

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

    return jnp.max(jnp.abs(value))


def _state_plus_df(state: JaxState, df, *, scale, time, step_index) -> JaxState:
    return state._replace(
        time=time,
        step_index=step_index,
        f=state.f + scale * df,
    )


def _require_supported_solver(value: str, *, name: str) -> None:
    if value not in {"jax_direct", "jax_gmg"}:
        raise ValueError(
            f"{name}={value!r} is not supported; use 'jax_direct' or 'jax_gmg'."
        )
