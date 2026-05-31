"""JAX-first RK4 pipeline."""

from __future__ import annotations

from math import prod

import jax
import jax.numpy as jnp

from .field_assembly import (
    solve_assembled_direct_arrays,
    solve_field_operator_gmg,
    solve_field_operator_gmg_batched,
    solve_field_operator_gmg_structured_batched,
    solve_field_operator_gmg_structured_tile_batched,
    solve_field_operator_gmg_vcycle_batched,
)
from genejax.numerics.gmg_linear_solves import (
    compressed_fields_to_structured_tiles,
    is_structured_field_tiles,
    structured_tiles_to_compressed_fields,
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
    gmg_preconditioner_precision: str = "fp32",
    cached_collog=None,
) -> JaxSolverState:
    """Create solver state for the JAX runtime."""

    _require_supported_solver(field_solver, name="field_solver")
    _require_supported_solver(ohms_law_backend, name="ohms_law_backend")
    if gmg_preconditioner_precision not in {"fp64", "fp32"}:
        raise ValueError(
            f"gmg_preconditioner_precision={gmg_preconditioner_precision!r} is not supported; use 'fp64' or 'fp32'."
        )
    return JaxSolverState(
        field_solver=field_solver,
        ohms_law_backend=ohms_law_backend,
        iterative_tol=float(iterative_tol),
        iterative_atol=float(iterative_atol),
        iterative_maxiter=int(iterative_maxiter),
        gmg_preconditioner_precision=str(gmg_preconditioner_precision),
        cached_collog=cached_collog,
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
    state = _ensure_field_state_layout(state, static, solver_state)

    dt = static.config.dt
    initial = state
    collog = None
    if static.config.coll_type_id == 1:
        collog = solver_state.cached_collog
        if collog is None:
            with jax.named_scope("collision_coulomb_logarithm"):
                with jax.named_scope("collision_moments"):
                    moments = collision_moments(initial.f, static)
                collog = coulomb_logarithm(moments, static)

    nodes = (0.0, 0.5, 0.5, 1.0)
    weights = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
    accumulated = initial
    previous_df = None
    previous_stage_fields = None
    previous_e_parallel = None
    stage_metrics = []
    for stage_index, (node, weight) in enumerate(zip(nodes, weights, strict=True), start=1):
        with jax.named_scope(f"rk4_stage_{stage_index}"):
            if stage_index == 1:
                stage_state = initial
            else:
                if previous_df is None:
                    raise RuntimeError("RK previous stage derivative is missing")
                with jax.named_scope("build_stage_state"):
                    stage_state = _state_plus_df(
                        initial,
                        previous_df,
                        scale=node * dt,
                        time=initial.time + node * dt,
                        step_index=initial.step_index,
                    )
            derivative, diagnostics, stage_fields, e_parallel = _evolve_stage(
                stage_state,
                static,
                solve_fields_before_rhs=stage_index != 1,
                collog=collog,
                solver_state=solver_state,
                field_initial_guess=previous_stage_fields,
                ohm_initial_guess=previous_e_parallel,
            )
            with jax.named_scope("rk_accumulate"):
                accumulated = _state_plus_df(
                    accumulated,
                    derivative,
                    scale=weight * dt,
                    time=initial.time,
                    step_index=initial.step_index,
                )
        previous_df = derivative
        previous_stage_fields = stage_fields
        previous_e_parallel = e_parallel
        stage_metrics.append(diagnostics)

    with jax.named_scope("rk4_final_field_solve"):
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
            initial_guess=previous_stage_fields,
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
    state = _ensure_field_state_layout(state, static, solver_state)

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


def run_steps_sectioned(
    state: JaxState,
    static: JaxStaticContext,
    *,
    solver_state: JaxSolverState | None = None,
    n_steps: int,
    block_between_sections: bool = True,
) -> tuple[JaxState, JaxStepDiagnostics]:
    """Run timesteps through smaller JIT sections to reduce peak live buffers."""

    if solver_state is None:
        solver_state = make_solver_state()
    _require_supported_solver(solver_state.field_solver, name="field_solver")
    _require_supported_solver(solver_state.ohms_law_backend, name="ohms_law_backend")
    state = _ensure_field_state_layout(state, static, solver_state)

    kernels = _SectionedStepKernels(static, solver_state, block_between_sections=block_between_sections)
    diagnostics = []
    current = state
    for _ in range(int(n_steps)):
        current, step_diagnostics = kernels.step(current)
        diagnostics.append(step_diagnostics)
    return current, _stack_step_diagnostics(diagnostics)


def run_steps_stage_fused(
    state: JaxState,
    static: JaxStaticContext,
    *,
    solver_state: JaxSolverState | None = None,
    n_steps: int,
    block_between_stages: bool = False,
) -> tuple[JaxState, JaxStepDiagnostics]:
    """Run timesteps with one fused JIT executable per RK4 stage.

    This keeps the expensive stage work fused while cutting the full-step live
    range at RK stage boundaries.
    """

    if solver_state is None:
        solver_state = make_solver_state()
    _require_supported_solver(solver_state.field_solver, name="field_solver")
    _require_supported_solver(solver_state.ohms_law_backend, name="ohms_law_backend")
    state = _ensure_field_state_layout(state, static, solver_state)

    runner = make_stage_fused_runner(
        static,
        solver_state=solver_state,
        block_between_stages=block_between_stages,
    )
    return runner(state, n_steps=int(n_steps))


def make_stage_fused_runner(
    static: JaxStaticContext,
    *,
    solver_state: JaxSolverState | None = None,
    block_between_stages: bool = False,
    split_accumulate: bool = False,
):
    """Create a reusable stage-fused runner with cached JIT kernels."""

    if solver_state is None:
        solver_state = make_solver_state()
    _require_supported_solver(solver_state.field_solver, name="field_solver")
    _require_supported_solver(solver_state.ohms_law_backend, name="ohms_law_backend")

    kernels = _StageFusedStepKernels(
        static,
        solver_state,
        block_between_stages=block_between_stages,
        split_accumulate=split_accumulate,
    )

    def run(state: JaxState, *, n_steps: int) -> tuple[JaxState, JaxStepDiagnostics]:
        diagnostics = []
        current = _ensure_field_state_layout(state, static, solver_state)
        for _ in range(int(n_steps)):
            current, step_diagnostics = kernels.step(current)
            diagnostics.append(step_diagnostics)
        return current, _stack_step_diagnostics(diagnostics)

    run.precompile = kernels.precompile
    return run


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
    state = _ensure_field_state_layout(state, static, solver_state)

    def run(state_arg):
        return run_production(state_arg, static, solver_state=solver_state, n_steps=int(n_steps))

    donate_argnums = (0,) if bool(donate_state) else ()
    return jax.jit(run, donate_argnums=donate_argnums).lower(state).compile()


def _emit_precompile_progress(progress, event: str, name: str, index: int, total: int) -> None:
    if progress is not None:
        progress(event, name, int(index), int(total))


class _StageFusedStepKernels:
    def __init__(
        self,
        static: JaxStaticContext,
        solver_state: JaxSolverState,
        *,
        block_between_stages: bool,
        split_accumulate: bool = False,
    ):
        self.static = static
        self.solver_state = solver_state
        self.block_between_stages = bool(block_between_stages)
        self.split_accumulate = bool(split_accumulate)
        def collog_fn(state_arg):
            with jax.named_scope("collision_coulomb_logarithm"):
                with jax.named_scope("collision_moments"):
                    moments = collision_moments(state_arg.f, static)
                return coulomb_logarithm(moments, static)

        def accumulate_fn(accumulated_arg, derivative_arg, scale_arg, time_arg, step_index_arg):
            with jax.named_scope("rk_accumulate"):
                return _state_plus_df(
                    accumulated_arg,
                    derivative_arg,
                    scale=scale_arg,
                    time=time_arg,
                    step_index=step_index_arg,
                )

        self.collog_fn = jax.jit(collog_fn)
        self.accumulate_fn = jax.jit(accumulate_fn)
        self.stage_fns = tuple(
            self._make_stage_fn(stage_index, node, weight)
            for stage_index, (node, weight) in enumerate(
                zip((0.0, 0.5, 0.5, 1.0), (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0), strict=True),
                start=1,
            )
        )
        self.final_fn = jax.jit(
            lambda initial_arg, accumulated_arg, rhs_max_abs_arg, phi_x0, apar_x0, bpar_x0: self._finalize_step(
                initial_arg,
                accumulated_arg,
                rhs_max_abs_arg,
                (phi_x0, apar_x0, bpar_x0),
            )
        )

    def precompile(self, state: JaxState, progress=None):
        initial = _ensure_field_state_layout(state, self.static, self.solver_state)
        if int(self.static.config.coll_type_id) == 1 and self.solver_state.cached_collog is None:
            _emit_precompile_progress(progress, "start", "collog", 0, 0)
            self.collog_fn = self.collog_fn.lower(initial).compile()
            _emit_precompile_progress(progress, "done", "collog", 0, 0)
            collog = self.collog_fn(initial)
            _block_until_ready(collog)
        else:
            collog = self.solver_state.cached_collog

        accumulated = initial
        previous_df = None
        rhs_max_abs = jnp.asarray(0.0, dtype=jnp.float64)
        phi_x0 = initial.phi
        apar_x0 = initial.apar
        bpar_x0 = initial.bpar
        epar_x0 = jnp.zeros_like(initial.phi)

        compiled_stage_fns = []
        for stage_index, stage_fn in enumerate(self.stage_fns):
            stage_number = int(stage_index) + 1
            if self.split_accumulate:
                if stage_index == 0:
                    _emit_precompile_progress(progress, "start", "stage", stage_number, 4)
                    compiled_stage = stage_fn.lower(
                        initial,
                        phi_x0,
                        apar_x0,
                        bpar_x0,
                        epar_x0,
                        collog,
                    ).compile()
                    _emit_precompile_progress(progress, "done", "stage", stage_number, 4)
                    previous_df, diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0 = compiled_stage(
                        initial,
                        phi_x0,
                        apar_x0,
                        bpar_x0,
                        epar_x0,
                        collog,
                    )
                else:
                    _emit_precompile_progress(progress, "start", "stage", stage_number, 4)
                    compiled_stage = stage_fn.lower(
                        initial,
                        previous_df,
                        phi_x0,
                        apar_x0,
                        bpar_x0,
                        epar_x0,
                        collog,
                    ).compile()
                    _emit_precompile_progress(progress, "done", "stage", stage_number, 4)
                    previous_df, diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0 = compiled_stage(
                        initial,
                        previous_df,
                        phi_x0,
                        apar_x0,
                        bpar_x0,
                        epar_x0,
                        collog,
                    )
                rhs_max_abs = diagnostics.rhs_max_abs
                scale = jnp.asarray(
                    (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)[stage_index] * self.static.config.dt,
                    dtype=jnp.float64,
                )
                if stage_index == 0:
                    _emit_precompile_progress(progress, "start", "accumulate", 0, 0)
                    self.accumulate_fn = self.accumulate_fn.lower(
                        accumulated,
                        previous_df,
                        scale,
                        initial.time,
                        initial.step_index,
                    ).compile()
                    _emit_precompile_progress(progress, "done", "accumulate", 0, 0)
                accumulated = self.accumulate_fn(accumulated, previous_df, scale, initial.time, initial.step_index)
            else:
                if stage_index == 0:
                    _emit_precompile_progress(progress, "start", "stage", stage_number, 4)
                    compiled_stage = stage_fn.lower(
                        initial,
                        accumulated,
                        phi_x0,
                        apar_x0,
                        bpar_x0,
                        epar_x0,
                        collog,
                    ).compile()
                    _emit_precompile_progress(progress, "done", "stage", stage_number, 4)
                    accumulated, previous_df, diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0 = compiled_stage(
                        initial,
                        accumulated,
                        phi_x0,
                        apar_x0,
                        bpar_x0,
                        epar_x0,
                        collog,
                    )
                else:
                    _emit_precompile_progress(progress, "start", "stage", stage_number, 4)
                    compiled_stage = stage_fn.lower(
                        initial,
                        accumulated,
                        previous_df,
                        phi_x0,
                        apar_x0,
                        bpar_x0,
                        epar_x0,
                        collog,
                    ).compile()
                    _emit_precompile_progress(progress, "done", "stage", stage_number, 4)
                    accumulated, previous_df, diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0 = compiled_stage(
                        initial,
                        accumulated,
                        previous_df,
                        phi_x0,
                        apar_x0,
                        bpar_x0,
                        epar_x0,
                        collog,
                    )
                rhs_max_abs = diagnostics.rhs_max_abs
            _block_until_ready((accumulated, previous_df, phi_x0, apar_x0, bpar_x0, epar_x0))
            compiled_stage_fns.append(compiled_stage)

        self.stage_fns = tuple(compiled_stage_fns)
        _emit_precompile_progress(progress, "start", "final", 0, 0)
        self.final_fn = self.final_fn.lower(
            initial,
            accumulated,
            rhs_max_abs,
            phi_x0,
            apar_x0,
            bpar_x0,
        ).compile()
        _emit_precompile_progress(progress, "done", "final", 0, 0)
        return self

    def _make_stage_fn(self, stage_index: int, node: float, weight: float):
        solve_fields_before_rhs = bool(stage_index != 1)
        node_value = float(node)
        weight_value = float(weight)

        if self.split_accumulate:
            if stage_index == 1:
                def first_stage_fn(
                    initial,
                    phi_x0,
                    apar_x0,
                    bpar_x0,
                    epar_x0,
                    collog,
                ):
                    with jax.named_scope("rk4_stage_1"):
                        derivative, diagnostics, stage_fields, e_parallel = _evolve_stage(
                            initial,
                            self.static,
                            solve_fields_before_rhs=False,
                            collog=collog,
                            solver_state=self.solver_state,
                            field_initial_guess=(phi_x0, apar_x0, bpar_x0),
                            ohm_initial_guess=epar_x0,
                        )
                    return (
                        derivative,
                        diagnostics,
                        stage_fields[0],
                        stage_fields[1],
                        stage_fields[2],
                        e_parallel,
                    )

                return jax.jit(first_stage_fn)

            def stage_fn(
                initial,
                previous_df,
                phi_x0,
                apar_x0,
                bpar_x0,
                epar_x0,
                collog,
            ):
                dt = self.static.config.dt
                with jax.named_scope(f"rk4_stage_{stage_index}"):
                    if stage_index == 1:
                        stage_state = initial
                    else:
                        with jax.named_scope("build_stage_state"):
                            stage_state = _state_plus_df(
                                initial,
                                previous_df,
                                scale=node_value * dt,
                                time=initial.time + node_value * dt,
                                step_index=initial.step_index,
                            )
                    derivative, diagnostics, stage_fields, e_parallel = _evolve_stage(
                        stage_state,
                        self.static,
                        solve_fields_before_rhs=solve_fields_before_rhs,
                        collog=collog,
                        solver_state=self.solver_state,
                        field_initial_guess=(phi_x0, apar_x0, bpar_x0),
                        ohm_initial_guess=epar_x0,
                    )
                return (
                    derivative,
                    diagnostics,
                    stage_fields[0],
                    stage_fields[1],
                    stage_fields[2],
                    e_parallel,
                )

            return jax.jit(stage_fn)

        if stage_index == 1:
            def first_stage_fn(
                initial,
                accumulated,
                phi_x0,
                apar_x0,
                bpar_x0,
                epar_x0,
                collog,
            ):
                with jax.named_scope("rk4_stage_1"):
                    derivative, diagnostics, stage_fields, e_parallel = _evolve_stage(
                        initial,
                        self.static,
                        solve_fields_before_rhs=False,
                        collog=collog,
                        solver_state=self.solver_state,
                        field_initial_guess=(phi_x0, apar_x0, bpar_x0),
                        ohm_initial_guess=epar_x0,
                    )
                    with jax.named_scope("rk_accumulate"):
                        next_accumulated = _state_plus_df(
                            accumulated,
                            derivative,
                            scale=weight_value * self.static.config.dt,
                            time=initial.time,
                            step_index=initial.step_index,
                        )
                return (
                    next_accumulated,
                    derivative,
                    diagnostics,
                    stage_fields[0],
                    stage_fields[1],
                    stage_fields[2],
                    e_parallel,
                )

            return jax.jit(first_stage_fn)

        def stage_fn(
            initial,
            accumulated,
            previous_df,
            phi_x0,
            apar_x0,
            bpar_x0,
            epar_x0,
            collog,
        ):
            dt = self.static.config.dt
            with jax.named_scope(f"rk4_stage_{stage_index}"):
                if stage_index == 1:
                    stage_state = initial
                else:
                    with jax.named_scope("build_stage_state"):
                        stage_state = _state_plus_df(
                            initial,
                            previous_df,
                            scale=node_value * dt,
                            time=initial.time + node_value * dt,
                            step_index=initial.step_index,
                        )
                derivative, diagnostics, stage_fields, e_parallel = _evolve_stage(
                    stage_state,
                    self.static,
                    solve_fields_before_rhs=solve_fields_before_rhs,
                    collog=collog,
                    solver_state=self.solver_state,
                    field_initial_guess=(phi_x0, apar_x0, bpar_x0),
                    ohm_initial_guess=epar_x0,
                )
                with jax.named_scope("rk_accumulate"):
                    next_accumulated = _state_plus_df(
                        accumulated,
                        derivative,
                        scale=weight_value * dt,
                        time=initial.time,
                        step_index=initial.step_index,
                    )
            return (
                next_accumulated,
                derivative,
                diagnostics,
                stage_fields[0],
                stage_fields[1],
                stage_fields[2],
                e_parallel,
            )

        return jax.jit(stage_fn)

    def step(self, state: JaxState) -> tuple[JaxState, JaxStepDiagnostics]:
        initial = _ensure_field_state_layout(state, self.static, self.solver_state)
        collog = self.solver_state.cached_collog
        if int(self.static.config.coll_type_id) == 1 and collog is None:
            with jax.profiler.TraceAnnotation("genejax.physics.collision_coulomb_logarithm"):
                collog = self.collog_fn(initial)
                self._block(collog)

        accumulated = initial
        previous_df = None
        rhs_max_abs = jnp.asarray(0.0, dtype=jnp.float64)
        phi_x0 = initial.phi
        apar_x0 = initial.apar
        bpar_x0 = initial.bpar
        epar_x0 = jnp.zeros_like(initial.phi)
        stage_metrics = []

        weights = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
        for stage_index, stage_fn in enumerate(self.stage_fns):
            stage_number = int(stage_index) + 1
            with jax.profiler.TraceAnnotation(
                "genejax.physics.rk4_stage",
                stage=stage_number,
            ):
                if self.split_accumulate:
                    if stage_index == 0:
                        previous_df, diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0 = stage_fn(
                            initial,
                            phi_x0,
                            apar_x0,
                            bpar_x0,
                            epar_x0,
                            collog,
                        )
                    else:
                        previous_df, diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0 = stage_fn(
                            initial,
                            previous_df,
                            phi_x0,
                            apar_x0,
                            bpar_x0,
                            epar_x0,
                            collog,
                        )
                    with jax.profiler.TraceAnnotation(
                        "genejax.physics.rk_accumulate",
                        stage=stage_number,
                    ):
                        accumulated = self.accumulate_fn(
                            accumulated,
                            previous_df,
                            jnp.asarray(weights[stage_index] * self.static.config.dt, dtype=jnp.float64),
                            initial.time,
                            initial.step_index,
                        )
                else:
                    if stage_index == 0:
                        accumulated, previous_df, diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0 = stage_fn(
                            initial,
                            accumulated,
                            phi_x0,
                            apar_x0,
                            bpar_x0,
                            epar_x0,
                            collog,
                        )
                    else:
                        accumulated, previous_df, diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0 = stage_fn(
                            initial,
                            accumulated,
                            previous_df,
                            phi_x0,
                            apar_x0,
                            bpar_x0,
                            epar_x0,
                            collog,
                        )
                self._block((accumulated, previous_df, diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0))
            rhs_max_abs = diagnostics.rhs_max_abs
            stage_metrics.append(diagnostics)

        with jax.profiler.TraceAnnotation("genejax.physics.final_field_solve"):
            finished, final_info, rhs_max_abs = self.final_fn(
                initial,
                accumulated,
                rhs_max_abs,
                phi_x0,
                apar_x0,
                bpar_x0,
            )
            self._block((finished, final_info, rhs_max_abs))
        return (
            finished,
            JaxStepDiagnostics(
                dt=jnp.asarray(self.static.config.dt, dtype=jnp.float64),
                stages=_stack_stage_diagnostics(stage_metrics),
                final_field_solve=final_info,
                rhs_max_abs=rhs_max_abs,
            ),
        )

    def _finalize_step(self, initial, accumulated, rhs_max_abs, previous_stage_fields):
        with jax.named_scope("rk4_final_field_solve"):
            finished_input = accumulated._replace(
                time=initial.time + self.static.config.dt,
                step_index=initial.step_index + 1,
            )
            with jax.named_scope("field_inputs"):
                final_inputs = field_inputs(finished_input.f, self.static)
            with jax.named_scope("field_solve"):
                phi, apar, bpar, final_info = _solve_fields(
                    finished_input,
                    self.static,
                    final_inputs,
                    self.solver_state,
                    initial_guess=previous_stage_fields,
                )
            with jax.named_scope("replace_final_fields"):
                finished = replace_jax_fields(finished_input, phi=phi, apar=apar, bpar=bpar)
        return finished, final_info, rhs_max_abs

    def _block(self, value) -> None:
        if self.block_between_stages:
            _block_until_ready(value)


class _SectionedStepKernels:
    def __init__(
        self,
        static: JaxStaticContext,
        solver_state: JaxSolverState,
        *,
        block_between_sections: bool,
    ):
        self.static = static
        self.solver_state = solver_state
        self.block_between_sections = bool(block_between_sections)
        def collog_fn(state_arg):
            with jax.named_scope("collision_coulomb_logarithm"):
                with jax.named_scope("collision_moments"):
                    moments = collision_moments(state_arg.f, static)
                return coulomb_logarithm(moments, static)

        self.collog_fn = jax.jit(collog_fn)
        self.field_inputs_fn = jax.jit(lambda state_arg: field_inputs(state_arg.f, static))
        self.field_solve_fn = jax.jit(
            lambda state_arg, inputs_arg, phi_x0, apar_x0, bpar_x0: _solve_fields(
                state_arg,
                static,
                inputs_arg,
                solver_state,
                initial_guess=(phi_x0, apar_x0, bpar_x0),
            )
        )
        self.pre_dynamic_fn = jax.jit(
            lambda state_arg, collog_arg: compute_pre_dynamic_rhs(
                state_arg,
                static,
                collog_arg,
                collect_metrics=False,
            )[0]
        )
        self.ohm_buffers_fn = jax.jit(
            lambda state_arg, pre_dynamic_arg: compute_ohm_buffers(
                state_arg,
                pre_dynamic_arg,
                static,
            )
        )
        self.ohm_solve_fn = jax.jit(
            lambda state_arg, lambda_arg, b_arg, epar_x0: _solve_ohms(
                state_arg,
                static,
                lambda_arg,
                b_arg,
                solver_state,
                initial_guess=epar_x0,
            )
        )
        self.finish_rhs_fn = jax.jit(
            lambda state_arg, pre_dynamic_arg, e_parallel_arg: finish_rhs_with_epar(
                state_arg,
                pre_dynamic_arg,
                e_parallel_arg,
                static,
                collect_metrics=False,
            )[0]
        )
        self.state_plus_df_fn = jax.jit(
            lambda state_arg, df_arg, scale_arg, time_arg, step_index_arg: _state_plus_df(
                state_arg,
                df_arg,
                scale=scale_arg,
                time=time_arg,
                step_index=step_index_arg,
            )
        )
        self.replace_fields_fn = jax.jit(
            lambda state_arg, phi_arg, apar_arg, bpar_arg: replace_jax_fields(
                state_arg,
                phi=phi_arg,
                apar=apar_arg,
                bpar=bpar_arg,
            )
        )
        self.finalize_input_fn = jax.jit(
            lambda state_arg, time_arg, step_index_arg: state_arg._replace(
                time=time_arg,
                step_index=step_index_arg,
            )
        )
        self.max_abs_fn = jax.jit(lambda value: _max_abs(value))

    def step(self, state: JaxState) -> tuple[JaxState, JaxStepDiagnostics]:
        static = self.static
        solver_state = self.solver_state
        dt = static.config.dt
        initial = _ensure_field_state_layout(state, static, solver_state)
        collog = solver_state.cached_collog
        if int(static.config.coll_type_id) == 1 and collog is None:
            with jax.profiler.TraceAnnotation("genejax.physics.collision_coulomb_logarithm"):
                collog = self.collog_fn(initial)
                self._block(collog)

        nodes = (0.0, 0.5, 0.5, 1.0)
        weights = (1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0)
        accumulated = initial
        previous_df = None
        previous_stage_fields = (initial.phi, initial.apar, initial.bpar)
        previous_e_parallel = jnp.zeros_like(initial.phi)
        stage_metrics = []

        for stage_index, (node, weight) in enumerate(zip(nodes, weights, strict=True), start=1):
            with jax.profiler.TraceAnnotation("genejax.physics.rk4_stage", stage=int(stage_index)):
                if stage_index == 1:
                    stage_state = initial
                else:
                    with jax.profiler.TraceAnnotation(
                        "genejax.physics.build_stage_state",
                        stage=int(stage_index),
                    ):
                        stage_state = self.state_plus_df_fn(
                            initial,
                            previous_df,
                            jnp.asarray(node * dt, dtype=jnp.float64),
                            initial.time + node * dt,
                            initial.step_index,
                        )
                        self._block(stage_state)

                derivative, diagnostics, stage_fields, e_parallel = self._evolve_stage(
                    stage_state,
                    solve_fields_before_rhs=stage_index != 1,
                    collog=collog,
                    field_initial_guess=previous_stage_fields,
                    ohm_initial_guess=previous_e_parallel,
                    stage_index=int(stage_index),
                )
                with jax.profiler.TraceAnnotation(
                    "genejax.physics.rk_accumulate",
                    stage=int(stage_index),
                ):
                    accumulated = self.state_plus_df_fn(
                        accumulated,
                        derivative,
                        jnp.asarray(weight * dt, dtype=jnp.float64),
                        initial.time,
                        initial.step_index,
                    )
                    self._block(accumulated)
            previous_df = derivative
            previous_stage_fields = stage_fields
            previous_e_parallel = e_parallel
            stage_metrics.append(diagnostics)

        with jax.profiler.TraceAnnotation("genejax.physics.finalize_step_metadata"):
            finished_input = self.finalize_input_fn(
                accumulated,
                initial.time + dt,
                initial.step_index + 1,
            )
            self._block(finished_input)
        with jax.profiler.TraceAnnotation("genejax.physics.final_field_inputs"):
            final_inputs = self.field_inputs_fn(finished_input)
            self._block(final_inputs)
        with jax.profiler.TraceAnnotation("genejax.physics.final_field_solve"):
            phi, apar, bpar, final_info = self.field_solve_fn(
                finished_input,
                final_inputs,
                previous_stage_fields[0],
                previous_stage_fields[1],
                previous_stage_fields[2],
            )
            self._block((phi, apar, bpar, final_info))
        with jax.profiler.TraceAnnotation("genejax.physics.replace_final_fields"):
            finished = self.replace_fields_fn(finished_input, phi, apar, bpar)
            self._block(finished)
        with jax.profiler.TraceAnnotation("genejax.physics.rhs_max_abs"):
            rhs_max_abs = self.max_abs_fn(previous_df)
            self._block(rhs_max_abs)
        return (
            finished,
            JaxStepDiagnostics(
                dt=jnp.asarray(dt, dtype=jnp.float64),
                stages=_stack_stage_diagnostics(stage_metrics),
                final_field_solve=final_info,
                rhs_max_abs=rhs_max_abs,
            ),
        )

    def _evolve_stage(
        self,
        stage_state: JaxState,
        *,
        solve_fields_before_rhs: bool,
        collog,
        field_initial_guess,
        ohm_initial_guess,
        stage_index: int,
    ):
        with jax.profiler.TraceAnnotation("genejax.physics.field_inputs", stage=int(stage_index)):
            inputs = self.field_inputs_fn(stage_state)
            self._block(inputs)
        with jax.profiler.TraceAnnotation("genejax.physics.field_solve_qn_ampere", stage=int(stage_index)):
            phi, apar, bpar, field_info = self.field_solve_fn(
                stage_state,
                inputs,
                field_initial_guess[0],
                field_initial_guess[1],
                field_initial_guess[2],
            )
            self._block((phi, apar, bpar, field_info))
        if solve_fields_before_rhs:
            with jax.profiler.TraceAnnotation("genejax.physics.replace_stage_fields", stage=int(stage_index)):
                stage_state = self.replace_fields_fn(stage_state, phi, apar, bpar)
                self._block(stage_state)

        with jax.profiler.TraceAnnotation("genejax.physics.static_collision_rhs", stage=int(stage_index)):
            pre_dynamic_df = self.pre_dynamic_fn(stage_state, collog)
            self._block(pre_dynamic_df)
        with jax.profiler.TraceAnnotation("genejax.physics.ohms_inputs", stage=int(stage_index)):
            lambda_ohm, b_ohm, _dfdvp = self.ohm_buffers_fn(stage_state, pre_dynamic_df)
            self._block((lambda_ohm, b_ohm))
        with jax.profiler.TraceAnnotation("genejax.physics.ohms_solve", stage=int(stage_index)):
            e_parallel, ohms_info = self.ohm_solve_fn(
                stage_state,
                lambda_ohm,
                b_ohm,
                ohm_initial_guess,
            )
            self._block((e_parallel, ohms_info))
        with jax.profiler.TraceAnnotation("genejax.physics.dynamic_rhs", stage=int(stage_index)):
            rhs = self.finish_rhs_fn(stage_state, pre_dynamic_df, e_parallel)
            self._block(rhs)
        with jax.profiler.TraceAnnotation("genejax.physics.rhs_max_abs", stage=int(stage_index)):
            rhs_max_abs = self.max_abs_fn(rhs)
            self._block(rhs_max_abs)
        return (
            rhs,
            JaxStageDiagnostics(
                rhs_max_abs=rhs_max_abs,
                field_solve=field_info,
                ohms_law=ohms_info,
            ),
            (phi, apar, bpar),
            e_parallel,
        )

    def _block(self, value) -> None:
        if self.block_between_sections:
            _block_until_ready(value)


def solve_fields_for_state(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
) -> tuple[JaxState, JaxSolveDiagnostics]:
    """Return ``state`` with Maxwell fields solved through JAX sparse solve."""

    _require_supported_solver(solver_state.field_solver, name="field_solver")
    state = _ensure_field_state_layout(state, static, solver_state)
    inputs = field_inputs(state.f, static)
    phi, apar, bpar, info = _solve_fields(
        state,
        static,
        inputs,
        solver_state,
        initial_guess=(state.phi, state.apar, state.bpar),
    )
    return replace_jax_fields(state, phi=phi, apar=apar, bpar=bpar), info


def _evolve_stage(
    stage_state: JaxState,
    static: JaxStaticContext,
    *,
    solve_fields_before_rhs: bool,
    collog,
    solver_state: JaxSolverState,
    field_initial_guess=None,
    ohm_initial_guess=None,
):
    with jax.named_scope("field_inputs"):
        inputs = field_inputs(stage_state.f, static)
    with jax.named_scope("field_solve"):
        phi, apar, bpar, field_info = _solve_fields(
            stage_state,
            static,
            inputs,
            solver_state,
            initial_guess=field_initial_guess,
        )
    if solve_fields_before_rhs:
        with jax.named_scope("replace_stage_fields"):
            stage_state = replace_jax_fields(stage_state, phi=phi, apar=apar, bpar=bpar)

    with jax.named_scope("pre_dynamic_rhs"):
        pre_dynamic_df, _pre_dynamic_metrics = compute_pre_dynamic_rhs(
            stage_state,
            static,
            collog,
            collect_metrics=False,
        )
    with jax.named_scope("ohms_inputs"):
        lambda_ohm, b_ohm, dfdvp = compute_ohm_buffers(
            stage_state,
            pre_dynamic_df,
            static,
        )
    with jax.named_scope("ohms_solve"):
        e_parallel, ohms_info = _solve_ohms(
            stage_state,
            static,
            lambda_ohm,
            b_ohm,
            solver_state,
            initial_guess=ohm_initial_guess,
        )
    with jax.named_scope("finish_rhs"):
        rhs, _finish_metrics = finish_rhs_with_epar(
            stage_state,
            pre_dynamic_df,
            e_parallel,
            static,
            dfdvp=dfdvp,
            collect_metrics=False,
        )
    return (
        rhs,
        JaxStageDiagnostics(
            rhs_max_abs=_max_abs(rhs),
            field_solve=field_info,
            ohms_law=ohms_info,
        ),
        (phi, apar, bpar),
        e_parallel,
    )


def replace_jax_fields(state: JaxState, *, phi, apar, bpar) -> JaxState:
    """Return ``state`` with field arrays replaced."""

    return state._replace(phi=phi, apar=apar, bpar=bpar)


def _solve_fields(
    state: JaxState,
    static: JaxStaticContext,
    field_inputs: JaxFieldInputs,
    solver_state: JaxSolverState,
    *,
    initial_guess=None,
):

    n_phi = int(state.f.shape[0])
    if solver_state.field_solver == "jax_gmg_structured":
        field_inputs = _field_inputs_to_structured_tiles(field_inputs, static)
    if initial_guess is None:
        phi_x0, apar_x0 = state.phi, state.apar
    else:
        phi_x0, apar_x0, _bpar_x0 = initial_guess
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

        with jax.named_scope("field_assembly"):
            qn_coeffs, qn_rhs, qn_diag, qn_levels, amp_coeffs, amp_rhs, amp_diag, amp_levels, bpar_planes = jax.vmap(
                assemble_plane_iterative
            )(jnp.arange(n_phi, dtype=jnp.int32))
        with jax.named_scope("qn_ampere_batch_solve"):
            field_solution_batch, field_info = _map_matrix_free_solves(
                _stack_field_solve_system_axis(qn_coeffs, amp_coeffs),
                _stack_field_solve_system_axis(qn_rhs, amp_rhs),
                _stack_field_solve_system_axis(qn_diag, amp_diag),
                static,
                solver_state,
                backend=solver_state.field_solver,
                level_operators=_stack_level_operator_system_axis(qn_levels, amp_levels),
                x0=_stack_field_solve_system_axis(phi_x0, apar_x0),
            )
        phi_planes = field_solution_batch[0]
        apar_planes = field_solution_batch[1]
        if solver_state.field_solver == "jax_gmg_structured":
            bpar_planes = compressed_fields_to_structured_tiles(bpar_planes, static)
        return (
            phi_planes,
            apar_planes,
            bpar_planes,
            field_info,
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

    with jax.named_scope("field_assembly"):
        qn_data, qn_rhs, amp_data, amp_rhs, bpar_planes = jax.vmap(assemble_plane)(
            jnp.arange(n_phi, dtype=jnp.int32)
        )
    with jax.named_scope("quasineutrality_solve"):
        phi_planes, qn_info = _map_direct_solves(qn_data, qn_rhs, static)
    with jax.named_scope("ampere_solve"):
        apar_planes, amp_info = _map_direct_solves(amp_data, amp_rhs, static)
    residual_norms = jnp.stack([qn_info.max_residual_norm, amp_info.max_residual_norm], axis=-1)
    relative_residuals = jnp.stack([qn_info.max_relative_residual, amp_info.max_relative_residual], axis=-1)
    iterations = jnp.stack([qn_info.iterations, amp_info.iterations], axis=-1)
    return (
        phi_planes,
        apar_planes,
        bpar_planes,
        _compact_solver_arrays(residual_norms, relative_residuals, iterations),
    )


def _solve_ohms(
    state: JaxState,
    static: JaxStaticContext,
    lambda_ohm,
    b_ohm,
    solver_state: JaxSolverState,
    *,
    initial_guess=None,
):

    n_phi = int(state.f.shape[0])
    if _uses_matrix_free_solver(solver_state.ohms_law_backend, static):
        if solver_state.ohms_law_backend == "jax_gmg_structured":
            lambda_ohm = _field_values_to_structured_tiles(lambda_ohm, static)
            b_ohm = _field_values_to_structured_tiles(b_ohm, static)
            if initial_guess is not None and not is_structured_field_tiles(initial_guess, static):
                initial_guess = compressed_fields_to_structured_tiles(initial_guess, static)
        with jax.named_scope("ohms_assembly"):
            coeffs, rhs, diag, levels = jax.vmap(
                lambda phi_index: ohm_operator_hierarchy_for_stage(lambda_ohm, b_ohm, static, phi_index)
            )(jnp.arange(n_phi, dtype=jnp.int32))
        with jax.named_scope("ohms_linear_solve"):
            epar_planes, solver_info = _map_matrix_free_solves(
                coeffs,
                rhs,
                diag,
                static,
                solver_state,
                backend=solver_state.ohms_law_backend,
                level_operators=levels,
                x0=initial_guess,
            )
        return epar_planes, _compact_solver_arrays(
            solver_info.max_residual_norm,
            solver_info.max_relative_residual,
            solver_info.iterations,
        )

    with jax.named_scope("ohms_assembly"):
        data, rhs = jax.vmap(lambda phi_index: ohm_system_for_stage(lambda_ohm, b_ohm, static, phi_index))(
            jnp.arange(n_phi, dtype=jnp.int32)
        )
    with jax.named_scope("ohms_linear_solve"):
        epar_planes, solver_info = _map_direct_solves(data, rhs, static)
    return epar_planes, _compact_solver_arrays(
        solver_info.max_residual_norm,
        solver_info.max_relative_residual,
        solver_info.iterations,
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
    x0=None,
    solver: str = "bicgstab",
    gmg_presweeps: int | None = None,
    gmg_postsweeps: int | None = None,
    gmg_coarsest_sweeps: int | None = None,
):
    if solver == "bicgstab":
        if backend == "jax_gmg_structured":
            batch_shape = rhs.shape[:-2] if is_structured_field_tiles(rhs, static) else rhs.shape[:-1]
            flat_x0 = None
            if x0 is not None:
                if not is_structured_field_tiles(x0, static):
                    x0 = compressed_fields_to_structured_tiles(x0, static)
                flat_x0 = _flatten_structured_field_guess(x0, batch_shape)
            solution, diagnostics = solve_field_operator_gmg_structured_tile_batched(
                _flatten_field_solve_batch(coeffs, batch_shape),
                _flatten_field_solve_batch(rhs, batch_shape),
                _flatten_field_solve_batch(diag, batch_shape),
                static,
                level_operators=_flatten_level_operator_batch(level_operators, batch_shape),
                x0=flat_x0,
                tol=solver_state.iterative_tol,
                atol=solver_state.iterative_atol,
                maxiter=solver_state.iterative_maxiter,
                preconditioner_precision=solver_state.gmg_preconditioner_precision,
                gmg_presweeps=gmg_presweeps,
                gmg_postsweeps=gmg_postsweeps,
                gmg_coarsest_sweeps=gmg_coarsest_sweeps,
            )
            return _unflatten_field_solve_batch(solution, batch_shape), diagnostics
        batch_shape = rhs.shape[:-1]
        solve_batched = (
            solve_field_operator_gmg_structured_batched
            if backend == "jax_gmg_structured"
            else solve_field_operator_gmg_batched
        )
        if x0 is not None and backend != "jax_gmg_structured" and is_structured_field_tiles(x0, static):
            x0 = structured_tiles_to_compressed_fields(x0, static)
        solution, diagnostics = solve_batched(
            _flatten_field_solve_batch(coeffs, batch_shape),
            _flatten_field_solve_batch(rhs, batch_shape),
            _flatten_field_solve_batch(diag, batch_shape),
            static,
            level_operators=_flatten_level_operator_batch(level_operators, batch_shape),
            x0=None if x0 is None else _flatten_field_solve_batch(x0, batch_shape),
            tol=solver_state.iterative_tol,
            atol=solver_state.iterative_atol,
            maxiter=solver_state.iterative_maxiter,
            preconditioner_precision=solver_state.gmg_preconditioner_precision,
            gmg_presweeps=gmg_presweeps,
            gmg_postsweeps=gmg_postsweeps,
            gmg_coarsest_sweeps=gmg_coarsest_sweeps,
        )
        return _unflatten_field_solve_batch(solution, batch_shape), diagnostics
    if solver == "vcycle":
        batch_shape = rhs.shape[:-1]
        if x0 is not None and is_structured_field_tiles(x0, static):
            x0 = structured_tiles_to_compressed_fields(x0, static)
        solution, diagnostics = solve_field_operator_gmg_vcycle_batched(
            _flatten_field_solve_batch(coeffs, batch_shape),
            _flatten_field_solve_batch(rhs, batch_shape),
            _flatten_field_solve_batch(diag, batch_shape),
            static,
            level_operators=_flatten_level_operator_batch(level_operators, batch_shape),
            x0=None if x0 is None else _flatten_field_solve_batch(x0, batch_shape),
            tol=solver_state.iterative_tol,
            atol=solver_state.iterative_atol,
            maxiter=solver_state.iterative_maxiter,
        )
        return _unflatten_field_solve_batch(solution, batch_shape), diagnostics

    def solve_one(items):
        if level_operators is None and x0 is None:
            plane_coeffs, plane_rhs, plane_diag = items
            plane_levels = None
            plane_x0 = None
        elif level_operators is None:
            plane_coeffs, plane_rhs, plane_diag, plane_x0 = items
            plane_levels = None
        elif x0 is None:
            plane_coeffs, plane_rhs, plane_diag, plane_levels = items
            plane_x0 = None
        else:
            plane_coeffs, plane_rhs, plane_diag, plane_levels, plane_x0 = items
        return solve_field_operator_gmg(
            plane_coeffs,
            plane_rhs,
            plane_diag,
            static,
            level_operators=plane_levels,
            x0=plane_x0,
            tol=solver_state.iterative_tol,
            atol=solver_state.iterative_atol,
            maxiter=solver_state.iterative_maxiter,
        )

    map_solve = jax.vmap(solve_one)
    if level_operators is None and x0 is None:
        return map_solve((coeffs, rhs, diag))
    if level_operators is None:
        return map_solve((coeffs, rhs, diag, x0))
    if x0 is None:
        return map_solve((coeffs, rhs, diag, level_operators))
    return map_solve((coeffs, rhs, diag, level_operators, x0))


def _stack_field_solve_system_axis(first, second):
    return jnp.stack([first, second], axis=0)


def _stack_level_operator_system_axis(first_levels, second_levels):
    return tuple(
        {
            "coeffs": _stack_field_solve_system_axis(first_level["coeffs"], second_level["coeffs"]),
            "diag": _stack_field_solve_system_axis(first_level["diag"], second_level["diag"]),
        }
        for first_level, second_level in zip(first_levels, second_levels, strict=True)
    )


def _flatten_field_solve_batch(value, batch_shape):
    flat_batch = int(prod(batch_shape))
    return value.reshape((flat_batch,) + value.shape[len(batch_shape):])


def _flatten_structured_field_guess(value, batch_shape):
    flat_batch = int(prod(batch_shape))
    return value.reshape((flat_batch,) + value.shape[len(batch_shape):])


def _unflatten_field_solve_batch(value, batch_shape):
    return value.reshape(tuple(batch_shape) + value.shape[1:])


def _flatten_level_operator_batch(level_operators, batch_shape):
    if level_operators is None:
        return None
    return tuple(
        {
            "coeffs": _flatten_field_solve_batch(level["coeffs"], batch_shape),
            "diag": _flatten_field_solve_batch(level["diag"], batch_shape),
        }
        for level in level_operators
    )


def _uses_matrix_free_solver(backend: str, static: JaxStaticContext) -> bool:
    if backend in {"jax_gmg", "jax_gmg_structured"}:
        n_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
        if n_levels == 1:
            return False
        return True
    return False


def _ensure_field_state_layout(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
) -> JaxState:
    if "jax_gmg_structured" not in {solver_state.field_solver, solver_state.ohms_law_backend}:
        return state
    fields_structured = is_structured_field_tiles(state.phi, static)
    if fields_structured:
        return state
    return state._replace(
        phi=state.phi if fields_structured else compressed_fields_to_structured_tiles(state.phi, static),
        apar=state.apar if fields_structured else compressed_fields_to_structured_tiles(state.apar, static),
        bpar=state.bpar if fields_structured else compressed_fields_to_structured_tiles(state.bpar, static),
    )


def _field_inputs_to_structured_tiles(inputs: JaxFieldInputs, static: JaxStaticContext) -> JaxFieldInputs:
    return JaxFieldInputs(
        co_qn=_field_values_to_structured_tiles(inputs.co_qn, static),
        b_qn=_field_values_to_structured_tiles(inputs.b_qn, static),
        b_amps_law=_field_values_to_structured_tiles(inputs.b_amps_law, static),
        b_bpar=_field_values_to_structured_tiles(inputs.b_bpar, static),
    )


def _field_values_to_structured_tiles(values, static: JaxStaticContext):
    if is_structured_field_tiles(values, static):
        return values
    return compressed_fields_to_structured_tiles(values, static)


def _compact_solver_arrays(residual_norms, relative_residuals, iterations) -> JaxSolveDiagnostics:

    return JaxSolveDiagnostics(
        max_residual_norm=jnp.max(jnp.asarray(residual_norms)),
        max_relative_residual=jnp.max(jnp.asarray(relative_residuals)),
        iterations=jnp.max(jnp.asarray(iterations)),
    )


def _stack_stage_diagnostics(stages) -> JaxStageDiagnostics:

    return JaxStageDiagnostics(
        rhs_max_abs=jnp.stack([stage.rhs_max_abs for stage in stages]),
        field_solve=JaxSolveDiagnostics(
            max_residual_norm=jnp.stack([stage.field_solve.max_residual_norm for stage in stages]),
            max_relative_residual=jnp.stack([stage.field_solve.max_relative_residual for stage in stages]),
            iterations=jnp.stack([stage.field_solve.iterations for stage in stages]),
        ),
        ohms_law=JaxSolveDiagnostics(
            max_residual_norm=jnp.stack([stage.ohms_law.max_residual_norm for stage in stages]),
            max_relative_residual=jnp.stack([stage.ohms_law.max_relative_residual for stage in stages]),
            iterations=jnp.stack([stage.ohms_law.iterations for stage in stages]),
        ),
    )


def _stack_step_diagnostics(steps) -> JaxStepDiagnostics:
    return JaxStepDiagnostics(
        dt=jnp.stack([step.dt for step in steps]),
        rhs_max_abs=jnp.stack([step.rhs_max_abs for step in steps]),
        stages=JaxStageDiagnostics(
            rhs_max_abs=jnp.stack([step.stages.rhs_max_abs for step in steps]),
            field_solve=JaxSolveDiagnostics(
                max_residual_norm=jnp.stack(
                    [step.stages.field_solve.max_residual_norm for step in steps]
                ),
                max_relative_residual=jnp.stack(
                    [step.stages.field_solve.max_relative_residual for step in steps]
                ),
                iterations=jnp.stack([step.stages.field_solve.iterations for step in steps]),
            ),
            ohms_law=JaxSolveDiagnostics(
                max_residual_norm=jnp.stack(
                    [step.stages.ohms_law.max_residual_norm for step in steps]
                ),
                max_relative_residual=jnp.stack(
                    [step.stages.ohms_law.max_relative_residual for step in steps]
                ),
                iterations=jnp.stack([step.stages.ohms_law.iterations for step in steps]),
            ),
        ),
        final_field_solve=JaxSolveDiagnostics(
            max_residual_norm=jnp.stack(
                [step.final_field_solve.max_residual_norm for step in steps]
            ),
            max_relative_residual=jnp.stack(
                [step.final_field_solve.max_relative_residual for step in steps]
            ),
            iterations=jnp.stack([step.final_field_solve.iterations for step in steps]),
        ),
    )


def _max_abs(value):

    return jnp.max(jnp.abs(value))


def _block_until_ready(value) -> None:
    if hasattr(value, "block_until_ready"):
        value.block_until_ready()
        return
    if isinstance(value, dict):
        for item in value.values():
            _block_until_ready(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            _block_until_ready(item)
        return
    if hasattr(value, "_asdict"):
        for item in value:
            _block_until_ready(item)


def _state_plus_df(state: JaxState, df, *, scale, time, step_index) -> JaxState:
    return state._replace(
        time=time,
        step_index=step_index,
        f=state.f + scale * df,
    )


def _require_supported_solver(value: str, *, name: str) -> None:
    if value not in {"jax_direct", "jax_gmg", "jax_gmg_structured"}:
        raise ValueError(
            f"{name}={value!r} is not supported; use 'jax_direct', 'jax_gmg', or 'jax_gmg_structured'."
        )
