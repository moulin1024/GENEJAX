"""JAX-first RK4 pipeline."""

from __future__ import annotations

from math import prod
from time import perf_counter

import jax
import jax.numpy as jnp

from .field_assembly import (
    solve_assembled_direct_arrays,
    solve_field_operator_gmg,
    solve_field_operator_gmg_batched,
    solve_field_operator_gmg_vcycle_batched,
)
from .operators import (
    collision_moments,
    collision_moments_sharded_spmd,
    coulomb_logarithm,
    field_inputs,
    field_inputs_sharded_spmd,
    finish_static_ohm_b_components_sharded_spmd,
    ohm_b_from_state_components_sharded_spmd,
    ohm_b_project_mu_chunk_sharded_spmd,
    ohm_lambda_from_f_sharded_spmd,
    static_ohm_b_analytic_terms_sharded_spmd,
    static_ohm_b_local_components_sharded_spmd,
    static_rhs_mu_chunk_sharded_spmd,
)
from .stage import (
    compute_ohm_buffers,
    compute_ohm_buffers_sharded_spmd,
    compute_pre_dynamic_rhs,
    compute_pre_dynamic_rhs_sharded_spmd,
    field_operator_hierarchies_for_stage,
    field_operator_hierarchy_for_stage_equation,
    field_system_for_stage_equation,
    field_systems_for_stage,
    finish_rhs_with_epar,
    finish_rhs_with_epar_sharded_spmd,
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

_FIELD_SOLVE_DISTRIBUTIONS = frozenset(("owner_broadcast", "equation_split"))


def make_solver_state(
    *,
    field_solver: str = "jax_direct",
    ohms_law_backend: str = "jax_direct",
    iterative_tol: float = 1.0e-10,
    iterative_atol: float = 1.0e-12,
    iterative_maxiter: int = 15,
    gmg_preconditioner_precision: str = "fp32",
    field_solve_distribution: str = "owner_broadcast",
    cached_collog=None,
) -> JaxSolverState:
    """Create solver state for the JAX runtime."""

    _require_supported_solver(field_solver, name="field_solver")
    _require_supported_solver(ohms_law_backend, name="ohms_law_backend")
    _require_supported_field_solve_distribution(field_solve_distribution)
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
        field_solve_distribution=str(field_solve_distribution),
        cached_collog=cached_collog,
    )


def prepare_cached_coulomb_logarithm(state: JaxState, static: JaxStaticContext, layout=None):
    """Compute the fixed BGK Coulomb logarithm used by production runners."""

    if int(static.config.coll_type_id) != 1:
        return None
    if layout is None:
        moments = collision_moments(state.f, static)
    else:
        moments = collision_moments_sharded_spmd(state.f, static, layout)
    return coulomb_logarithm(moments, static)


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


def rk4_step_sharded_spmd(
    state: JaxState,
    static: JaxStaticContext,
    layout,
    solver_state: JaxSolverState | None = None,
    *,
    collect_diagnostics: bool = True,
) -> tuple[JaxState, JaxStepDiagnostics]:
    """Advance one RK4 step on sharded global JAX arrays.

    This keeps the existing per-plane field and Ohm solves, but replaces the
    cross-phi static Vlasov term with the SPMD halo-exchange implementation.
    """

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="rk4_step_sharded_spmd")
    if solver_state is None:
        solver_state = make_solver_state()
    _require_supported_solver(solver_state.field_solver, name="field_solver")
    _require_supported_solver(solver_state.ohms_law_backend, name="ohms_law_backend")
    if _is_single_runtime_partition(mesh):
        return rk4_step(state, static, solver_state)

    dt = static.config.dt
    initial = state
    collog = None
    initial_collision_moments = None
    if static.config.coll_type_id == 1:
        collog = solver_state.cached_collog
        if collog is None:
            with jax.named_scope("collision_coulomb_logarithm"):
                with jax.named_scope("collision_moments"):
                    initial_collision_moments = collision_moments_sharded_spmd(initial.f, static, mesh)
                collog = coulomb_logarithm(initial_collision_moments, static)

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
            derivative, diagnostics, stage_fields, e_parallel = _evolve_stage_phi_sharded_spmd(
                stage_state,
                static,
                mesh=mesh,
                solve_fields_before_rhs=stage_index != 1,
                collog=collog,
                solver_state=solver_state,
                field_initial_guess=previous_stage_fields,
                ohm_initial_guess=previous_e_parallel,
                collision_moments=initial_collision_moments if stage_index == 1 else None,
                collect_diagnostics=collect_diagnostics,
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
        final_inputs = field_inputs_sharded_spmd(finished_input.f, static, mesh)
        phi, apar, bpar, final_info = _solve_fields_phi_sharded_spmd(
            finished_input,
            static,
            final_inputs,
            solver_state,
            mesh,
            initial_guess=previous_stage_fields,
            collect_diagnostics=collect_diagnostics,
        )
        finished = replace_jax_fields(finished_input, phi=phi, apar=apar, bpar=bpar)
    diagnostics = JaxStepDiagnostics(
        dt=jnp.asarray(dt, dtype=jnp.float64),
        stages=_stack_stage_diagnostics(stage_metrics),
        final_field_solve=final_info,
        rhs_max_abs=(
            jnp.max(jnp.abs(previous_df))
            if collect_diagnostics and previous_df is not None
            else jnp.asarray(0.0, dtype=jnp.float64)
        ),
    )
    return finished, diagnostics


def rk4_step_phi_sharded_spmd(
    state: JaxState,
    static: JaxStaticContext,
    mesh,
    solver_state: JaxSolverState | None = None,
    *,
    collect_diagnostics: bool = True,
) -> tuple[JaxState, JaxStepDiagnostics]:
    """Advance one RK4 step on legacy phi-sharded global JAX arrays."""

    return rk4_step_sharded_spmd(
        state,
        static,
        mesh,
        solver_state=solver_state,
        collect_diagnostics=collect_diagnostics,
    )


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


def run_steps_sectioned_sharded(
    state: JaxState,
    static: JaxStaticContext,
    layout,
    *,
    solver_state: JaxSolverState | None = None,
    n_steps: int,
    block_between_sections: bool = True,
    collect_diagnostics: bool = False,
) -> tuple[JaxState, JaxStepDiagnostics]:
    """Run sharded timesteps through smaller JIT sections."""

    runner = make_sectioned_sharded_runner(
        static,
        layout,
        solver_state=solver_state,
        block_between_sections=block_between_sections,
        collect_diagnostics=collect_diagnostics,
    )
    return runner(state, n_steps=int(n_steps))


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

    def precompile(state: JaxState, progress=None):
        kernels.precompile(state, progress=progress)
        run.precompile_report = list(getattr(kernels, "precompile_report", []))
        return run

    run.precompile = precompile
    run.precompile_report = []
    return run


def make_stage_fused_sharded_runner(
    static: JaxStaticContext,
    layout,
    *,
    solver_state: JaxSolverState | None = None,
    block_between_stages: bool = False,
    split_accumulate: bool = False,
    collect_diagnostics: bool = True,
):
    """Create a reusable stage-fused runner for sharded global arrays."""

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="make_stage_fused_sharded_runner")
    if solver_state is None:
        solver_state = make_solver_state()
    _require_supported_solver(solver_state.field_solver, name="field_solver")
    _require_supported_solver(solver_state.ohms_law_backend, name="ohms_law_backend")
    if _is_single_runtime_partition(mesh):
        return make_stage_fused_runner(
            static,
            solver_state=solver_state,
            block_between_stages=block_between_stages,
            split_accumulate=split_accumulate,
        )

    kernels = _PhiShardedStageFusedStepKernels(
        static,
        solver_state,
        mesh=mesh,
        block_between_stages=block_between_stages,
        split_accumulate=split_accumulate,
        collect_diagnostics=collect_diagnostics,
    )

    def run(state: JaxState, *, n_steps: int) -> tuple[JaxState, JaxStepDiagnostics]:
        diagnostics = []
        current = state
        for _ in range(int(n_steps)):
            current, step_diagnostics = kernels.step(current)
            diagnostics.append(step_diagnostics)
        return current, _stack_step_diagnostics(diagnostics)

    def precompile(state: JaxState, progress=None):
        kernels.precompile(state, progress=progress)
        run.precompile_report = list(getattr(kernels, "precompile_report", []))
        return run

    run.precompile = precompile
    run.precompile_report = []
    return run


def make_sectioned_sharded_runner(
    static: JaxStaticContext,
    layout,
    *,
    solver_state: JaxSolverState | None = None,
    block_between_sections: bool = True,
    collect_diagnostics: bool = False,
    section_progress=None,
    static_ohm_b_mode: str = "split",
    section_mu_chunk_size: int | None = None,
):
    """Create a reusable sectioned runner for sharded global arrays."""

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="make_sectioned_sharded_runner")
    if bool(collect_diagnostics):
        raise ValueError("sharded sectioned runner currently supports collect_diagnostics=False only")
    if str(static_ohm_b_mode) not in {"analytic", "split", "components"}:
        raise ValueError(
            "sharded sectioned runner static_ohm_b_mode must be 'analytic', 'split', or 'components'; "
            f"got {static_ohm_b_mode!r}"
        )
    if section_mu_chunk_size is not None:
        section_mu_chunk_size = int(section_mu_chunk_size)
        if section_mu_chunk_size <= 0:
            raise ValueError(f"section_mu_chunk_size must be positive; got {section_mu_chunk_size}")
    if solver_state is None:
        solver_state = make_solver_state()
    _require_supported_solver(solver_state.field_solver, name="field_solver")
    _require_supported_solver(solver_state.ohms_law_backend, name="ohms_law_backend")
    if _is_single_runtime_partition(mesh):
        kernels = _SectionedStepKernels(
            static,
            solver_state,
            block_between_sections=block_between_sections,
        )
    else:
        kernels = _ShardedSectionedStepKernels(
            static,
            solver_state,
            layout=layout,
            block_between_sections=block_between_sections,
            static_ohm_b_mode=str(static_ohm_b_mode),
            section_mu_chunk_size=section_mu_chunk_size,
            progress=section_progress,
        )

    def run(state: JaxState, *, n_steps: int) -> tuple[JaxState, JaxStepDiagnostics]:
        diagnostics = []
        current = state
        for _ in range(int(n_steps)):
            current, step_diagnostics = kernels.step(current)
            diagnostics.append(step_diagnostics)
        return current, _stack_step_diagnostics(diagnostics)

    def precompile(state: JaxState, progress=None):
        kernels.precompile(state, progress=progress)
        run.precompile_report = list(getattr(kernels, "precompile_report", []))
        return run

    run.precompile = precompile
    run.precompile_report = []
    return run


def make_stage_fused_phi_sharded_runner(
    static: JaxStaticContext,
    mesh,
    *,
    solver_state: JaxSolverState | None = None,
    block_between_stages: bool = False,
    split_accumulate: bool = False,
    collect_diagnostics: bool = True,
):
    """Create a reusable stage-fused runner for legacy phi-sharded global arrays."""

    return make_stage_fused_sharded_runner(
        static,
        mesh,
        solver_state=solver_state,
        block_between_stages=block_between_stages,
        split_accumulate=split_accumulate,
        collect_diagnostics=collect_diagnostics,
    )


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


def _emit_section_progress(progress, event: str, name: str, stage: int, elapsed_s: float | None = None) -> None:
    if progress is not None:
        progress(event, name, int(stage), elapsed_s)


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
        stage_1 = self._make_stage_fn(1, 0.0, 1.0 / 6.0)
        half_stage = self._make_stage_fn(2, 0.5, 1.0 / 3.0)
        stage_4 = self._make_stage_fn(4, 1.0, 1.0 / 6.0)
        self.stage_fns = (stage_1, half_stage, half_stage, stage_4)
        self.stage_compile_aliases = (0, 1, 1, 3)
        self.precompile_report: list[dict[str, object]] = []
        self.final_fn = jax.jit(
            lambda initial_arg, accumulated_arg, rhs_max_abs_arg, phi_x0, apar_x0, bpar_x0: self._finalize_step(
                initial_arg,
                accumulated_arg,
                rhs_max_abs_arg,
                (phi_x0, apar_x0, bpar_x0),
            )
        )

    def precompile(self, state: JaxState, progress=None):
        self.precompile_report = []

        def compile_component(name: str, index: int, total: int, lower_compile):
            _emit_precompile_progress(progress, "start", name, index, total)
            start = perf_counter()
            compiled = lower_compile()
            elapsed = perf_counter() - start
            self.precompile_report.append(
                {
                    "event": "compile",
                    "name": str(name),
                    "index": int(index),
                    "total": int(total),
                    "elapsed_s": float(elapsed),
                }
            )
            _emit_precompile_progress(progress, "done", name, index, total)
            return compiled

        def reuse_component(name: str, index: int, total: int, source_index: int):
            self.precompile_report.append(
                {
                    "event": "reuse",
                    "name": str(name),
                    "index": int(index),
                    "total": int(total),
                    "source_index": int(source_index),
                    "elapsed_s": 0.0,
                }
            )
            _emit_precompile_progress(progress, "reuse", name, index, total)

        initial = _ensure_field_state_layout(state, self.static, self.solver_state)
        use_concrete_layout = hasattr(self, "mesh") and not _is_single_runtime_partition(self.mesh)
        abstract_like = (lambda value: value) if use_concrete_layout else _abstract_like
        initial_abstract = abstract_like(initial)
        if int(self.static.config.coll_type_id) == 1 and self.solver_state.cached_collog is None:
            collog = jax.eval_shape(self.collog_fn, initial_abstract)
            self.collog_fn = compile_component(
                "collog",
                0,
                0,
                lambda: self.collog_fn.lower(initial_abstract).compile(),
            )
        else:
            collog = None if self.solver_state.cached_collog is None else abstract_like(self.solver_state.cached_collog)

        accumulated = initial_abstract
        previous_df = None
        phi_x0 = abstract_like(initial.phi)
        apar_x0 = abstract_like(initial.apar)
        bpar_x0 = abstract_like(initial.bpar)
        epar_x0 = abstract_like(initial.phi)
        time = abstract_like(initial.time)
        step_index_value = abstract_like(initial.step_index)
        if use_concrete_layout:
            scale = jnp.asarray(0.0, dtype=jnp.float64)
            rhs_max_abs = jnp.asarray(0.0, dtype=jnp.float64)
        else:
            scale = _abstract_scalar_like(jnp.asarray(0.0, dtype=jnp.float64), time)
            rhs_max_abs = _abstract_scalar_like(jnp.asarray(0.0, dtype=jnp.float64), time)

        compiled_stage_fns = []
        for stage_index, stage_fn in enumerate(self.stage_fns):
            stage_number = int(stage_index) + 1
            alias_index = int(self.stage_compile_aliases[stage_index])
            if alias_index != stage_index:
                compiled_stage_fns.append(compiled_stage_fns[alias_index])
                reuse_component("stage", stage_number, 4, alias_index + 1)
                continue
            if self.split_accumulate:
                if stage_index == 0:
                    compiled_stage = compile_component(
                        "stage",
                        stage_number,
                        4,
                        lambda stage_fn=stage_fn: stage_fn.lower(
                            initial_abstract,
                            phi_x0,
                            apar_x0,
                            bpar_x0,
                            epar_x0,
                            collog,
                        ).compile(),
                    )
                    previous_df = abstract_like(initial.f)
                else:
                    compiled_stage = compile_component(
                        "stage",
                        stage_number,
                        4,
                        lambda stage_fn=stage_fn, previous_df=previous_df: stage_fn.lower(
                            initial_abstract,
                            previous_df,
                            phi_x0,
                            apar_x0,
                            bpar_x0,
                            epar_x0,
                            collog,
                        ).compile(),
                    )
                if stage_index == 0:
                    self.accumulate_fn = compile_component(
                        "accumulate",
                        0,
                        0,
                        lambda previous_df=previous_df: self.accumulate_fn.lower(
                            accumulated,
                            previous_df,
                            scale,
                            time,
                            step_index_value,
                        ).compile(),
                    )
            else:
                if stage_index == 0:
                    compiled_stage = compile_component(
                        "stage",
                        stage_number,
                        4,
                        lambda stage_fn=stage_fn: stage_fn.lower(
                            initial_abstract,
                            accumulated,
                            phi_x0,
                            apar_x0,
                            bpar_x0,
                            epar_x0,
                            collog,
                        ).compile(),
                    )
                    previous_df = abstract_like(initial.f)
                else:
                    compiled_stage = compile_component(
                        "stage",
                        stage_number,
                        4,
                        lambda stage_fn=stage_fn, previous_df=previous_df: stage_fn.lower(
                            initial_abstract,
                            accumulated,
                            previous_df,
                            phi_x0,
                            apar_x0,
                            bpar_x0,
                            epar_x0,
                            collog,
                        ).compile(),
                    )
            compiled_stage_fns.append(compiled_stage)

        self.stage_fns = tuple(compiled_stage_fns)
        self.final_fn = compile_component(
            "final",
            0,
            0,
            lambda: self.final_fn.lower(
                initial_abstract,
                accumulated,
                rhs_max_abs,
                phi_x0,
                apar_x0,
                bpar_x0,
            ).compile(),
        )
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
                self._block(_stage_barrier_value(accumulated, previous_df, diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0))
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


class _PhiShardedStageFusedStepKernels(_StageFusedStepKernels):
    def __init__(
        self,
        static: JaxStaticContext,
        solver_state: JaxSolverState,
        *,
        mesh,
        block_between_stages: bool,
        split_accumulate: bool = False,
        collect_diagnostics: bool = True,
    ):
        self.mesh = mesh
        self.collect_diagnostics = bool(collect_diagnostics)
        super().__init__(
            static,
            solver_state,
            block_between_stages=block_between_stages,
            split_accumulate=split_accumulate,
        )
        def collog_fn(state_arg):
            with jax.named_scope("collision_coulomb_logarithm"):
                with jax.named_scope("collision_moments"):
                    moments = collision_moments_sharded_spmd(state_arg.f, static, self.mesh)
                return coulomb_logarithm(moments, static), moments

        self.collog_fn = jax.jit(collog_fn)

    def _make_stage_fn(self, stage_index: int, node: float, weight: float):
        solve_fields_before_rhs = bool(stage_index != 1)
        node_value = float(node)
        weight_value = float(weight)

        if self.split_accumulate:
            if stage_index == 1:
                def first_stage_fn(initial, phi_x0, apar_x0, bpar_x0, epar_x0, collog):
                    collog_value, collision_moments = _collision_aux_parts(collog)
                    with jax.named_scope("rk4_stage_1"):
                        derivative, diagnostics, stage_fields, e_parallel = _evolve_stage_phi_sharded_spmd(
                            initial,
                            self.static,
                            mesh=self.mesh,
                            solve_fields_before_rhs=False,
                            collog=collog_value,
                            solver_state=self.solver_state,
                            field_initial_guess=(phi_x0, apar_x0, bpar_x0),
                            ohm_initial_guess=epar_x0,
                            collision_moments=collision_moments,
                            collect_diagnostics=self.collect_diagnostics,
                        )
                    return derivative, diagnostics, stage_fields[0], stage_fields[1], stage_fields[2], e_parallel

                return jax.jit(first_stage_fn)

            def stage_fn(initial, previous_df, phi_x0, apar_x0, bpar_x0, epar_x0, collog):
                collog_value, _collision_moments = _collision_aux_parts(collog)
                dt = self.static.config.dt
                with jax.named_scope(f"rk4_stage_{stage_index}"):
                    with jax.named_scope("build_stage_state"):
                        stage_state = _state_plus_df(
                            initial,
                            previous_df,
                            scale=node_value * dt,
                            time=initial.time + node_value * dt,
                            step_index=initial.step_index,
                        )
                    derivative, diagnostics, stage_fields, e_parallel = _evolve_stage_phi_sharded_spmd(
                        stage_state,
                        self.static,
                        mesh=self.mesh,
                        solve_fields_before_rhs=solve_fields_before_rhs,
                        collog=collog_value,
                        solver_state=self.solver_state,
                        field_initial_guess=(phi_x0, apar_x0, bpar_x0),
                        ohm_initial_guess=epar_x0,
                        collect_diagnostics=self.collect_diagnostics,
                    )
                return derivative, diagnostics, stage_fields[0], stage_fields[1], stage_fields[2], e_parallel

            return jax.jit(stage_fn)

        if stage_index == 1:
            def first_stage_fn(initial, accumulated, phi_x0, apar_x0, bpar_x0, epar_x0, collog):
                collog_value, collision_moments = _collision_aux_parts(collog)
                with jax.named_scope("rk4_stage_1"):
                    derivative, diagnostics, stage_fields, e_parallel = _evolve_stage_phi_sharded_spmd(
                        initial,
                        self.static,
                        mesh=self.mesh,
                        solve_fields_before_rhs=False,
                        collog=collog_value,
                        solver_state=self.solver_state,
                        field_initial_guess=(phi_x0, apar_x0, bpar_x0),
                        ohm_initial_guess=epar_x0,
                        collision_moments=collision_moments,
                        collect_diagnostics=self.collect_diagnostics,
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

        def stage_fn(initial, accumulated, previous_df, phi_x0, apar_x0, bpar_x0, epar_x0, collog):
            collog_value, _collision_moments = _collision_aux_parts(collog)
            dt = self.static.config.dt
            with jax.named_scope(f"rk4_stage_{stage_index}"):
                with jax.named_scope("build_stage_state"):
                    stage_state = _state_plus_df(
                        initial,
                        previous_df,
                        scale=node_value * dt,
                        time=initial.time + node_value * dt,
                        step_index=initial.step_index,
                    )
                derivative, diagnostics, stage_fields, e_parallel = _evolve_stage_phi_sharded_spmd(
                    stage_state,
                    self.static,
                    mesh=self.mesh,
                    solve_fields_before_rhs=solve_fields_before_rhs,
                    collog=collog_value,
                    solver_state=self.solver_state,
                    field_initial_guess=(phi_x0, apar_x0, bpar_x0),
                    ohm_initial_guess=epar_x0,
                    collect_diagnostics=self.collect_diagnostics,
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

    def _finalize_step(self, initial, accumulated, rhs_max_abs, previous_stage_fields):
        with jax.named_scope("rk4_final_field_solve"):
            finished_input = accumulated._replace(
                time=initial.time + self.static.config.dt,
                step_index=initial.step_index + 1,
            )
            with jax.named_scope("field_inputs"):
                final_inputs = field_inputs_sharded_spmd(finished_input.f, self.static, self.mesh)
            with jax.named_scope("field_solve_phi_sharded"):
                phi, apar, bpar, final_info = _solve_fields_phi_sharded_spmd(
                    finished_input,
                    self.static,
                    final_inputs,
                    self.solver_state,
                    self.mesh,
                    initial_guess=previous_stage_fields,
                    collect_diagnostics=self.collect_diagnostics,
                )
            with jax.named_scope("replace_final_fields"):
                finished = replace_jax_fields(finished_input, phi=phi, apar=apar, bpar=bpar)
        return finished, final_info, rhs_max_abs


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
        self.precompile_report: list[dict[str, object]] = []

    def precompile(self, state: JaxState, progress=None):
        from jax.sharding import NamedSharding
        from jax.sharding import PartitionSpec as P

        self.precompile_report = []
        _emit_precompile_progress(progress, "skip", "sectioned-unsharded", 0, 0)
        self.precompile_report.append(
            {
                "event": "skip",
                "name": "sectioned-unsharded",
                "index": 0,
                "total": 0,
                "elapsed_s": 0.0,
                "reason": "unsharded sectioned kernels compile lazily",
            }
        )
        return self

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


class _ShardedSectionedStepKernels:
    def __init__(
        self,
        static: JaxStaticContext,
        solver_state: JaxSolverState,
        *,
        layout,
        block_between_sections: bool,
        static_ohm_b_mode: str,
        section_mu_chunk_size: int | None,
        progress=None,
    ):
        self.static = static
        self.solver_state = solver_state
        self.layout = layout
        self.mesh = _runtime_mesh_from_layout(layout)
        self.block_between_sections = bool(block_between_sections)
        self.static_ohm_b_mode = str(static_ohm_b_mode)
        self.section_mu_chunk_size = None if section_mu_chunk_size is None else int(section_mu_chunk_size)
        self.progress = progress
        self.precompile_report: list[dict[str, object]] = []

        def collog_fn(state_arg):
            with jax.named_scope("collision_coulomb_logarithm"):
                with jax.named_scope("collision_moments"):
                    moments = collision_moments_sharded_spmd(state_arg.f, static, self.mesh)
                return coulomb_logarithm(moments, static), moments

        self.collog_fn = jax.jit(collog_fn)
        self.collision_moments_fn = jax.jit(
            lambda state_arg: collision_moments_sharded_spmd(state_arg.f, static, self.mesh)
        )
        self.field_inputs_fn = jax.jit(lambda state_arg: field_inputs_sharded_spmd(state_arg.f, static, self.mesh))
        self.field_solve_fn = jax.jit(
            lambda state_arg, inputs_arg, phi_x0, apar_x0, bpar_x0: _solve_fields_phi_sharded_spmd(
                state_arg,
                static,
                inputs_arg,
                solver_state,
                self.mesh,
                initial_guess=(phi_x0, apar_x0, bpar_x0),
                collect_diagnostics=False,
            )
        )
        self.ohm_lambda_from_state_fn = jax.jit(
            lambda state_arg: ohm_lambda_from_f_sharded_spmd(state_arg.f, static, self.mesh)
        )

        def ohm_b_from_state(state_arg, collog_arg):
            b_ohm = ohm_b_from_state_components_sharded_spmd(
                state_arg,
                static,
                self.mesh,
                collog=collog_arg,
                component="both",
            )
            return b_ohm

        def ohm_b_static_from_state(state_arg):
            return ohm_b_from_state_components_sharded_spmd(
                state_arg,
                static,
                self.mesh,
                component="static",
            )

        def static_ohm_b_local_components_from_state(state_arg):
            return static_ohm_b_local_components_sharded_spmd(state_arg, static, self.mesh)

        def static_ohm_b_analytic_from_state(state_arg):
            return static_ohm_b_analytic_terms_sharded_spmd(state_arg, static, self.mesh)

        def finish_static_ohm_b_components(components_arg):
            b_base_arg, b_curl_arg = components_arg
            return finish_static_ohm_b_components_sharded_spmd(b_base_arg, b_curl_arg, static, self.mesh)

        def static_rhs_mu_chunk_from_state(state_arg, mu_start_arg):
            return static_rhs_mu_chunk_sharded_spmd(
                state_arg,
                static,
                self.mesh,
                mu_start_arg,
                mu_size=self.section_mu_chunk_size,
            )

        def ohm_b_project_mu_chunk(df_mu_arg, mu_start_arg):
            return ohm_b_project_mu_chunk_sharded_spmd(df_mu_arg, static, self.mesh, mu_start_arg)

        def ohm_b_collision_from_state_with_moments(state_arg, collog_arg, moments_arg):
            b_ohm = ohm_b_from_state_components_sharded_spmd(
                state_arg,
                static,
                self.mesh,
                collog=collog_arg,
                collision_moments=moments_arg,
                component="collision",
            )
            return b_ohm

        self.ohm_b_from_state_fn = jax.jit(ohm_b_from_state)
        self.ohm_b_static_from_state_fn = jax.jit(ohm_b_static_from_state)
        self.static_ohm_b_analytic_from_state_fn = jax.jit(static_ohm_b_analytic_from_state)
        self.static_ohm_b_local_components_from_state_fn = jax.jit(static_ohm_b_local_components_from_state)
        self.finish_static_ohm_b_components_fn = jax.jit(finish_static_ohm_b_components)
        self.static_rhs_mu_chunk_from_state_fn = jax.jit(static_rhs_mu_chunk_from_state)
        self.ohm_b_project_mu_chunk_fn = jax.jit(ohm_b_project_mu_chunk)
        self.ohm_b_collision_from_state_with_moments_fn = jax.jit(ohm_b_collision_from_state_with_moments)
        self.ohm_solve_fn = jax.jit(
            lambda state_arg, lambda_arg, b_arg, epar_x0: _solve_ohms_phi_sharded_spmd(
                state_arg,
                static,
                lambda_arg,
                b_arg,
                solver_state,
                self.mesh,
                initial_guess=epar_x0,
                collect_diagnostics=False,
            )
        )
        def finish_rhs_from_state(state_arg, collog_arg, e_parallel_arg):
            pre_dynamic_df, _metrics = compute_pre_dynamic_rhs_sharded_spmd(
                state_arg,
                static,
                collog_arg,
                self.mesh,
                collect_metrics=False,
            )
            rhs, _finish_metrics = finish_rhs_with_epar_sharded_spmd(
                state_arg,
                pre_dynamic_df,
                e_parallel_arg,
                static,
                self.mesh,
                collect_metrics=False,
            )
            return rhs

        def finish_rhs_from_state_with_moments(state_arg, collog_arg, moments_arg, e_parallel_arg):
            pre_dynamic_df, _metrics = compute_pre_dynamic_rhs_sharded_spmd(
                state_arg,
                static,
                collog_arg,
                self.mesh,
                collision_moments=moments_arg,
                collect_metrics=False,
            )
            rhs, _finish_metrics = finish_rhs_with_epar_sharded_spmd(
                state_arg,
                pre_dynamic_df,
                e_parallel_arg,
                static,
                self.mesh,
                collect_metrics=False,
            )
            return rhs

        self.finish_rhs_from_state_fn = jax.jit(finish_rhs_from_state)
        self.finish_rhs_from_state_with_moments_fn = jax.jit(finish_rhs_from_state_with_moments)
        self.finish_rhs_fn = self.finish_rhs_from_state_fn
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

    def _section_mu_plan(self, state: JaxState) -> tuple[int, int]:
        local_mu_size = int(state.f.shape[-1]) // int(getattr(self.mesh, "shape", {}).get("mu", 1))
        chunk_size = local_mu_size if self.section_mu_chunk_size is None else int(self.section_mu_chunk_size)
        if chunk_size <= 0:
            raise ValueError(f"section_mu_chunk_size must be positive; got {chunk_size}")
        if chunk_size > local_mu_size:
            raise ValueError(
                "section_mu_chunk_size cannot exceed local mu size; "
                f"got section_mu_chunk_size={chunk_size}, local_mu_size={local_mu_size}"
            )
        if local_mu_size % chunk_size != 0:
            raise ValueError(
                "section_mu_chunk_size must divide local mu size to keep a single compiled chunk shape; "
                f"got section_mu_chunk_size={chunk_size}, local_mu_size={local_mu_size}"
            )
        return local_mu_size, chunk_size

    def precompile(self, state: JaxState, progress=None):
        self.precompile_report = []

        def compile_component(name: str, index: int, total: int, lower_compile):
            _emit_precompile_progress(progress, "start", name, index, total)
            start = perf_counter()
            compiled = lower_compile()
            elapsed = perf_counter() - start
            self.precompile_report.append(
                {
                    "event": "compile",
                    "name": str(name),
                    "index": int(index),
                    "total": int(total),
                    "elapsed_s": float(elapsed),
                }
            )
            _emit_precompile_progress(progress, "done", name, index, total)
            return compiled

        initial = state
        phi_x0 = state.phi
        apar_x0 = state.apar
        bpar_x0 = state.bpar
        epar_x0 = state.phi
        previous_df = state.f
        time = state.time
        step_index = state.step_index
        scale = jnp.asarray(0.0, dtype=jnp.float64)

        collog = self.solver_state.cached_collog
        moments = None
        collision_active = int(self.static.config.coll_type_id) == 1
        if collision_active and self.solver_state.cached_collog is None:
            collog_aux = jax.eval_shape(self.collog_fn, initial)
            collog, moments = _collision_aux_parts(collog_aux)
            self.collog_fn = compile_component(
                "section-collog",
                0,
                0,
                lambda: self.collog_fn.lower(initial).compile(),
            )
        if collision_active:
            if moments is None:
                moments = jax.eval_shape(self.collision_moments_fn, initial)
            self.collision_moments_fn = compile_component(
                "section-collision-moments",
                0,
                0,
                lambda: self.collision_moments_fn.lower(initial).compile(),
            )

        self.state_plus_df_fn = compile_component(
            "section-state-plus-df",
            0,
            0,
            lambda: self.state_plus_df_fn.lower(initial, previous_df, scale, time, step_index).compile(),
        )
        stage_state = initial

        inputs = jax.eval_shape(self.field_inputs_fn, stage_state)
        self.field_inputs_fn = compile_component(
            "section-field-inputs",
            0,
            0,
            lambda: self.field_inputs_fn.lower(stage_state).compile(),
        )
        _phi_out, _apar_out, _bpar_out, field_info = jax.eval_shape(
            self.field_solve_fn,
            stage_state,
            inputs,
            phi_x0,
            apar_x0,
            bpar_x0,
        )
        self.field_solve_fn = compile_component(
            "section-field-solve",
            0,
            0,
            lambda: self.field_solve_fn.lower(stage_state, inputs, phi_x0, apar_x0, bpar_x0).compile(),
        )
        self.replace_fields_fn = compile_component(
            "section-replace-fields",
            0,
            0,
            lambda: self.replace_fields_fn.lower(stage_state, phi_x0, apar_x0, bpar_x0).compile(),
        )

        lambda_ohm = jax.eval_shape(self.ohm_lambda_from_state_fn, stage_state)
        self.ohm_lambda_from_state_fn = compile_component(
            "section-ohm-lambda-from-state",
            0,
            0,
            lambda: self.ohm_lambda_from_state_fn.lower(stage_state).compile(),
        )
        if collision_active:
            if self.static_ohm_b_mode == "analytic":
                b_static = jax.eval_shape(self.static_ohm_b_analytic_from_state_fn, stage_state)
                self.static_ohm_b_analytic_from_state_fn = compile_component(
                    "section-static-ohm-b-analytic",
                    0,
                    0,
                    lambda: self.static_ohm_b_analytic_from_state_fn.lower(stage_state).compile(),
                )
            elif self.static_ohm_b_mode == "components":
                static_components = jax.eval_shape(self.static_ohm_b_local_components_from_state_fn, stage_state)
                self.static_ohm_b_local_components_from_state_fn = compile_component(
                    "section-static-ohm-b-local-components",
                    0,
                    0,
                    lambda: self.static_ohm_b_local_components_from_state_fn.lower(stage_state).compile(),
                )
                b_static = jax.eval_shape(self.finish_static_ohm_b_components_fn, static_components)
                self.finish_static_ohm_b_components_fn = compile_component(
                    "section-finish-static-ohm-b-components",
                    0,
                    0,
                    lambda: self.finish_static_ohm_b_components_fn.lower(static_components).compile(),
                )
            else:
                self._section_mu_plan(stage_state)
                mu_start = jnp.asarray(0, dtype=jnp.int32)
                static_mu = jax.eval_shape(self.static_rhs_mu_chunk_from_state_fn, stage_state, mu_start)
                self.static_rhs_mu_chunk_from_state_fn = compile_component(
                    "section-static-rhs-mu-chunk-from-state",
                    0,
                    0,
                    lambda: self.static_rhs_mu_chunk_from_state_fn.lower(stage_state, mu_start).compile(),
                )
                b_static = jax.eval_shape(self.ohm_b_project_mu_chunk_fn, static_mu, mu_start)
                self.ohm_b_project_mu_chunk_fn = compile_component(
                    "section-ohm-b-project-mu-chunk",
                    0,
                    0,
                    lambda: self.ohm_b_project_mu_chunk_fn.lower(static_mu, mu_start).compile(),
                )
            jax.eval_shape(
                self.ohm_b_collision_from_state_with_moments_fn,
                stage_state,
                collog,
                moments,
            )
            self.ohm_b_collision_from_state_with_moments_fn = compile_component(
                "section-ohm-b-collision-from-state-with-moments",
                0,
                0,
                lambda: self.ohm_b_collision_from_state_with_moments_fn.lower(stage_state, collog, moments).compile(),
            )
            b_ohm = b_static
        else:
            b_ohm = jax.eval_shape(self.ohm_b_from_state_fn, stage_state, collog)
            self.ohm_b_from_state_fn = compile_component(
                "section-ohm-b-from-state",
                0,
                0,
                lambda: self.ohm_b_from_state_fn.lower(stage_state, collog).compile(),
            )

        epar_x0, ohm_info = jax.eval_shape(self.ohm_solve_fn, stage_state, lambda_ohm, b_ohm, epar_x0)
        self.ohm_solve_fn = compile_component(
            "section-ohm-solve",
            0,
            0,
            lambda: self.ohm_solve_fn.lower(stage_state, lambda_ohm, b_ohm, epar_x0).compile(),
        )
        if collision_active:
            rhs = jax.eval_shape(self.finish_rhs_from_state_with_moments_fn, stage_state, collog, moments, epar_x0)
            self.finish_rhs_from_state_with_moments_fn = compile_component(
                "section-finish-rhs-from-state-with-moments",
                0,
                0,
                lambda: self.finish_rhs_from_state_with_moments_fn.lower(stage_state, collog, moments, epar_x0).compile(),
            )
        else:
            rhs = jax.eval_shape(self.finish_rhs_from_state_fn, stage_state, collog, epar_x0)
            self.finish_rhs_from_state_fn = compile_component(
                "section-finish-rhs-from-state",
                0,
                0,
                lambda: self.finish_rhs_from_state_fn.lower(stage_state, collog, epar_x0).compile(),
            )
        self.finalize_input_fn = compile_component(
            "section-finalize-input",
            0,
            0,
            lambda: self.finalize_input_fn.lower(initial, time, step_index).compile(),
        )
        # Keep the abstract values live so eval_shape validates all section signatures.
        _ = (field_info, ohm_info, rhs)
        return self

    def step(self, state: JaxState) -> tuple[JaxState, JaxStepDiagnostics]:
        static = self.static
        dt = static.config.dt
        initial = state
        collog_aux = self.solver_state.cached_collog
        if int(static.config.coll_type_id) == 1 and collog_aux is None:
            with jax.profiler.TraceAnnotation("genejax.physics.collision_coulomb_logarithm"):
                section_t0 = self._section_start("collog", 0)
                collog_aux = self.collog_fn(initial)
                self._block(collog_aux)
                self._section_done("collog", 0, section_t0)
        collog, initial_collision_moments = _collision_aux_parts(collog_aux)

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
                    section_t0 = self._section_start("state_plus_df", stage_index)
                    stage_state = self.state_plus_df_fn(
                        initial,
                        previous_df,
                        jnp.asarray(node * dt, dtype=jnp.float64),
                        initial.time + node * dt,
                        initial.step_index,
                    )
                    self._block(stage_state)
                    self._section_done("state_plus_df", stage_index, section_t0)

                derivative, diagnostics, stage_fields, e_parallel = self._evolve_stage(
                    stage_state,
                    solve_fields_before_rhs=stage_index != 1,
                    collog=collog,
                    collision_moments=initial_collision_moments if stage_index == 1 else None,
                    field_initial_guess=previous_stage_fields,
                    ohm_initial_guess=previous_e_parallel,
                    stage_index=int(stage_index),
                )
                section_t0 = self._section_start("accumulate", stage_index)
                accumulated = self.state_plus_df_fn(
                    accumulated,
                    derivative,
                    jnp.asarray(weight * dt, dtype=jnp.float64),
                    initial.time,
                    initial.step_index,
                )
                self._block(accumulated)
                self._section_done("accumulate", stage_index, section_t0)
            previous_df = derivative
            previous_stage_fields = stage_fields
            previous_e_parallel = e_parallel
            stage_metrics.append(diagnostics)

        section_t0 = self._section_start("finalize_input", 0)
        finished_input = self.finalize_input_fn(accumulated, initial.time + dt, initial.step_index + 1)
        self._block(finished_input)
        self._section_done("finalize_input", 0, section_t0)
        section_t0 = self._section_start("final_field_inputs", 0)
        final_inputs = self.field_inputs_fn(finished_input)
        self._block(final_inputs)
        self._section_done("final_field_inputs", 0, section_t0)
        section_t0 = self._section_start("final_field_solve", 0)
        phi, apar, bpar, final_info = self.field_solve_fn(
            finished_input,
            final_inputs,
            previous_stage_fields[0],
            previous_stage_fields[1],
            previous_stage_fields[2],
        )
        self._block((phi, apar, bpar, final_info))
        self._section_done("final_field_solve", 0, section_t0)
        section_t0 = self._section_start("final_replace_fields", 0)
        finished = self.replace_fields_fn(finished_input, phi, apar, bpar)
        self._block(finished)
        self._section_done("final_replace_fields", 0, section_t0)
        zero = jnp.asarray(0.0, dtype=jnp.float64)
        return (
            finished,
            JaxStepDiagnostics(
                dt=jnp.asarray(dt, dtype=jnp.float64),
                stages=_stack_stage_diagnostics(stage_metrics),
                final_field_solve=final_info,
                rhs_max_abs=zero,
            ),
        )

    def _evolve_stage(
        self,
        stage_state: JaxState,
        *,
        solve_fields_before_rhs: bool,
        collog,
        collision_moments,
        field_initial_guess,
        ohm_initial_guess,
        stage_index: int,
    ):
        with jax.profiler.TraceAnnotation("genejax.physics.field_inputs", stage=int(stage_index)):
            section_t0 = self._section_start("field_inputs", stage_index)
            inputs = self.field_inputs_fn(stage_state)
            self._block(inputs)
            self._section_done("field_inputs", stage_index, section_t0)
        with jax.profiler.TraceAnnotation("genejax.physics.field_solve_qn_ampere", stage=int(stage_index)):
            section_t0 = self._section_start("field_solve", stage_index)
            phi, apar, bpar, field_info = self.field_solve_fn(
                stage_state,
                inputs,
                field_initial_guess[0],
                field_initial_guess[1],
                field_initial_guess[2],
            )
            self._block((phi, apar, bpar, field_info))
            self._section_done("field_solve", stage_index, section_t0)
        if solve_fields_before_rhs:
            section_t0 = self._section_start("replace_fields", stage_index)
            stage_state = self.replace_fields_fn(stage_state, phi, apar, bpar)
            self._block(stage_state)
            self._section_done("replace_fields", stage_index, section_t0)

        if collision_moments is None and int(self.static.config.coll_type_id) == 1:
            section_t0 = self._section_start("collision_moments", stage_index)
            collision_moments = self.collision_moments_fn(stage_state)
            self._block(collision_moments)
            self._section_done("collision_moments", stage_index, section_t0)

        section_t0 = self._section_start("ohm_lambda", stage_index)
        lambda_ohm = self.ohm_lambda_from_state_fn(stage_state)
        self._block(lambda_ohm)
        self._section_done("ohm_lambda", stage_index, section_t0)
        if collision_moments is None:
            section_t0 = self._section_start("ohm_b", stage_index)
            b_ohm = self.ohm_b_from_state_fn(stage_state, collog)
            self._block(b_ohm)
            self._section_done("ohm_b", stage_index, section_t0)
        else:
            if self.static_ohm_b_mode == "analytic":
                section_t0 = self._section_start("ohm_b_static_analytic", stage_index)
                b_static = self.static_ohm_b_analytic_from_state_fn(stage_state)
                self._block(b_static)
                self._section_done("ohm_b_static_analytic", stage_index, section_t0)
            elif self.static_ohm_b_mode == "components":
                section_t0 = self._section_start("ohm_b_static_components", stage_index)
                static_components = self.static_ohm_b_local_components_from_state_fn(stage_state)
                self._block(static_components)
                self._section_done("ohm_b_static_components", stage_index, section_t0)
                section_t0 = self._section_start("ohm_b_static_finish", stage_index)
                b_static = self.finish_static_ohm_b_components_fn(static_components)
                self._block(b_static)
                self._section_done("ohm_b_static_finish", stage_index, section_t0)
            else:
                local_mu_size, mu_chunk_size = self._section_mu_plan(stage_state)
                n_mu_chunks = local_mu_size // mu_chunk_size
                b_static = None
                for chunk_index, mu_start in enumerate(range(0, local_mu_size, mu_chunk_size), start=1):
                    mu_stop = mu_start + mu_chunk_size
                    section_name = f"ohm_b_static_rhs_mu {chunk_index}/{n_mu_chunks} [{mu_start}:{mu_stop}]"
                    section_t0 = self._section_start(section_name, stage_index)
                    static_mu = self.static_rhs_mu_chunk_from_state_fn(
                        stage_state,
                        jnp.asarray(mu_start, dtype=jnp.int32),
                    )
                    self._block(static_mu)
                    self._section_done(section_name, stage_index, section_t0)
                    section_name = f"ohm_b_project_mu {chunk_index}/{n_mu_chunks} [{mu_start}:{mu_stop}]"
                    section_t0 = self._section_start(section_name, stage_index)
                    b_chunk = self.ohm_b_project_mu_chunk_fn(static_mu, jnp.asarray(mu_start, dtype=jnp.int32))
                    self._block(b_chunk)
                    b_static = b_chunk if b_static is None else b_static + b_chunk
                    self._block(b_static)
                    self._section_done(section_name, stage_index, section_t0)
            section_t0 = self._section_start("ohm_b_collision", stage_index)
            b_collision = self.ohm_b_collision_from_state_with_moments_fn(stage_state, collog, collision_moments)
            self._block(b_collision)
            self._section_done("ohm_b_collision", stage_index, section_t0)
            section_t0 = self._section_start("ohm_b_add", stage_index)
            b_ohm = b_static + b_collision
            self._block(b_ohm)
            self._section_done("ohm_b_add", stage_index, section_t0)
        section_t0 = self._section_start("ohm_solve", stage_index)
        e_parallel, ohms_info = self.ohm_solve_fn(stage_state, lambda_ohm, b_ohm, ohm_initial_guess)
        self._block((e_parallel, ohms_info))
        self._section_done("ohm_solve", stage_index, section_t0)
        section_t0 = self._section_start("finish_rhs", stage_index)
        if collision_moments is None:
            rhs = self.finish_rhs_from_state_fn(stage_state, collog, e_parallel)
        else:
            rhs = self.finish_rhs_from_state_with_moments_fn(stage_state, collog, collision_moments, e_parallel)
        self._block(rhs)
        self._section_done("finish_rhs", stage_index, section_t0)
        zero = jnp.asarray(0.0, dtype=jnp.float64)
        return (
            rhs,
            JaxStageDiagnostics(
                rhs_max_abs=zero,
                field_solve=field_info,
                ohms_law=ohms_info,
            ),
            (phi, apar, bpar),
            e_parallel,
        )

    def _block(self, value) -> None:
        if self.block_between_sections:
            _block_until_ready(value)

    def _section_start(self, name: str, stage: int) -> float:
        _emit_section_progress(self.progress, "start", name, stage)
        return perf_counter()

    def _section_done(self, name: str, stage: int, start: float) -> None:
        _emit_section_progress(self.progress, "done", name, stage, perf_counter() - start)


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


def solve_fields_for_state_sharded_spmd(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
    layout,
) -> tuple[JaxState, JaxSolveDiagnostics]:
    """Return ``state`` with fields solved locally on each sharded phi block."""

    mesh = _runtime_mesh_from_layout(layout)
    _require_supported_runtime_layout(layout, context="solve_fields_for_state_sharded_spmd")
    _require_supported_solver(solver_state.field_solver, name="field_solver")
    inputs = field_inputs_sharded_spmd(state.f, static, mesh)
    phi, apar, bpar, info = _solve_fields_phi_sharded_spmd(
        state,
        static,
        inputs,
        solver_state,
        mesh,
        initial_guess=(state.phi, state.apar, state.bpar),
    )
    return replace_jax_fields(state, phi=phi, apar=apar, bpar=bpar), info


def solve_fields_for_state_phi_sharded_spmd(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
    mesh,
) -> tuple[JaxState, JaxSolveDiagnostics]:
    """Return ``state`` with fields solved locally through the legacy phi entrypoint."""

    return solve_fields_for_state_sharded_spmd(state, static, solver_state, mesh)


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


def _evolve_stage_phi_sharded_spmd(
    stage_state: JaxState,
    static: JaxStaticContext,
    *,
    mesh,
    solve_fields_before_rhs: bool,
    collog,
    solver_state: JaxSolverState,
    field_initial_guess=None,
    ohm_initial_guess=None,
    collision_moments=None,
    collect_diagnostics: bool = True,
):
    with jax.named_scope("field_inputs"):
        inputs = field_inputs_sharded_spmd(stage_state.f, static, mesh)
    with jax.named_scope("field_solve_phi_sharded"):
        phi, apar, bpar, field_info = _solve_fields_phi_sharded_spmd(
            stage_state,
            static,
            inputs,
            solver_state,
            mesh,
            initial_guess=field_initial_guess,
            collect_diagnostics=collect_diagnostics,
        )
    if solve_fields_before_rhs:
        with jax.named_scope("replace_stage_fields"):
            stage_state = replace_jax_fields(stage_state, phi=phi, apar=apar, bpar=bpar)

    with jax.named_scope("pre_dynamic_rhs"):
        pre_dynamic_df, _pre_dynamic_metrics = compute_pre_dynamic_rhs_sharded_spmd(
            stage_state,
            static,
            collog,
            mesh,
            collision_moments=collision_moments,
            collect_metrics=False,
        )
    with jax.named_scope("ohms_inputs"):
        lambda_ohm, b_ohm, dfdvp = compute_ohm_buffers_sharded_spmd(
            stage_state,
            pre_dynamic_df,
            static,
            mesh,
        )
    with jax.named_scope("ohms_solve_phi_sharded"):
        e_parallel, ohms_info = _solve_ohms_phi_sharded_spmd(
            stage_state,
            static,
            lambda_ohm,
            b_ohm,
            solver_state,
            mesh,
            initial_guess=ohm_initial_guess,
            collect_diagnostics=collect_diagnostics,
        )
    with jax.named_scope("finish_rhs"):
        rhs, _finish_metrics = finish_rhs_with_epar_sharded_spmd(
            stage_state,
            pre_dynamic_df,
            e_parallel,
            static,
            mesh,
            dfdvp=dfdvp,
            collect_metrics=False,
        )
    return (
        rhs,
        JaxStageDiagnostics(
            rhs_max_abs=_max_abs(rhs) if collect_diagnostics else jnp.asarray(0.0, dtype=jnp.float64),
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
    state: JaxState | None,
    static: JaxStaticContext,
    field_inputs: JaxFieldInputs,
    solver_state: JaxSolverState,
    *,
    initial_guess=None,
    manual_axis_names: tuple[str, ...] = (),
):
    n_phi = int(field_inputs.co_qn.shape[0])
    if initial_guess is None:
        if state is None:
            raise ValueError("_solve_fields requires initial_guess when state is not provided")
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
                manual_axis_names=manual_axis_names,
            )
        phi_planes = field_solution_batch[0]
        apar_planes = field_solution_batch[1]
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


def _field_bpar_planes(field_inputs: JaxFieldInputs, static: JaxStaticContext):
    if static.config.with_bpar:
        return field_inputs.b_bpar
    return jnp.zeros_like(field_inputs.b_bpar)


def _solve_field_equation(
    field_inputs: JaxFieldInputs,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
    *,
    equation: str,
    x0,
    manual_axis_names: tuple[str, ...] = (),
):
    if equation not in {"quasineutrality", "ampere"}:
        raise ValueError(f"unsupported field equation {equation!r}")
    n_phi = int(field_inputs.co_qn.shape[0])
    if _uses_matrix_free_solver(solver_state.field_solver, static):
        def assemble_plane_iterative(phi_index):
            return field_operator_hierarchy_for_stage_equation(
                field_inputs,
                static,
                phi_index,
                equation=equation,
            )

        with jax.named_scope(f"{equation}_field_assembly"):
            coeffs, rhs, diag, levels = jax.vmap(assemble_plane_iterative)(jnp.arange(n_phi, dtype=jnp.int32))
        with jax.named_scope(f"{equation}_solve"):
            return _map_matrix_free_solves(
                coeffs,
                rhs,
                diag,
                static,
                solver_state,
                backend=solver_state.field_solver,
                level_operators=levels,
                x0=x0,
                manual_axis_names=manual_axis_names,
            )

    def assemble_plane(phi_index):
        return field_system_for_stage_equation(
            field_inputs,
            static,
            phi_index,
            equation=equation,
        )

    with jax.named_scope(f"{equation}_field_assembly"):
        data, rhs = jax.vmap(assemble_plane)(jnp.arange(n_phi, dtype=jnp.int32))
    with jax.named_scope(f"{equation}_solve"):
        solution, info = _map_direct_solves(data, rhs, static)
    return solution, _compact_solver_arrays(
        info.max_residual_norm,
        info.max_relative_residual,
        info.iterations,
    )


def _solve_fields_phi_sharded_spmd(
    state: JaxState,
    static: JaxStaticContext,
    field_inputs: JaxFieldInputs,
    solver_state: JaxSolverState,
    mesh,
    *,
    initial_guess=None,
    collect_diagnostics: bool = True,
):
    from jax import lax
    from jax.sharding import PartitionSpec as P

    if _is_single_runtime_partition(mesh):
        return _solve_fields(
            state,
            static,
            field_inputs,
            solver_state,
            initial_guess=initial_guess,
        )

    sp_partitions = int(mesh.shape.get("sp", 1))
    vp_partitions = int(mesh.shape.get("vp", 1))
    mu_partitions = int(mesh.shape.get("mu", 1))
    active_field_lanes = sp_partitions * vp_partitions * mu_partitions
    split_field_equations = _field_solve_distribution(solver_state) == "equation_split" and active_field_lanes >= 2
    axis_names = set(str(axis) for axis in getattr(mesh, "axis_names", ("phi",)))
    field_specs = (P("phi", None), P("phi", None), P("phi", None), P("phi", None))
    if initial_guess is None:
        phi_x0, apar_x0, bpar_x0 = state.phi, state.apar, state.bpar
    else:
        phi_x0, apar_x0, bpar_x0 = initial_guess

    @jax.shard_map(
        mesh=mesh,
        in_specs=(
            *field_specs,
            P("phi", None),
            P("phi", None),
            P("phi", None),
        ),
        out_specs=(P("phi", None), P("phi", None), P("phi", None), P(), P(), P()),
        axis_names=axis_names,
    )
    def solve_local(co_qn, b_qn, b_amps_law, b_bpar, px0, ax0, bx0):
        def owner_solve(_):
            local_inputs = JaxFieldInputs(
                co_qn=co_qn,
                b_qn=b_qn,
                b_amps_law=b_amps_law,
                b_bpar=b_bpar,
            )
            phi_owner, apar_owner, bpar_owner, info = _solve_fields(
                None,
                static,
                local_inputs,
                solver_state,
                initial_guess=(px0, ax0, bx0),
                manual_axis_names=("phi",),
            )
            if not collect_diagnostics:
                return (
                    phi_owner,
                    apar_owner,
                    bpar_owner,
                    jnp.asarray(0.0, dtype=jnp.float64),
                    jnp.asarray(0.0, dtype=jnp.float64),
                    jnp.asarray(0, dtype=jnp.int32),
                )
            return (
                phi_owner,
                apar_owner,
                bpar_owner,
                lax.pmax(info.max_residual_norm, axis_name="phi"),
                lax.pmax(info.max_relative_residual, axis_name="phi"),
                lax.pmax(info.iterations, axis_name="phi"),
            )

        def skipped_solve(_):
            return (
                jnp.zeros_like(px0),
                jnp.zeros_like(ax0),
                jnp.zeros_like(bx0),
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0, dtype=jnp.int32),
            )

        def velocity_lane_index():
            lane = jnp.asarray(0, dtype=jnp.int32)
            stride = 1
            if mu_partitions > 1:
                lane = lane + lax.axis_index("mu") * stride
                stride *= mu_partitions
            if vp_partitions > 1:
                lane = lane + lax.axis_index("vp") * stride
                stride *= vp_partitions
            if sp_partitions > 1:
                lane = lane + lax.axis_index("sp") * stride
            return lane

        def equation_split_solve():
            local_inputs = JaxFieldInputs(
                co_qn=co_qn,
                b_qn=b_qn,
                b_amps_law=b_amps_law,
                b_bpar=b_bpar,
            )
            lane = velocity_lane_index()

            def solve_quasineutrality(_):
                phi_lane, info = _solve_field_equation(
                    local_inputs,
                    static,
                    solver_state,
                    equation="quasineutrality",
                    x0=px0,
                    manual_axis_names=("phi",),
                )
                if not collect_diagnostics:
                    return (
                        phi_lane,
                        jnp.asarray(0.0, dtype=jnp.float64),
                        jnp.asarray(0.0, dtype=jnp.float64),
                        jnp.asarray(0, dtype=jnp.int32),
                    )
                return (
                    phi_lane,
                    lax.pmax(info.max_residual_norm, axis_name="phi"),
                    lax.pmax(info.max_relative_residual, axis_name="phi"),
                    lax.pmax(info.iterations, axis_name="phi"),
                )

            def skip_phi(_):
                return (
                    jnp.zeros_like(px0),
                    jnp.asarray(0.0, dtype=jnp.float64),
                    jnp.asarray(0.0, dtype=jnp.float64),
                    jnp.asarray(0, dtype=jnp.int32),
                )

            def solve_ampere(_):
                apar_lane, info = _solve_field_equation(
                    local_inputs,
                    static,
                    solver_state,
                    equation="ampere",
                    x0=ax0,
                    manual_axis_names=("phi",),
                )
                if not collect_diagnostics:
                    return (
                        apar_lane,
                        jnp.asarray(0.0, dtype=jnp.float64),
                        jnp.asarray(0.0, dtype=jnp.float64),
                        jnp.asarray(0, dtype=jnp.int32),
                    )
                return (
                    apar_lane,
                    lax.pmax(info.max_residual_norm, axis_name="phi"),
                    lax.pmax(info.max_relative_residual, axis_name="phi"),
                    lax.pmax(info.iterations, axis_name="phi"),
                )

            def skip_apar(_):
                return (
                    jnp.zeros_like(ax0),
                    jnp.asarray(0.0, dtype=jnp.float64),
                    jnp.asarray(0.0, dtype=jnp.float64),
                    jnp.asarray(0, dtype=jnp.int32),
                )

            phi_lane, qn_residual, qn_relative, qn_iterations = lax.cond(
                lane == 0,
                solve_quasineutrality,
                skip_phi,
                operand=None,
            )
            apar_lane, amp_residual, amp_relative, amp_iterations = lax.cond(
                lane == 1,
                solve_ampere,
                skip_apar,
                operand=None,
            )
            bpar_lane = lax.cond(
                lane == 0,
                lambda _: _field_bpar_planes(local_inputs, static),
                lambda _: jnp.zeros_like(bx0),
                operand=None,
            )
            return (
                phi_lane,
                apar_lane,
                bpar_lane,
                jnp.maximum(qn_residual, amp_residual),
                jnp.maximum(qn_relative, amp_relative),
                jnp.maximum(qn_iterations, amp_iterations),
            )

        if sp_partitions > 1 or vp_partitions > 1 or mu_partitions > 1:
            if split_field_equations:
                phi_out, apar_out, bpar_out, residual, relative, iterations = equation_split_solve()
            else:
                is_owner = jnp.asarray(True)
                if sp_partitions > 1:
                    is_owner = is_owner & (lax.axis_index("sp") == 0)
                if vp_partitions > 1:
                    is_owner = is_owner & (lax.axis_index("vp") == 0)
                if mu_partitions > 1:
                    is_owner = is_owner & (lax.axis_index("mu") == 0)
                phi_out, apar_out, bpar_out, residual, relative, iterations = lax.cond(
                    is_owner,
                    owner_solve,
                    skipped_solve,
                    operand=None,
                )
            if sp_partitions > 1:
                phi_out = lax.psum(phi_out, axis_name="sp")
                apar_out = lax.psum(apar_out, axis_name="sp")
                bpar_out = lax.psum(bpar_out, axis_name="sp")
            if vp_partitions > 1:
                phi_out = lax.psum(phi_out, axis_name="vp")
                apar_out = lax.psum(apar_out, axis_name="vp")
                bpar_out = lax.psum(bpar_out, axis_name="vp")
            if mu_partitions > 1:
                phi_out = lax.psum(phi_out, axis_name="mu")
                apar_out = lax.psum(apar_out, axis_name="mu")
                bpar_out = lax.psum(bpar_out, axis_name="mu")
        else:
            phi_out, apar_out, bpar_out, residual, relative, iterations = owner_solve(None)
        if not collect_diagnostics:
            return (
                phi_out,
                apar_out,
                bpar_out,
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0, dtype=jnp.int32),
            )
        if sp_partitions > 1:
            residual = lax.pmax(residual, axis_name="sp")
            relative = lax.pmax(relative, axis_name="sp")
            iterations = lax.pmax(iterations, axis_name="sp")
        if vp_partitions > 1:
            residual = lax.pmax(residual, axis_name="vp")
            relative = lax.pmax(relative, axis_name="vp")
            iterations = lax.pmax(iterations, axis_name="vp")
        if mu_partitions > 1:
            residual = lax.pmax(residual, axis_name="mu")
            relative = lax.pmax(relative, axis_name="mu")
            iterations = lax.pmax(iterations, axis_name="mu")
        return (
            phi_out,
            apar_out,
            bpar_out,
            lax.pmax(residual, axis_name="phi"),
            lax.pmax(relative, axis_name="phi"),
            lax.pmax(iterations, axis_name="phi"),
        )

    phi, apar, bpar, residual, relative, iterations = solve_local(
        field_inputs.co_qn,
        field_inputs.b_qn,
        field_inputs.b_amps_law,
        field_inputs.b_bpar,
        phi_x0,
        apar_x0,
        bpar_x0,
    )
    return phi, apar, bpar, _compact_solver_arrays(residual, relative, iterations)


def _solve_ohms(
    state: JaxState | None,
    static: JaxStaticContext,
    lambda_ohm,
    b_ohm,
    solver_state: JaxSolverState,
    *,
    initial_guess=None,
    manual_axis_names: tuple[str, ...] = (),
):
    n_phi = int(lambda_ohm.shape[0])
    if _uses_matrix_free_solver(solver_state.ohms_law_backend, static):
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
                manual_axis_names=manual_axis_names,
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


def _solve_ohms_phi_sharded_spmd(
    state: JaxState,
    static: JaxStaticContext,
    lambda_ohm,
    b_ohm,
    solver_state: JaxSolverState,
    mesh,
    *,
    initial_guess=None,
    collect_diagnostics: bool = True,
):
    from jax import lax
    from jax.sharding import PartitionSpec as P

    if initial_guess is None:
        initial_guess = jnp.zeros_like(b_ohm)
    if _is_single_runtime_partition(mesh):
        return _solve_ohms(
            state,
            static,
            lambda_ohm,
            b_ohm,
            solver_state,
            initial_guess=initial_guess,
        )

    sp_partitions = int(mesh.shape.get("sp", 1))
    vp_partitions = int(mesh.shape.get("vp", 1))
    mu_partitions = int(mesh.shape.get("mu", 1))
    axis_names = set(str(axis) for axis in getattr(mesh, "axis_names", ("phi",)))

    @jax.shard_map(
        mesh=mesh,
        in_specs=(P("phi", None), P("phi", None), P("phi", None)),
        out_specs=(P("phi", None), P(), P(), P()),
        axis_names=axis_names,
    )
    def solve_local(lambda_local, b_local, x0_local):
        def owner_solve(_):
            epar_owner, info = _solve_ohms(
                None,
                static,
                lambda_local,
                b_local,
                solver_state,
                initial_guess=x0_local,
                manual_axis_names=("phi",),
            )
            if not collect_diagnostics:
                return (
                    epar_owner,
                    jnp.asarray(0.0, dtype=jnp.float64),
                    jnp.asarray(0.0, dtype=jnp.float64),
                    jnp.asarray(0, dtype=jnp.int32),
                )
            return (
                epar_owner,
                lax.pmax(info.max_residual_norm, axis_name="phi"),
                lax.pmax(info.max_relative_residual, axis_name="phi"),
                lax.pmax(info.iterations, axis_name="phi"),
            )

        def skipped_solve(_):
            return (
                jnp.zeros_like(x0_local),
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0, dtype=jnp.int32),
            )

        if sp_partitions > 1 or vp_partitions > 1 or mu_partitions > 1:
            is_owner = jnp.asarray(True)
            if sp_partitions > 1:
                is_owner = is_owner & (lax.axis_index("sp") == 0)
            if vp_partitions > 1:
                is_owner = is_owner & (lax.axis_index("vp") == 0)
            if mu_partitions > 1:
                is_owner = is_owner & (lax.axis_index("mu") == 0)
            epar, residual, relative, iterations = lax.cond(
                is_owner,
                owner_solve,
                skipped_solve,
                operand=None,
            )
            if sp_partitions > 1:
                epar = lax.psum(epar, axis_name="sp")
            if vp_partitions > 1:
                epar = lax.psum(epar, axis_name="vp")
            if mu_partitions > 1:
                epar = lax.psum(epar, axis_name="mu")
        else:
            epar, residual, relative, iterations = owner_solve(None)
        if not collect_diagnostics:
            return (
                epar,
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(0, dtype=jnp.int32),
            )
        if sp_partitions > 1:
            residual = lax.pmax(residual, axis_name="sp")
            relative = lax.pmax(relative, axis_name="sp")
            iterations = lax.pmax(iterations, axis_name="sp")
        if vp_partitions > 1:
            residual = lax.pmax(residual, axis_name="vp")
            relative = lax.pmax(relative, axis_name="vp")
            iterations = lax.pmax(iterations, axis_name="vp")
        if mu_partitions > 1:
            residual = lax.pmax(residual, axis_name="mu")
            relative = lax.pmax(relative, axis_name="mu")
            iterations = lax.pmax(iterations, axis_name="mu")
        return (
            epar,
            lax.pmax(residual, axis_name="phi"),
            lax.pmax(relative, axis_name="phi"),
            lax.pmax(iterations, axis_name="phi"),
        )

    epar, residual, relative, iterations = solve_local(lambda_ohm, b_ohm, initial_guess)
    return epar, _compact_solver_arrays(residual, relative, iterations)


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
    manual_axis_names: tuple[str, ...] = (),
):
    if solver == "bicgstab":
        batch_shape = rhs.shape[:-1]
        solution, diagnostics = solve_field_operator_gmg_batched(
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
            manual_axis_names=manual_axis_names,
        )
        return _unflatten_field_solve_batch(solution, batch_shape), diagnostics
    if solver == "vcycle":
        batch_shape = rhs.shape[:-1]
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
            manual_axis_names=manual_axis_names,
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
    if backend == "jax_gmg":
        n_levels = int(static.field_solver_arrays.get("gmg_n_levels", 1))
        if n_levels == 1:
            return False
        return True
    return False


def _field_solve_distribution(solver_state: JaxSolverState) -> str:
    return str(getattr(solver_state, "field_solve_distribution", "owner_broadcast"))


def _ensure_field_state_layout(
    state: JaxState,
    static: JaxStaticContext,
    solver_state: JaxSolverState,
) -> JaxState:
    return state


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


def _abstract_like(value):
    """Return a ShapeDtypeStruct tree matching ``value`` without device buffers."""

    if value is None:
        return None
    if hasattr(value, "shape") and hasattr(value, "dtype"):
        sharding = getattr(value, "sharding", None)
        return jax.ShapeDtypeStruct(
            tuple(value.shape),
            value.dtype,
            sharding=sharding,
            weak_type=bool(getattr(value, "weak_type", False)),
        )
    if hasattr(value, "_fields"):
        return type(value)(*(_abstract_like(item) for item in value))
    if isinstance(value, tuple):
        return tuple(_abstract_like(item) for item in value)
    if isinstance(value, list):
        return [_abstract_like(item) for item in value]
    if isinstance(value, dict):
        return {key: _abstract_like(item) for key, item in value.items()}
    arr = jnp.asarray(value)
    return jax.ShapeDtypeStruct(tuple(arr.shape), arr.dtype, weak_type=bool(getattr(arr, "weak_type", False)))


def _abstract_scalar_like(value, reference):
    """Return a scalar abstract value with the sharding of ``reference``."""

    dtype = getattr(value, "dtype", jnp.asarray(value).dtype)
    return jax.ShapeDtypeStruct(
        (),
        dtype,
        sharding=getattr(reference, "sharding", None),
        weak_type=bool(getattr(value, "weak_type", False)),
    )


def _stage_barrier_value(accumulated, previous_df, diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0):
    """Return a stage barrier payload that avoids blocking duplicate full ``f`` buffers."""

    return (diagnostics, phi_x0, apar_x0, bpar_x0, epar_x0)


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


def _is_single_phi_partition(mesh) -> bool:
    return int(mesh.shape["phi"]) == 1


def _is_single_runtime_partition(mesh) -> bool:
    return all(int(size) == 1 for size in getattr(mesh, "shape", {}).values())


def _collision_aux_parts(value):
    if isinstance(value, tuple):
        return value
    return value, None


def _runtime_mesh_from_layout(layout):
    return getattr(layout, "mesh", layout)


def _require_supported_runtime_layout(layout, *, context: str) -> None:
    config = getattr(layout, "kinetic", None)
    if config is not None:
        config.require_supported_runtime(context=context)


def _require_supported_solver(value: str, *, name: str) -> None:
    if value not in {"jax_direct", "jax_gmg"}:
        raise ValueError(
            f"{name}={value!r} is not supported; use 'jax_direct' or 'jax_gmg'."
        )


def _require_supported_field_solve_distribution(value: str) -> None:
    if value not in _FIELD_SOLVE_DISTRIBUTIONS:
        supported_s = ", ".join(sorted(_FIELD_SOLVE_DISTRIBUTIONS))
        raise ValueError(
            f"field_solve_distribution={value!r} is not supported; choose one of: {supported_s}"
        )
