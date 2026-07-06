"""Runtime execution assembly for run workflows."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from genejax_refactor.backend import jax_process_reduce_sum
from genejax_refactor.backend.jax_process import current_jax_process_context
from genejax_refactor.field_solver import FieldSolverPlacement
from genejax_refactor.field_solver.runtime import (
    field_initial_guess_from_state,
    solve_fields_for_state,
)
from genejax_refactor.io.state import VelocityGrid
from genejax_refactor.kinetic.collision_operator import collision_coulomb_logarithm
from genejax_refactor.model import StaticModel
from genejax_refactor.runtime import (
    EventCounter,
    RuntimeObserver,
    RuntimePlan,
    RuntimeReport,
    RuntimeRunResult,
    build_runtime_report,
    run_steps,
)
from genejax_refactor.runtime.materialization import (
    assert_process_local_distribution,
    axis_sharding_spec,
    local_rank_layouts,
    primary_axis_layout,
    process_local_context,
)
from genejax_refactor.sharding import (
    ShardingLayout,
    single_process_layout,
)
from genejax_refactor.state import DynamicState
from genejax_refactor.timestep.adams_bashforth import AdamsBashforth4Runner
from genejax_refactor.timestep.axis_sharded_runner import step_axis_sharded_case
from genejax_refactor.timestep.direct_runner import step_direct_3_8_case, step_direct_case
from genejax_refactor.timestep.process_local_runner import (
    _local_kinetic_static_arrays,
    solve_process_local_maxwell_fields_for_state,
    step_process_local_case,
)
from genejax_refactor.workflows.initial_state import (
    initial_state_source,
    restart_storage_mode,
)
from genejax_refactor.workflows.output import (
    resolve_output_distribution,
    state_all_finite,
    write_final_outputs,
    write_initial_outputs,
    write_run_outputs,
    write_step_outputs,
)
from genejax_refactor.workflows.request import RunRequest, is_axis_sharded_request

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class RunArtifacts:
    """Materialized outputs from one refactor run."""

    run_result: RuntimeRunResult
    report: RuntimeReport
    output_dir: Path
    output_manifest: tuple[dict[str, Any], ...] = ()


@dataclass(frozen=True)
class StepContext:
    """Plan and step function ready for direct benchmarking."""

    plan: RuntimePlan
    step_function: Any
    state: DynamicState


@dataclass(frozen=True)
class RuntimeExecutionContext:
    """Process topology and local runtime context for one request."""

    jax_context: Any
    process_context: Any | None
    sharding_parts: int


def build_step_context(
    request: RunRequest,
    *,
    static_model: StaticModel,
    initial_state: DynamicState,
) -> StepContext:
    """Return a ready-to-use plan and step function without running any steps.

    Intended for benchmarking: the caller can run warmup steps to trigger JIT
    compilation, then time subsequent steps with jax.block_until_ready().
    """
    runtime_context = runtime_context_for_request(request, static_model)
    if runtime_context.process_context is not None:
        assert_process_local_distribution(initial_state, context=runtime_context.process_context)
    sharding_parts = runtime_context.sharding_parts
    plan = RuntimePlan(
        static_model=_runtime_static_model_for_request(static_model, request),
        dt=request.dt,
        cached_collision_logarithm=_cached_collision_logarithm(
            static_model,
            initial_state,
            process_context=runtime_context.process_context,
        ),
        sharding_spec=axis_sharding_spec(request.sharding, parts=sharding_parts)
        if is_axis_sharded_request(request)
        else None,
        metadata=(
            ("collision_logarithm_policy", "fixed_initial"),
            ("runtime", request.sharding),
            ("distributed_backend", request.distributed_backend),
            ("jax_mode", request.jax_mode),
            ("field_solver", request.field_solver),
            ("time_scheme", request.time_scheme),
            ("sharding_parts", sharding_parts),
            (
                "runtime_storage",
                "process_local"
                if runtime_context.process_context is not None
                else "global_primary_materialized",
            ),
            (
                "distribution_storage",
                "process_local" if runtime_context.process_context is not None else "global",
            ),
            *(() if runtime_context.process_context is None else runtime_context.process_context.metadata()),
        ),
    )
    return StepContext(
        plan=plan,
        step_function=_step_function_for_request(request),
        state=initial_state,
    )


def execute_run(
    request: RunRequest,
    *,
    static_model: StaticModel,
    initial_state: DynamicState,
    runtime_context: RuntimeExecutionContext | None = None,
    observers: Iterable[RuntimeObserver] = (),
) -> RunArtifacts:
    """Execute a prepared run request from an already-built model/state."""

    runtime_context = runtime_context_for_request(request, static_model) if runtime_context is None else runtime_context
    jax_context = runtime_context.jax_context
    sharding_parts = runtime_context.sharding_parts
    process_context = runtime_context.process_context
    runtime_initial_state = initial_state
    if process_context is not None:
        assert_process_local_distribution(runtime_initial_state, context=process_context)
    output_distribution = resolve_output_distribution(request, process_context=process_context)
    plan = RuntimePlan(
        static_model=_runtime_static_model_for_request(static_model, request),
        dt=request.dt,
        cached_collision_logarithm=_cached_collision_logarithm(
            static_model,
            runtime_initial_state,
            process_context=process_context,
        ),
        sharding_spec=axis_sharding_spec(request.sharding, parts=sharding_parts)
        if is_axis_sharded_request(request)
        else None,
        metadata=(
            ("collision_logarithm_policy", "fixed_initial"),
            ("runtime", request.sharding),
            ("distributed_backend", request.distributed_backend),
            ("jax_mode", request.jax_mode),
            ("field_solver", request.field_solver),
            ("time_scheme", request.time_scheme),
            ("initial_state_source", initial_state_source(request)),
            ("sharding_parts", sharding_parts),
            ("runtime_storage", "process_local" if process_context is not None else "global_primary_materialized"),
            ("distribution_storage", "process_local" if process_context is not None else "global"),
            ("output_distribution", output_distribution),
            *(() if process_context is None else process_context.metadata()),
        ),
    )
    counter = EventCounter()
    output_manifest: list[dict[str, Any]] = []
    step_callback = None
    retain_step_results = True
    if process_context is not None:
        output_manifest.extend(
            write_initial_outputs(
                request,
                runtime_initial_state,
                primary_writer=jax_context.primary_writer,
                process_context=process_context,
            )
        )

        def step_callback(step_result):
            output_manifest.extend(
                write_step_outputs(
                    request,
                    step_result.state,
                    diagnostics=step_result.diagnostics,
                    primary_writer=jax_context.primary_writer,
                    process_context=process_context,
                )
            )

        retain_step_results = False
    run_result = run_steps(
        plan,
        runtime_initial_state,
        num_steps=request.n_timesteps,
        step_function=_step_function_for_request(request),
        observers=(counter, *tuple(observers)),
        retain_step_results=retain_step_results,
        step_callback=step_callback,
    )
    output_run_result = run_result
    all_finite = _state_all_finite_across_processes(output_run_result.state, process_context=process_context)
    report = build_runtime_report(
        output_run_result,
        event_summary=counter.summary(),
        step_count=request.n_timesteps,
        metadata=(
            ("schema", "genejax_refactor.run_report.v1"),
            ("field_solver", request.field_solver),
            ("time_scheme", request.time_scheme),
            ("runtime", request.sharding),
            ("distributed_backend", request.distributed_backend),
            ("jax_mode", request.jax_mode),
            ("initial_state_source", initial_state_source(request)),
            ("restart_storage", restart_storage_mode(request, process_context=process_context)),
            ("collision_logarithm_policy", "fixed_initial"),
            ("params", str(request.paths.params)),
            ("audit_tolerance", 1.0e-10),
            ("all_finite", all_finite),
            ("sharding_process_count", sharding_parts if is_axis_sharded_request(request) else 1),
            ("sharding_axis", request.sharding if is_axis_sharded_request(request) else "none"),
            ("sharding_materialization", "none" if process_context is not None else ("gather_to_primary" if is_axis_sharded_request(request) else "none")),
            ("output_materialization", "sharded_process_local" if process_context is not None else "global"),
            ("runtime_storage", "process_local" if process_context is not None else "global_primary_materialized"),
            ("distribution_storage", "process_local" if process_context is not None else "global"),
            ("output_distribution", output_distribution),
            ("global_distribution_gather_count", 0 if process_context is not None else (1 if is_axis_sharded_request(request) else 0)),
            *jax_context.metadata(),
            *(() if process_context is None else process_context.metadata()),
        ),
    )
    if process_context is None:
        output_manifest = list(
            write_run_outputs(
                request,
                initial_state,
                output_run_result,
                report,
                primary_writer=jax_context.primary_writer,
            )
        )
    else:
        output_manifest.extend(
            write_final_outputs(
                request,
                runtime_initial_state,
                output_run_result,
                report,
                manifest=tuple(output_manifest),
                primary_writer=jax_context.primary_writer,
                process_context=process_context,
            )
        )
    return RunArtifacts(
        run_result=output_run_result,
        report=report,
        output_dir=request.paths.output_dir,
        output_manifest=tuple(output_manifest),
    )


def runtime_context_for_request(request: RunRequest, static_model: StaticModel) -> RuntimeExecutionContext:
    """Return the JAX/process-local context implied by a request before allocation."""

    jax_context = _jax_process_context_for_request(request)
    sharding_parts = _effective_sharding_parts(request, jax_context=jax_context)
    process_context = (
        _process_local_runtime_context(static_model, request, jax_context)
        if _is_jax_process_local_request(request)
        else None
    )
    return RuntimeExecutionContext(
        jax_context=jax_context,
        process_context=process_context,
        sharding_parts=sharding_parts,
    )


runtime_execution_context_for_request = runtime_context_for_request


def solve_initial_fields_for_runtime_state(
    request: RunRequest,
    static_model: StaticModel,
    state: DynamicState,
    *,
    runtime_context: RuntimeExecutionContext,
) -> DynamicState:
    """Solve initial fields without gathering a process-local distribution."""

    if runtime_context.process_context is None:
        return solve_fields_for_state(static_model, state)
    assert_process_local_distribution(state, context=runtime_context.process_context)
    plan = RuntimePlan(
        static_model=_runtime_static_model_for_request(static_model, request),
        dt=request.dt,
        sharding_spec=axis_sharding_spec(request.sharding, parts=runtime_context.sharding_parts),
        metadata=(
            ("runtime", request.sharding),
            ("sharding_parts", runtime_context.sharding_parts),
            ("field_solver", request.field_solver),
            ("time_scheme", request.time_scheme),
        ),
    )
    return solve_process_local_maxwell_fields_for_state(
        plan,
        state,
        axis=request.sharding,
        context=runtime_context.process_context,
        process_count=runtime_context.sharding_parts,
        initial_guess=field_initial_guess_from_state(state),
    )


def _step_function_for_request(request: RunRequest):
    if request.time_scheme == "ab4":
        return AdamsBashforth4Runner().step
    if request.time_scheme == "rk4-3/8":
        return step_direct_3_8_case
    if _is_jax_process_local_request(request):
        return _step_process_local_runner
    if is_axis_sharded_request(request):
        return step_axis_sharded_case
    return step_direct_case


def _step_process_local_runner(plan: RuntimePlan, state: DynamicState):
    return step_process_local_case(plan, state, global_step=step_direct_case)


def _materialize_process_local_run_result(run_result: RuntimeRunResult, *, axis: str, context):
    raise RuntimeError("global process-local run result materialization is disabled for distribution-sized state")


def _materialize_process_local_state(state: DynamicState, *, axis: str, context) -> DynamicState:
    raise RuntimeError("global process-local state materialization is disabled for distribution-sized state")


def _state_all_finite_across_processes(state: DynamicState, *, process_context) -> bool:
    local_finite = state_all_finite(state)
    if process_context is None or int(process_context.process_count) == 1:
        return bool(local_finite)
    local_value = jnp.asarray(1 if local_finite else 0, dtype=jnp.int32)
    reduced = jax_process_reduce_sum(local_value, process_count=int(process_context.process_count))
    return bool(np.asarray(reduced) == int(process_context.process_count))


def _cached_collision_logarithm(static_model: StaticModel, state: DynamicState, *, process_context=None):
    kinetic_arrays = static_model.kinetic_static_arrays
    if process_context is not None:
        kinetic_arrays = _local_kinetic_static_arrays(
            static_model,
            context=process_context,
            axis=process_context.axis,
        )
    collision = kinetic_arrays.get("collision", {})
    if not collision.get("production_collision_rhs"):
        return None
    return collision_coulomb_logarithm(
        jnp.asarray(state.distribution, dtype=jnp.float64),
        collision["collision_arrays"],
        collision["collision_params"],
    )


def _runtime_static_model_for_request(static_model: StaticModel, request: RunRequest) -> StaticModel:
    if not is_axis_sharded_request(request):
        return static_model
    return replace(
        static_model,
        sharding_spec=axis_sharding_spec(request.sharding, parts=_effective_sharding_parts(request)),
        field_solver_placement=FieldSolverPlacement(mode="delegated"),
    )


def _jax_process_context_for_request(request: RunRequest):
    if request.distributed_backend != "jax":
        return current_jax_process_context(mode="single_host")
    return current_jax_process_context(
        mode=request.jax_mode,
        coordinator_address=request.jax_coordinator_address,
    )


def _is_jax_process_local_request(request: RunRequest) -> bool:
    return (
        request.distributed_backend == "jax"
        and request.jax_mode == "distributed"
        and is_axis_sharded_request(request)
    )


def _process_local_runtime_context(static_model: StaticModel, request: RunRequest, jax_context):
    return process_local_context(
        _axis_sizes_from_model(static_model),
        axis=request.sharding,
        process_index=int(jax_context.process_index),
        process_count=_effective_sharding_parts(request, jax_context=jax_context),
        primary_writer=bool(jax_context.primary_writer),
    )


def _effective_sharding_parts(request: RunRequest, *, jax_context=None) -> int:
    if not is_axis_sharded_request(request):
        return 1
    if request.distributed_backend == "jax" and request.jax_mode == "distributed":
        context = _jax_process_context_for_request(request) if jax_context is None else jax_context
        return int(context.process_count)
    if request.distributed_backend == "jax" and request.jax_process_count != "auto":
        return int(request.jax_process_count)
    return 2


def runtime_layout_for_request(
    request: RunRequest,
    *,
    mesh: dict[str, Any],
    velocity: VelocityGrid,
) -> ShardingLayout:
    """Return the global or primary local layout implied by the run request."""

    axis_sizes = _axis_sizes_from_request(request, mesh=mesh, velocity=velocity)
    if request.sharding == "single":
        return single_process_layout(axis_sizes)
    if not is_axis_sharded_request(request):
        raise NotImplementedError(f"unsupported sharding mode: {request.sharding!r}")
    return primary_axis_layout(
        local_rank_layouts(
            axis_sizes,
            axis=request.sharding,
            parts=_effective_sharding_parts(request),
        )[0],
        axis=request.sharding,
    )


def _axis_sizes_from_request(
    request: RunRequest,
    *,
    mesh: dict[str, Any],
    velocity: VelocityGrid,
) -> dict[str, int]:
    return {
        "phi": int(mesh["n_phi"]),
        "species": len(request.run.species),
        "mesh": int(mesh["n_mesh"]),
        "v_parallel": int(velocity.vp.size),
        "mu": int(velocity.mu.size),
    }


def _axis_sizes_from_model(static_model: StaticModel) -> dict[str, int]:
    mesh = static_model.mesh
    velocity = static_model.velocity_grid
    return {
        "phi": int(mesh["n_phi"]),
        "species": len(static_model.species),
        "mesh": int(mesh["n_mesh"]),
        "v_parallel": int(velocity.vp.size),
        "mu": int(velocity.mu.size),
    }
