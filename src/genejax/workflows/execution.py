"""Runtime execution assembly for run workflows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

from genejax.backend import jax_process_reduce_sum
from genejax.backend.jax_process import current_jax_process_context
from genejax.field_solver import FieldSolverPlacement
from genejax.field_solver.runtime import (
    field_initial_guess_from_state,
    solve_fields_for_state,
)
from genejax.io.event_stream import JsonEventStream
from genejax.io.state import VelocityGrid
from genejax.kinetic.collision_operator import collision_coulomb_logarithm
from genejax.model import StaticModel, resolve_execution_policies
from genejax.runtime import (
    EventCounter,
    RunRetention,
    RuntimePlan,
    RuntimeReport,
    RuntimeRunResult,
    build_runtime_report,
    run_steps,
)
from genejax.runtime.materialization import (
    assert_process_local_distribution,
    axis_sharding_spec,
    local_rank_layouts,
    primary_axis_layout,
    process_local_context,
)
from genejax.runtime.prepared_run import PreparedRun, prepare_run, prepare_solver_resources
from genejax.runtime.resources import ExecutionSpec, SolverResources
from genejax.runtime.types import DEFAULT_RETENTION
from genejax.sharding import (
    ShardingLayout,
    single_process_layout,
)
from genejax.state import DynamicState
from genejax.timestep.axis_sharded_runner import step_axis_sharded_case
from genejax.timestep.direct_runner import step_direct_case
from genejax.timestep.process_local_runner import (
    solve_process_local_maxwell_fields_for_state,
    step_process_local_case,
)
from genejax.workflows.initial_state import (
    initial_state_source,
    restart_storage_mode,
)
from genejax.workflows.output import (
    resolve_output_distribution,
    state_all_finite,
    write_final_outputs,
    write_initial_outputs,
    write_step_outputs,
)
from genejax.workflows.request import RunRequest, is_axis_sharded_request

jax.config.update("jax_enable_x64", True)


@dataclass(frozen=True)
class RunArtifacts:
    """Materialized outputs from one solver run."""

    run_result: RuntimeRunResult
    report: RuntimeReport
    output_dir: Path
    output_manifest: tuple[dict[str, Any], ...] = ()


StepContext = PreparedRun


@dataclass(frozen=True)
class RuntimeExecutionContext:
    """Process topology and local runtime context for one request."""

    jax_context: Any
    process_context: Any | None
    sharding_parts: int
    resources: SolverResources | None = None
    device_sharding: Any | None = None


def build_step_context(
    request: RunRequest,
    *,
    static_model: StaticModel,
    initial_state: DynamicState,
    runtime_context: RuntimeExecutionContext | None = None,
) -> StepContext:
    """Return a ready-to-use plan and step function without running any steps.

    Intended for benchmarking: the caller can run warmup steps to trigger JIT
    compilation, then time subsequent steps with jax.block_until_ready().
    """
    runtime_context = runtime_context or runtime_context_for_request(request, static_model)
    if runtime_context.process_context is not None:
        assert_process_local_distribution(initial_state, context=runtime_context.process_context)
    sharding_parts = runtime_context.sharding_parts
    active_policies = resolve_execution_policies(request.policies, model=static_model)
    plan = RuntimePlan(
        static_model=_runtime_static_model_for_request(
            static_model, request, device_sharding=runtime_context.device_sharding,
        ),
        dt=request.dt,
        time_stepping_scheme=str(request.run.time_loop.time_stepping_scheme).lower(),
        memory_mode=request.memory_mode,
        cache_endpoint_rhs=request.cache_endpoint_rhs,
        device_sharding=runtime_context.device_sharding,
        resources=runtime_context.resources,
        execution=ExecutionSpec(request.sharding, request.distributed_backend, runtime_context.sharding_parts),
        cached_collision_logarithm=_cached_collision_logarithm(
            static_model, initial_state, layout=runtime_context.device_sharding),
        sharding_spec=axis_sharding_spec(request.sharding, parts=sharding_parts)
        if is_axis_sharded_request(request)
        else None,
        metadata=(
            ("collision_logarithm_policy", "fixed_initial"),
            ("runtime", request.sharding),
            ("distributed_backend", request.distributed_backend),
            ("jax_mode", request.jax_mode),
            ("field_solver", request.field_solver),
            ("sharding_parts", sharding_parts),
            (
                "runtime_storage",
                "process_local"
                if runtime_context.process_context is not None
                else ("device_sharded" if runtime_context.device_sharding is not None else "global_primary_materialized"),
            ),
            (
                "distribution_storage",
                "process_local" if runtime_context.process_context is not None else
                ("phi_species_sharded" if runtime_context.device_sharding is not None else "global"),
            ),
            ("execution_policies", active_policies.to_dict()),
            *(() if runtime_context.process_context is None else runtime_context.process_context.metadata()),
        ),
    )
    return prepare_run(
        plan=plan,
        step_function=_step_function_for_request(request),
        state=initial_state,
        profile=request.profile,
    )


def execute_run(
    request: RunRequest,
    *,
    static_model: StaticModel,
    initial_state: DynamicState | Callable[[], DynamicState],
    runtime_context: RuntimeExecutionContext | None = None,
    retention: RunRetention = DEFAULT_RETENTION,
) -> RunArtifacts:
    """Execute a prepared run request from an already-built model/state."""

    if request.rz_partitions > 1:
        raise NotImplementedError(
            "RZ ownership supports build_step_context and direct stepping; "
            "legacy output/checkpoint writers do not encode packed RZ row IDs")
    if request.sharding == "phi_species" and request.jax_mode == "distributed":
        raise NotImplementedError(
            "multi-host phi_species supports build_step_context and direct stepping; "
            "the legacy run_case output/checkpoint writer does not support global sharded arrays")

    initial_state = initial_state() if callable(initial_state) else initial_state
    runtime_context = runtime_context_for_request(request, static_model) if runtime_context is None else runtime_context
    jax_context = runtime_context.jax_context
    sharding_parts = runtime_context.sharding_parts
    process_context = runtime_context.process_context
    runtime_initial_state = initial_state
    if process_context is not None:
        assert_process_local_distribution(runtime_initial_state, context=process_context)
    output_distribution = resolve_output_distribution(request, process_context=process_context)
    prepared = build_step_context(
        request, static_model=static_model, initial_state=initial_state,
        runtime_context=runtime_context,
    )
    plan = prepared.plan
    runtime_initial_state = prepared.state
    step_function = prepared.step_function
    del prepared
    initial_state = None
    if static_model.prescribed_sources is not None:
        runtime_initial_state = plan.stepper.solve_endpoint_ohm(runtime_initial_state)
    counter = EventCounter()
    output_manifest: list[dict[str, Any]] = []
    event_stream = JsonEventStream(request.paths.output_dir / "events.json") if jax_context.primary_writer else None

    def step_callback(step_result):
        output_manifest.extend(write_step_outputs(
            request, step_result.state,
            primary_writer=jax_context.primary_writer,
            process_context=process_context,
        ))

    try:
        output_manifest.extend(write_initial_outputs(
            request, runtime_initial_state,
            primary_writer=jax_context.primary_writer,
            process_context=process_context,
        ))
        state_transfer = [runtime_initial_state]
        initial_summary = DynamicState(time=runtime_initial_state.time,
                                       step=runtime_initial_state.step, distribution=None)
        runtime_initial_state = None
        run_result = run_steps(
            plan, state_transfer.pop,
            num_steps=request.n_timesteps,
            step_function=step_function,
            observers=(counter,) + (() if event_stream is None else (event_stream,)),
            retention=retention,
            step_callback=step_callback,
        )
        if event_stream is not None:
            event_stream.publish()
    finally:
        counter.close()
        if event_stream is not None:
            event_stream.close()
        if request.profile and jax_context.primary_writer:
            from genejax.io.profiling import write_step_profile

            write_step_profile(
                request.paths.output_dir / "profile.json",
                plan.stepper.profiler.records,
                warmup_steps=request.profile_warmup_steps,
            )
    output_run_result = run_result
    all_finite = _state_all_finite_across_processes(output_run_result.state, process_context=process_context)
    report = build_runtime_report(
        output_run_result,
        event_summary=counter.summary(),
        step_count=request.n_timesteps,
        metadata=(
            ("schema", "genejax.run_report.v1"),
            ("field_solver", request.field_solver),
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
            ("runtime_storage", "process_local" if process_context is not None else
             ("device_sharded" if runtime_context.device_sharding is not None else "global_primary_materialized")),
            ("distribution_storage", "process_local" if process_context is not None else
             ("phi_species_sharded" if runtime_context.device_sharding is not None else "global")),
            ("memory_mode", plan.memory_mode),
            ("endpoint_rhs_cache", getattr(plan.stepper, "cache_endpoint_rhs",
                                           plan.time_stepping_scheme == "ferk4")),
            ("output_distribution", output_distribution),
            ("global_distribution_gather_count", 0 if process_context is not None else (1 if is_axis_sharded_request(request) else 0)),
            *jax_context.metadata(),
            *(() if process_context is None else process_context.metadata()),
        ),
    )
    output_manifest.extend(write_final_outputs(
        request, initial_summary, output_run_result, report,
        manifest=tuple(output_manifest),
        primary_writer=jax_context.primary_writer,
        process_context=process_context,
        events_streamed=True,
    ))
    return RunArtifacts(
        run_result=output_run_result,
        report=report,
        output_dir=request.paths.output_dir,
        output_manifest=tuple(output_manifest),
    )


def runtime_context_for_request(request: RunRequest, static_model: StaticModel) -> RuntimeExecutionContext:
    """Return the JAX/process-local context implied by a request before allocation."""

    device_sharding = None
    if request.sharding == "phi_species":
        if (request.jax_mode == "distributed" or request.mu_partitions > 1 or request.vp_partitions > 1 or request.rz_partitions > 1) and not _uses_bounded_execution(request, static_model):
            raise ValueError("multi-host phi_species currently requires supported bounded physics")
        from genejax.backend.jax.phi_species import PhiSpeciesSharding

        active_policies = resolve_execution_policies(request.policies, model=static_model)
        device_sharding = PhiSpeciesSharding.build(
            phi_parts=request.phi_partitions, species_parts=request.species_partitions,
            species_count=len(static_model.species), n_phi=int(static_model.mesh["n_phi"]),
            mu_parts=request.mu_partitions, n_mu=int(static_model.velocity_grid.mu.size),
            vp_parts=request.vp_partitions, n_vp=int(static_model.velocity_grid.vp.size),
            transport_policy=active_policies.sharding,
        ) if request.rz_partitions == 1 else None
        if request.rz_partitions > 1:
            from genejax.backend.jax.rz import RZSharding
            device_sharding = RZSharding.from_request(request, static_model)
    jax_context = _jax_process_context_for_request(request)
    sharding_parts = _effective_sharding_parts(request, jax_context=jax_context)
    process_context = (
        _process_local_runtime_context(static_model, request, jax_context)
        if _is_jax_process_local_request(request)
        else None
    )
    resources = prepare_solver_resources(static_model)
    if (
        device_sharding is not None
        and request.field_solver == "gmg"
        and request.species_partitions == 2
        and not _uses_bounded_execution(request, static_model)
    ):
        from genejax.field_solver.stage import build_jitted_gmg_field_stage_runner

        resources = replace(resources, field_solver=build_jitted_gmg_field_stage_runner(
            static_model.field_static, static_model.field_caches,
            static_model.policies["field"]["policy"], equation_mesh=device_sharding.mesh,
        ))
    return RuntimeExecutionContext(
        jax_context=jax_context,
        process_context=process_context,
        sharding_parts=sharding_parts,
        resources=resources,
        device_sharding=device_sharding,
    )


runtime_execution_context_for_request = runtime_context_for_request


def _uses_bounded_execution(request, static_model):
    from genejax.timestep.bounded_runner import supports_bounded
    return request.memory_mode != "legacy" and supports_bounded(
        static_model, request.sharding, profile=request.profile)


def solve_initial_fields_for_runtime_state(
    request: RunRequest,
    static_model: StaticModel,
    state: DynamicState,
    *,
    runtime_context: RuntimeExecutionContext,
) -> DynamicState:
    """Solve initial fields without gathering a process-local distribution."""

    from genejax.timestep.bounded_runner import BoundedRkRunner
    if _uses_bounded_execution(request, static_model):
        if runtime_context.device_sharding is not None:
            state = runtime_context.device_sharding.place_state(state)
        initial_runner = BoundedRkRunner(
            static_model, resources=runtime_context.resources,
            layout=runtime_context.device_sharding,
            minimum_memory=request.memory_mode == "minimum",
            policies=resolve_execution_policies(request.policies, model=static_model))
        if runtime_context.device_sharding is None:
            state = replace(state, distribution=jax.device_put(state.distribution, initial_runner.owner))
        fields, _ = initial_runner._maxwell(state.distribution, state.fields)
        return replace(state, fields=fields)
    if runtime_context.process_context is None:
        if runtime_context.device_sharding is not None:
            state = runtime_context.device_sharding.place_state(state)
        state = solve_fields_for_state(static_model, state, field_solver=runtime_context.resources.field_solver if runtime_context.resources else None)
        return runtime_context.device_sharding.place_state(state) if runtime_context.device_sharding is not None else state
    assert_process_local_distribution(state, context=runtime_context.process_context)
    plan = RuntimePlan(
        static_model=_runtime_static_model_for_request(static_model, request),
        dt=request.dt,
        time_stepping_scheme=str(request.run.time_loop.time_stepping_scheme).lower(),
        resources=runtime_context.resources,
        execution=ExecutionSpec(request.sharding, request.distributed_backend, runtime_context.sharding_parts),
        sharding_spec=axis_sharding_spec(request.sharding, parts=runtime_context.sharding_parts),
        metadata=(
            ("runtime", request.sharding),
            ("sharding_parts", runtime_context.sharding_parts),
            ("field_solver", request.field_solver),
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


def _cached_collision_logarithm(static_model: StaticModel, state: DynamicState, *, layout=None):
    collision = static_model.kinetic_static_arrays.get("collision", {})
    if not collision.get("production_collision_rhs"):
        return None
    if layout is not None and "rz" in layout.mesh.shape:
        from genejax.backend.jax.rz_tiles import RZTileKernels
        return RZTileKernels(static_model, layout=layout).coulomb_log(state.distribution)
    if (
        layout is not None
        and static_model.prescribed_sources is None
        and not static_model.plans["collision"].include_relaxation
    ):
        from genejax.backend.jax.owned_tiles import OwnedTileKernels
        return OwnedTileKernels(static_model, layout=layout).coulomb_log(state.distribution)
    distribution = (
        state.distribution
        if static_model.prescribed_sources is None
        else static_model.prescribed_sources.initial_distribution()
    )
    return collision_coulomb_logarithm(
        jnp.asarray(distribution, dtype=jnp.float64),
        collision["collision_arrays"],
        collision["collision_params"],
    )


def _runtime_static_model_for_request(
    static_model: StaticModel, request: RunRequest, *, device_sharding=None,
) -> StaticModel:
    if request.sharding == "phi_species" and device_sharding is not None and not _uses_bounded_execution(request, static_model):
        from genejax.backend.jax.phi_species_kernels import mesh_local_static_kernel

        static = static_model.kinetic_static_arrays["static"]
        if static.get("production_static_rhs"):
            return replace(static_model, kinetic_static_arrays={
                **static_model.kinetic_static_arrays,
                "static": {**static, "static_toroidal_kernel": mesh_local_static_kernel(static, device_sharding)},
            })
    if not is_axis_sharded_request(request):
        return static_model
    return replace(
        static_model,
        sharding_spec=axis_sharding_spec(request.sharding, parts=_effective_sharding_parts(request)),
        field_solver_placement=(
            FieldSolverPlacement(mode="local", replicated_inputs=False, returns_global_fields=False)
            if request.sharding == "phi" and _is_jax_process_local_request(request)
            else FieldSolverPlacement(mode="delegated")
        ),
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
    if request.sharding in {"single", "phi_species"}:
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
