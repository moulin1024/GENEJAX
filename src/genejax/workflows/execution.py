"""Runtime execution assembly for run workflows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp

from genejax.backend.jax_process import current_jax_process_context
from genejax.field_solver.runtime import solve_fields_for_state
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
from genejax.runtime.prepared_run import PreparedRun, prepare_run, prepare_solver_resources
from genejax.runtime.resources import ExecutionSpec, SolverResources
from genejax.runtime.types import DEFAULT_RETENTION
from genejax.sharding import ShardingLayout, single_process_layout
from genejax.state import DynamicState
from genejax.timestep.direct_runner import step_direct_case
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
from genejax.workflows.request import RunRequest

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
    sharding_parts: int
    resources: SolverResources | None = None
    device_sharding: Any | None = None
    _bundle_cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


def _get_or_build_stage_bundle(
    request: RunRequest,
    static_model: StaticModel,
    runtime_context: RuntimeExecutionContext,
):
    """Build and cache one shared ``JaxLoweredStageBundle`` for initial fields + stepping."""
    cached = runtime_context._bundle_cache.get("bundle")
    if cached is not None:
        return cached
    from genejax.backend.jax.stage_bundle import lower_gyrokinetic_stage_bundle

    active_policies = resolve_execution_policies(request.policies, model=static_model)
    bundle = lower_gyrokinetic_stage_bundle(
        static_model,
        resources=runtime_context.resources,
        layout=runtime_context.device_sharding,
        minimum_memory=request.memory_mode == "minimum",
        policies=active_policies,
    )
    runtime_context._bundle_cache["bundle"] = bundle
    return bundle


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
    sharding_parts = runtime_context.sharding_parts
    active_policies = resolve_execution_policies(request.policies, model=static_model)
    is_hypre = static_model.policies.get("field", {}).get("solver") == "hypre"
    cached_collog = (
        None
        if is_hypre
        else _cached_collision_logarithm_direct(static_model, initial_state)
    )
    is_multi_device = request.sharding == "phi_species"
    device_sharding = runtime_context.device_sharding
    plan = RuntimePlan(
        static_model=static_model,
        dt=request.dt,
        time_stepping_scheme=str(request.run.time_loop.time_stepping_scheme).lower(),
        memory_mode=request.memory_mode,
        cache_endpoint_rhs=request.cache_endpoint_rhs,
        device_sharding=device_sharding,
        resources=runtime_context.resources,
        execution=ExecutionSpec(
            request.sharding, request.distributed_backend, runtime_context.sharding_parts
        ),
        cached_collision_logarithm=cached_collog,
        sharding_spec=None if device_sharding is None else device_sharding.sharding_spec,
        sharding_layout=None if device_sharding is None else device_sharding.sharding_layout,
        metadata=(
            ("collision_logarithm_policy", "fixed_initial"),
            ("runtime", request.sharding),
            ("distributed_backend", request.distributed_backend),
            ("jax_mode", request.jax_mode),
            ("field_solver", request.field_solver),
            ("sharding_parts", sharding_parts),
            (
                "runtime_storage",
                "device_sharded" if is_multi_device else "global_primary_materialized",
            ),
            (
                "distribution_storage",
                "phi_species_sharded" if is_multi_device else "global",
            ),
            ("execution_policies", active_policies.to_dict()),
        ),
    )
    return prepare_run(
        plan=plan,
        step_function=step_direct_case,
        state=initial_state,
        profile=request.profile,
        stage_bundle=runtime_context._bundle_cache.get("bundle"),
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
            "output/checkpoint writers do not encode packed RZ row IDs"
        )
    if request.sharding == "phi_species" and request.jax_mode == "distributed":
        raise NotImplementedError(
            "multi-host phi_species supports build_step_context and direct stepping; "
            "run_case output/checkpoint writers do not support global sharded arrays"
        )

    initial_state = initial_state() if callable(initial_state) else initial_state
    runtime_context = (
        runtime_context_for_request(request, static_model)
        if runtime_context is None
        else runtime_context
    )
    jax_context = runtime_context.jax_context
    output_distribution = resolve_output_distribution(request)
    prepared = build_step_context(
        request,
        static_model=static_model,
        initial_state=initial_state,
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
    event_stream = (
        JsonEventStream(request.paths.output_dir / "events.json")
        if jax_context.primary_writer
        else None
    )

    def step_callback(step_result):
        output_manifest.extend(
            write_step_outputs(
                request,
                step_result.state,
                primary_writer=jax_context.primary_writer,
            )
        )

    try:
        output_manifest.extend(
            write_initial_outputs(
                request,
                runtime_initial_state,
                primary_writer=jax_context.primary_writer,
            )
        )
        state_transfer = [runtime_initial_state]
        initial_summary = DynamicState(
            time=runtime_initial_state.time,
            step=runtime_initial_state.step,
            distribution=None,
        )
        runtime_initial_state = None
        run_result = run_steps(
            plan,
            state_transfer.pop,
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
    all_finite = bool(state_all_finite(output_run_result.state))
    is_multi_device = request.sharding == "phi_species"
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
            ("restart_storage", restart_storage_mode(request)),
            ("collision_logarithm_policy", "fixed_initial"),
            ("params", str(request.paths.params)),
            ("audit_tolerance", 1.0e-10),
            ("all_finite", all_finite),
            ("sharding_process_count", 1),
            ("sharding_axis", "none"),
            ("sharding_materialization", "none"),
            ("output_materialization", "global"),
            (
                "runtime_storage",
                "device_sharded" if is_multi_device else "global_primary_materialized",
            ),
            (
                "distribution_storage",
                "phi_species_sharded" if is_multi_device else "global",
            ),
            ("memory_mode", plan.memory_mode),
            (
                "endpoint_rhs_cache",
                getattr(
                    plan.stepper,
                    "cache_endpoint_rhs",
                    plan.time_stepping_scheme == "ferk4",
                ),
            ),
            ("output_distribution", output_distribution),
            ("global_distribution_gather_count", 0),
            *jax_context.metadata(),
        ),
    )
    output_manifest.extend(
        write_final_outputs(
            request,
            initial_summary,
            output_run_result,
            report,
            manifest=tuple(output_manifest),
            primary_writer=jax_context.primary_writer,
            events_streamed=True,
        )
    )
    return RunArtifacts(
        run_result=output_run_result,
        report=report,
        output_dir=request.paths.output_dir,
        output_manifest=tuple(output_manifest),
    )


def runtime_context_for_request(
    request: RunRequest, static_model: StaticModel
) -> RuntimeExecutionContext:
    """Return the JAX/device-sharding context implied by a request before allocation."""

    device_sharding = None
    is_hypre = static_model.policies.get("field", {}).get("solver") == "hypre"
    if request.sharding == "phi_species":
        from genejax.timestep.bounded_runner import supports_bounded

        if not supports_bounded(static_model, request.sharding, profile=request.profile):
            raise ValueError("phi_species requires production HYPRE/BGK physics")
        from genejax.backend.jax.phi_species import PhiSpeciesSharding

        active_policies = resolve_execution_policies(request.policies, model=static_model)
        if request.rz_partitions > 1:
            from genejax.backend.jax.rz import RZSharding

            device_sharding = RZSharding.from_request(request, static_model)
        else:
            device_sharding = PhiSpeciesSharding.build(
                phi_parts=request.phi_partitions,
                species_parts=request.species_partitions,
                species_count=len(static_model.species),
                n_phi=int(static_model.mesh["n_phi"]),
                mu_parts=request.mu_partitions,
                n_mu=int(static_model.velocity_grid.mu.size),
                vp_parts=request.vp_partitions,
                n_vp=int(static_model.velocity_grid.vp.size),
                n_mesh=int(static_model.mesh["n_mesh"]),
                transport_policy=active_policies.sharding,
            )
    elif is_hypre:
        from genejax.backend.jax.phi_species import PhiSpeciesSharding

        device_sharding = PhiSpeciesSharding.single_device(
            axis_sizes={
                "phi": int(static_model.mesh["n_phi"]),
                "species": len(static_model.species),
                "mesh": int(static_model.mesh["n_mesh"]),
                "v_parallel": int(static_model.velocity_grid.vp.size),
                "mu": int(static_model.velocity_grid.mu.size),
            }
        )
    jax_context = _jax_process_context_for_request(request)
    resources = prepare_solver_resources(static_model)
    return RuntimeExecutionContext(
        jax_context=jax_context,
        sharding_parts=1,
        resources=resources,
        device_sharding=device_sharding,
    )


runtime_execution_context_for_request = runtime_context_for_request


def solve_initial_fields_for_runtime_state(
    request: RunRequest,
    static_model: StaticModel,
    state: DynamicState,
    *,
    runtime_context: RuntimeExecutionContext,
) -> DynamicState:
    """Solve initial Maxwell fields reusing the run's lowered stage bundle."""

    if static_model.policies.get("field", {}).get("solver") == "hypre":
        bundle = _get_or_build_stage_bundle(request, static_model, runtime_context)
        state = bundle.layout.place_state(state)
        bundle.set_stage_time(state.time)
        fields, _ = bundle.solve_maxwell(state.distribution, state.fields)
        return replace(state, fields=fields)
    return solve_fields_for_state(
        static_model,
        state,
        field_solver=runtime_context.resources.field_solver if runtime_context.resources else None,
    )


def _cached_collision_logarithm_direct(static_model: StaticModel, state: DynamicState):
    collision = static_model.kinetic_static_arrays.get("collision", {})
    if not collision.get("production_collision_rhs"):
        return None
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


def _jax_process_context_for_request(request: RunRequest):
    if request.distributed_backend != "jax":
        return current_jax_process_context(mode="single_host")
    return current_jax_process_context(
        mode=request.jax_mode,
        coordinator_address=request.jax_coordinator_address,
    )


def runtime_layout_for_request(
    request: RunRequest,
    *,
    mesh: dict[str, Any],
    velocity: VelocityGrid,
) -> ShardingLayout:
    """Return the single-process global axis layout implied by the run request."""

    return single_process_layout(
        {
            "phi": int(mesh["n_phi"]),
            "species": len(request.run.species),
            "mesh": int(mesh["n_mesh"]),
            "v_parallel": int(velocity.vp.size),
            "mu": int(velocity.mu.size),
        }
    )
