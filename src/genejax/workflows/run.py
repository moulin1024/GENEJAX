"""Production-alignment run workflow for the solver package."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import jax

from genejax.model import StaticModel
from genejax.model.sources import PrescribedSources
from genejax.runtime import RunRetention
from genejax.runtime.types import DEFAULT_RETENTION
from genejax.workflows.execution import (
    RunArtifacts,
    execute_run,
    runtime_context_for_request,
    runtime_layout_for_request,
    solve_initial_fields_for_runtime_state,
)
from genejax.workflows.initial_state import allocate_initial_state_from_request
from genejax.workflows.request import RunRequest
from genejax.workflows.static_model import build_static_model_from_request

jax.config.update("jax_enable_x64", True)


def run_case(
    request: RunRequest,
    *,
    retention: RunRetention = DEFAULT_RETENTION,
    source_factory: Callable[[StaticModel], PrescribedSources] | None = None,
) -> RunArtifacts:
    """Run one validated solver case through the selected runtime.

    A source factory optionally binds prescribed verification data to the loaded
    geometry. Supply the same factory when restarting a forced run. It is
    supported by the single-layout HYPRE path and does not replace stage physics.
    """

    if source_factory is not None and (request.sharding != "single" or request.field_solver != "hypre"):
        raise ValueError("prescribed sources currently require single-layout HYPRE execution")
    static_model = build_static_model_from_request(request)
    if source_factory is not None:
        static_model = replace(static_model, prescribed_sources=source_factory(static_model))
    runtime_context = runtime_context_for_request(request, static_model)
    initial_state = allocate_initial_state_from_request(
        request,
        static_model,
        layout_builder=runtime_layout_for_request,
        process_context=runtime_context.process_context,
        device_sharding=runtime_context.device_sharding,
    )
    if source_factory is not None and not request.run.time_loop.start_from_checkpoint:
        initial_state = replace(
            initial_state,
            distribution=static_model.prescribed_sources.initial_distribution(),
        )
    initial_state = solve_initial_fields_for_runtime_state(
        request,
        static_model,
        initial_state,
        runtime_context=runtime_context,
    )
    # Transfer the state lazily so this frame does not pin its GPU buffers.
    state_transfer = [initial_state]
    del initial_state
    return execute_run(
        request,
        static_model=static_model,
        initial_state=state_transfer.pop,
        runtime_context=runtime_context,
        retention=retention,
    )
