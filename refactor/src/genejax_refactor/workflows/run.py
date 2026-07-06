"""Production-alignment run workflow for the refactor package."""

from __future__ import annotations

from collections.abc import Iterable

import jax

from genejax_refactor.runtime import RuntimeObserver
from genejax_refactor.workflows.execution import (
    RunArtifacts,
    execute_run,
    runtime_context_for_request,
    runtime_layout_for_request,
    solve_initial_fields_for_runtime_state,
)
from genejax_refactor.workflows.initial_state import allocate_initial_state_from_request
from genejax_refactor.workflows.request import RunRequest
from genejax_refactor.workflows.static_model import build_static_model_from_request

jax.config.update("jax_enable_x64", True)


def run_case(request: RunRequest, *, observers: Iterable[RuntimeObserver] = ()) -> RunArtifacts:
    """Run one validated refactor case through the selected runtime."""

    static_model = build_static_model_from_request(request)
    runtime_context = runtime_context_for_request(request, static_model)
    initial_state = allocate_initial_state_from_request(
        request,
        static_model,
        layout_builder=runtime_layout_for_request,
        process_context=runtime_context.process_context,
    )
    initial_state = solve_initial_fields_for_runtime_state(
        request,
        static_model,
        initial_state,
        runtime_context=runtime_context,
    )
    return execute_run(
        request,
        static_model=static_model,
        initial_state=initial_state,
        runtime_context=runtime_context,
        observers=observers,
    )
