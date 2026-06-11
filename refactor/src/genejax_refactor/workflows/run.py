"""Production-alignment run workflow for the refactor package."""

from __future__ import annotations

import jax

from genejax_refactor.workflows.execution import (
    RunArtifacts,
    execute_run,
    runtime_layout_for_request,
)
from genejax_refactor.workflows.field_runtime import solve_fields_for_state
from genejax_refactor.workflows.initial_state import allocate_initial_state_from_request
from genejax_refactor.workflows.request import RunRequest
from genejax_refactor.workflows.static_model import build_static_model_from_request

jax.config.update("jax_enable_x64", True)


def run_case(request: RunRequest) -> RunArtifacts:
    """Run one validated refactor case through the selected runtime."""

    static_model = build_static_model_from_request(request)
    initial_state = solve_fields_for_state(
        static_model,
        allocate_initial_state_from_request(
            request,
            static_model,
            layout_builder=runtime_layout_for_request,
        ),
    )
    return execute_run(
        request,
        static_model=static_model,
        initial_state=initial_state,
    )
