"""Prepare fake backend execution from runtime contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from genejax_refactor.backend import (
    BackendCapabilities,
    ExecutableStage,
    build_executable_stage,
    lower_communication_plan,
    lower_dynamic_state,
    lower_runtime_plan,
)
from genejax_refactor.backend.types import BackendKind
from genejax_refactor.model import StageContext
from genejax_refactor.runtime.prepare import prepare_runtime_plan
from genejax_refactor.runtime.types import RuntimePlan
from genejax_refactor.sharding import CommunicationPlan, ProcessInfo
from genejax_refactor.state import DynamicState, allocate_dynamic_state
from genejax_refactor.timestep.stage import validate_kinetic_field_stage_inputs
from genejax_refactor.timestep.stage_inputs import (
    StageInputOverlays,
    build_kinetic_field_stage_inputs,
)


@dataclass(frozen=True)
class PreparedExecution:
    """Prepared fake backend execution boundary."""

    plan: RuntimePlan
    state: DynamicState
    stage_inputs: object
    executable: ExecutableStage


def prepare_execution(
    plan: RuntimePlan,
    axis_sizes: Mapping[str, int],
    *,
    state: DynamicState | None = None,
    process_info: ProcessInfo | None = None,
    communication_plan: CommunicationPlan | None = None,
    overlays: StageInputOverlays | None = None,
    backend: BackendKind = "fake",
    capabilities: BackendCapabilities | None = None,
    stage_name: str = "kinetic_field_stage",
    execute_fake_communication: bool = False,
) -> PreparedExecution:
    """Prepare a validated stage and fake backend executable."""

    prepared_plan = prepare_runtime_plan(
        plan,
        axis_sizes,
        process_info=process_info,
        communication_plan=communication_plan,
    )
    state = allocate_dynamic_state(prepared_plan.sharding_layout) if state is None else state
    context = StageContext(
        static_model=prepared_plan.static_model,
        state=state,
        stage_time=state.time,
        stage_index=1,
        shard_context=prepared_plan.shard_context,
    )
    stage_inputs = build_kinetic_field_stage_inputs(context, overlays=overlays)
    validate_kinetic_field_stage_inputs(stage_inputs)
    lowered_plan = lower_runtime_plan(
        prepared_plan,
        backend=backend,
        capabilities=capabilities,
    )
    executable = build_executable_stage(
        stage_name,
        lowered_plan,
        lower_dynamic_state(state),
        lower_communication_plan(stage_inputs.communication_plan),
        validated=True,
        execute_fake_communication=execute_fake_communication,
    )
    return PreparedExecution(
        plan=prepared_plan,
        state=state,
        stage_inputs=stage_inputs,
        executable=executable,
    )
