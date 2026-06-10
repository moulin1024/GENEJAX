"""Runtime lifecycle contracts."""

from genejax_refactor.runtime.communication_report import (
    AppliedCommunicationReport,
    CommunicationActionReport,
    StageCommunicationReport,
    build_stage_communication_report,
)
from genejax_refactor.runtime.events import RuntimeEvent, runtime_event, runtime_event_to_jsonable
from genejax_refactor.runtime.execution import PreparedExecution, prepare_execution
from genejax_refactor.runtime.loop import run_steps
from genejax_refactor.runtime.observers import (
    EventCounter,
    EventRecorder,
    EventSummary,
    ObserverSet,
    RuntimeObserver,
)
from genejax_refactor.runtime.prepare import prepare_runtime_plan
from genejax_refactor.runtime.report import RuntimeReport, build_runtime_report
from genejax_refactor.runtime.sharded_step import (
    ShardedRKStageRecord,
    ShardedRKStepResult,
    step_sharded_kinetic_field_rk,
)
from genejax_refactor.runtime.step import run_one_step
from genejax_refactor.runtime.types import RuntimePlan, RuntimeRunResult, RuntimeStepResult

__all__ = [
    "EventCounter",
    "EventRecorder",
    "EventSummary",
    "ObserverSet",
    "AppliedCommunicationReport",
    "CommunicationActionReport",
    "PreparedExecution",
    "RuntimeEvent",
    "RuntimeObserver",
    "RuntimePlan",
    "RuntimeReport",
    "RuntimeRunResult",
    "RuntimeStepResult",
    "ShardedRKStageRecord",
    "ShardedRKStepResult",
    "StageCommunicationReport",
    "build_runtime_report",
    "build_stage_communication_report",
    "prepare_runtime_plan",
    "prepare_execution",
    "run_one_step",
    "run_steps",
    "runtime_event",
    "runtime_event_to_jsonable",
    "step_sharded_kinetic_field_rk",
]
