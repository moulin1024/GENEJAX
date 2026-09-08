"""Runtime lifecycle contracts."""

from genejax.runtime.communication_report import (
    AppliedCommunicationReport,
    CommunicationActionReport,
    StageCommunicationReport,
    build_stage_communication_report,
)
from genejax.runtime.events import RuntimeEvent, runtime_event, runtime_event_to_jsonable
from genejax.runtime.execution import PreparedExecution, prepare_execution
from genejax.runtime.loop import run_steps
from genejax.runtime.observers import (
    EventCounter,
    EventRecorder,
    EventSummary,
    ObserverSet,
    RuntimeObserver,
)
from genejax.runtime.prepare import prepare_runtime_plan
from genejax.runtime.report import RuntimeReport, build_runtime_report
from genejax.runtime.sharded_step import (
    ShardedRKStageRecord,
    ShardedRKStepResult,
    step_sharded_kinetic_field_rk,
)
from genejax.runtime.step import run_one_step
from genejax.runtime.types import (
    RunRetention,
    RuntimePlan,
    RuntimeRunResult,
    RuntimeStepResult,
)

__all__ = [
    "EventCounter",
    "EventRecorder",
    "EventSummary",
    "ObserverSet",
    "AppliedCommunicationReport",
    "CommunicationActionReport",
    "PreparedExecution",
    "PreparedRun",
    "prepare_run",
    "RuntimeEvent",
    "RuntimeObserver",
    "RuntimePlan",
    "RunRetention",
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

from genejax.runtime.prepared_run import PreparedRun, prepare_run
