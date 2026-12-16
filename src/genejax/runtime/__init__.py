"""Runtime lifecycle contracts."""

from genejax.runtime.events import RuntimeEvent, runtime_event, runtime_event_to_jsonable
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
    "PreparedRun",
    "prepare_run",
    "RuntimeEvent",
    "RuntimeObserver",
    "RuntimePlan",
    "RunRetention",
    "RuntimeReport",
    "RuntimeRunResult",
    "RuntimeStepResult",
    "build_runtime_report",
    "prepare_runtime_plan",
    "run_one_step",
    "run_steps",
    "runtime_event",
    "runtime_event_to_jsonable",
]

from genejax.runtime.prepared_run import PreparedRun, prepare_run
