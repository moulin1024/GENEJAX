"""Runtime plan and result records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from genejax.model import StaticModel
from genejax.runtime.events import RuntimeEvent
from genejax.runtime.observers import EventSummary
from genejax.runtime.resources import ExecutionSpec, SolverResources
from genejax.sharding import ProcessInfo, RuntimeShardContext, ShardingLayout, ShardingSpec
from genejax.state import DynamicState


@dataclass(frozen=True)
class RuntimePlan:
    """Runtime-level plan for one shared execution path."""

    static_model: StaticModel
    dt: float
    cached_collision_logarithm: Any | None = None
    sharding_spec: ShardingSpec | None = None
    process_info: ProcessInfo = field(default_factory=ProcessInfo)
    sharding_layout: ShardingLayout | None = None
    shard_context: RuntimeShardContext | None = None
    resources: SolverResources | None = None
    execution: ExecutionSpec = field(default_factory=ExecutionSpec)
    stepper: Any | None = None
    metadata: tuple[tuple[str, Any], ...] = ()
    time_stepping_scheme: str = "rk4"
    memory_mode: str = "bounded"
    cache_endpoint_rhs: bool = False
    device_sharding: Any | None = None


@dataclass(frozen=True)
class RuntimeStepResult:
    """Result of one runtime step."""

    state: DynamicState
    diagnostics: Any | None = None
    events: tuple[RuntimeEvent, ...] = ()


@dataclass(frozen=True)
class RunRetention:
    """Opt-in history; production keeps only the final state and summaries."""

    step_results: bool = False
    events: bool = False


DEFAULT_RETENTION = RunRetention()


@dataclass(frozen=True)
class RuntimeRunResult:
    """Result of one runtime loop."""

    state: DynamicState
    step_results: tuple[RuntimeStepResult, ...] = ()
    events: tuple[RuntimeEvent, ...] = ()

    completed_steps: int | None = None
    event_summary: EventSummary | None = None
