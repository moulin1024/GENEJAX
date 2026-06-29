"""Runtime plan and result records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from genejax_refactor.model import StaticModel
from genejax_refactor.runtime.events import RuntimeEvent
from genejax_refactor.sharding import ProcessInfo, RuntimeShardContext, ShardingLayout, ShardingSpec
from genejax_refactor.state import DynamicState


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
    stepper: Any | None = None
    stage_source_provider: Any | None = None
    metadata: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class RuntimeStepResult:
    """Result of one runtime step."""

    state: DynamicState
    diagnostics: Any | None = None
    events: tuple[RuntimeEvent, ...] = ()


@dataclass(frozen=True)
class RuntimeRunResult:
    """Result of one runtime loop."""

    state: DynamicState
    step_results: tuple[RuntimeStepResult, ...] = ()
    events: tuple[RuntimeEvent, ...] = ()
