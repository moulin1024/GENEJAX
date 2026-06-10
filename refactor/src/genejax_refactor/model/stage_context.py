"""Stage context records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from genejax_refactor.model.static import StaticModel
from genejax_refactor.sharding import RuntimeShardContext, ShardingLayout
from genejax_refactor.state import DynamicState


@dataclass(frozen=True)
class StageContext:
    """Bind static model data to one dynamic state and RK stage."""

    static_model: StaticModel
    state: DynamicState
    stage_time: float
    stage_index: int
    args: Any | None = None
    sharding_layout: ShardingLayout | None = None
    shard_context: RuntimeShardContext | None = None

    def __post_init__(self) -> None:
        """Resolve and validate the layout visible to a stage."""

        layouts = tuple(
            layout
            for layout in (
                self.sharding_layout,
                None if self.shard_context is None else self.shard_context.layout,
                self.state.sharding_layout,
                self.static_model.sharding_layout,
            )
            if layout is not None
        )
        if not layouts:
            return
        first = layouts[0]
        if any(layout != first for layout in layouts[1:]):
            raise ValueError("stage context sharding layouts are inconsistent")
        object.__setattr__(self, "sharding_layout", first)
        if self.shard_context is None:
            object.__setattr__(self, "shard_context", RuntimeShardContext(layout=first))
