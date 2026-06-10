"""Runtime-visible sharding context."""

from __future__ import annotations

from dataclasses import dataclass

from genejax_refactor.sharding.requirements import CommunicationPlan
from genejax_refactor.sharding.types import ShardingLayout


@dataclass(frozen=True)
class RuntimeShardContext:
    """Bind one local layout to communication requirements."""

    layout: ShardingLayout
    communication_plan: CommunicationPlan = CommunicationPlan()

    @property
    def process_index(self) -> int:
        """Local process index."""

        return self.layout.process_index

    @property
    def process_count(self) -> int:
        """Total number of processes in this layout."""

        return self.layout.process_count
