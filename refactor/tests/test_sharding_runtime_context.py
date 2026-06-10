from __future__ import annotations

from genejax_refactor.sharding import (
    CommunicationPlan,
    RuntimeShardContext,
    requires_reduction,
    single_process_layout,
)


def test_runtime_shard_context_binds_layout_and_communication_plan() -> None:
    layout = single_process_layout({"phi": 4})
    communication = CommunicationPlan((requires_reduction("phi"),))
    context = RuntimeShardContext(layout=layout, communication_plan=communication)

    assert context.layout is layout
    assert context.communication_plan is communication
    assert context.process_index == 0
    assert context.process_count == 1
