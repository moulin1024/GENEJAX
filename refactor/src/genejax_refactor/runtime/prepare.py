"""Prepare runtime plans before execution."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace

from genejax_refactor.runtime.types import RuntimePlan
from genejax_refactor.sharding import (
    CommunicationPlan,
    ProcessInfo,
    RuntimeShardContext,
    ShardingLayout,
    ShardingSpec,
    resolve_sharding_layout,
    single_process_layout,
)


def prepare_runtime_plan(
    plan: RuntimePlan,
    axis_sizes: Mapping[str, int],
    *,
    process_info: ProcessInfo | None = None,
    communication_plan: CommunicationPlan | None = None,
) -> RuntimePlan:
    """Resolve sharding intent into the concrete layout visible to runtime."""

    process_info = process_info or plan.process_info
    spec = _resolve_spec(plan.sharding_spec, plan.static_model.sharding_spec)
    explicit_layout = _resolve_existing_layout(
        plan.sharding_layout,
        plan.static_model.sharding_layout,
    )
    layout = _resolve_layout(spec, axis_sizes, process_info, explicit_layout)
    shard_context = RuntimeShardContext(
        layout=layout,
        communication_plan=CommunicationPlan() if communication_plan is None else communication_plan,
    )
    static_model = replace(
        plan.static_model,
        sharding_spec=spec,
        sharding_layout=layout,
    )
    return replace(
        plan,
        static_model=static_model,
        sharding_spec=spec,
        process_info=process_info,
        sharding_layout=layout,
        shard_context=shard_context,
    )


def _resolve_spec(
    plan_spec: ShardingSpec | None,
    static_spec: ShardingSpec | None,
) -> ShardingSpec | None:
    if plan_spec is not None and static_spec is not None and plan_spec != static_spec:
        raise ValueError("runtime plan and static model sharding specs are inconsistent")
    return plan_spec or static_spec


def _resolve_existing_layout(
    plan_layout: ShardingLayout | None,
    static_layout: ShardingLayout | None,
) -> ShardingLayout | None:
    if plan_layout is not None and static_layout is not None and plan_layout != static_layout:
        raise ValueError("runtime plan and static model sharding layouts are inconsistent")
    return plan_layout or static_layout


def _resolve_layout(
    spec: ShardingSpec | None,
    axis_sizes: Mapping[str, int],
    process_info: ProcessInfo,
    explicit_layout: ShardingLayout | None,
) -> ShardingLayout:
    if spec is None:
        if explicit_layout is not None:
            return explicit_layout
        if process_info.process_count != 1:
            raise ValueError("multi-process runtime requires an explicit sharding spec")
        return single_process_layout(axis_sizes)
    resolved_layout = resolve_sharding_layout(spec, axis_sizes, process_info)
    if explicit_layout is not None and explicit_layout != resolved_layout:
        raise ValueError("explicit sharding layout conflicts with resolved sharding spec")
    return resolved_layout if explicit_layout is None else explicit_layout
