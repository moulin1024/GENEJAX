"""Lower runtime records into backend-facing records."""

from __future__ import annotations

from typing import Any

from genejax_refactor.backend.types import (
    BackendCapabilities,
    BackendKind,
    LoweredArray,
    LoweredRuntimePlan,
    LoweredState,
)
from genejax_refactor.sharding import ArrayStorage, LocalArrayView, ShardingLayout
from genejax_refactor.state import DynamicState


def lower_array_view(view: LocalArrayView) -> LoweredArray:
    """Lower a semantic array view to a backend-facing array record."""

    return LoweredArray(
        name=view.name,
        storage=view.storage,
        axis_names=view.spec.axis_names,
        global_shape=view.spec.global_shape,
        local_shape=view.spec.local_shape,
        payload=view.array,
        layout=view.layout,
    )


def lower_dynamic_state(state: DynamicState) -> LoweredState:
    """Lower a dynamic state into backend-facing array records."""

    layout = state.sharding_layout
    return LoweredState(
        distribution=_lower_value(
            "distribution",
            state.distribution,
            state.axes.distribution,
            layout,
            storage=state.axes.storage,
        ),
        fields=tuple(_lower_field(name, value, state) for name, value in _field_items(state)),
        layout=layout,
    )


def lower_runtime_plan(
    plan: Any,
    *,
    backend: BackendKind = "fake",
    capabilities: BackendCapabilities | None = None,
) -> LoweredRuntimePlan:
    """Lower a prepared runtime plan into backend-facing metadata."""

    capabilities = BackendCapabilities(kind=backend) if capabilities is None else capabilities
    return LoweredRuntimePlan(
        backend=backend,
        capabilities=capabilities,
        layout=plan.sharding_layout,
        metadata=plan.metadata,
    )


def _lower_field(
    name: str,
    value: Any,
    state: DynamicState,
) -> tuple[str, LoweredArray]:
    return (
        name,
        _lower_value(
            name,
            value,
            state.axes.fields,
            state.sharding_layout,
            storage="global",
        ),
    )


def _lower_value(
    name: str,
    value: Any,
    axis_names: tuple[str, ...],
    layout: ShardingLayout | None,
    *,
    storage: ArrayStorage,
) -> LoweredArray:
    if isinstance(value, LocalArrayView):
        return lower_array_view(value)
    if layout is None:
        return LoweredArray(name, storage, axis_names, (), (), value)
    return LoweredArray(
        name=name,
        storage=storage,
        axis_names=axis_names,
        global_shape=layout.global_shape(axis_names),
        local_shape=layout.local_shape(axis_names),
        payload=value,
        layout=layout,
    )


def _field_items(state: DynamicState) -> tuple[tuple[str, Any], ...]:
    fields = state.fields
    return tuple(
        (name, value)
        for name, value in (
            ("phi", fields.phi),
            ("apar", fields.apar),
            ("bpar", fields.bpar),
            ("epar", fields.epar),
        )
        if value is not None
    )
