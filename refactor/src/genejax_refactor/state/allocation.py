"""State allocation skeletons for sharded runtime tests."""

from __future__ import annotations

from dataclasses import dataclass

from genejax_refactor.sharding import (
    ArrayStorage,
    LocalArrayView,
    ShardingLayout,
    make_local_array_view,
)
from genejax_refactor.state.types import DynamicState, FieldState, StateAxes


@dataclass(frozen=True)
class ShapeOnlyArray:
    """Fake array payload that carries shape metadata only."""

    shape: tuple[int, ...]


@dataclass(frozen=True)
class StateAllocationSpec:
    """Describe fake dynamic-state allocation from a layout."""

    axes: StateAxes = StateAxes()
    distribution_storage: ArrayStorage = "local"
    field_storage: ArrayStorage = "global"
    field_names: tuple[str, ...] = ("phi", "apar", "bpar", "epar")


def allocate_dynamic_state(
    layout: ShardingLayout,
    *,
    time: float = 0.0,
    step: int = 0,
    spec: StateAllocationSpec | None = None,
) -> DynamicState:
    """Allocate a fake dynamic state with sharding-aware array views."""

    spec = StateAllocationSpec() if spec is None else spec
    distribution = _allocate_view(
        "distribution",
        spec.axes.distribution,
        layout,
        storage=spec.distribution_storage,
    )
    fields = {
        name: _allocate_view(name, spec.axes.fields, layout, storage=spec.field_storage)
        for name in spec.field_names
    }
    return DynamicState(
        time=time,
        step=step,
        distribution=distribution,
        fields=FieldState(**fields),
        axes=spec.axes,
        sharding_layout=layout,
    )


def _allocate_view(
    name: str,
    axis_names: tuple[str, ...],
    layout: ShardingLayout,
    *,
    storage: ArrayStorage,
) -> LocalArrayView:
    shape = _shape_for(axis_names, layout, storage)
    return make_local_array_view(
        name,
        ShapeOnlyArray(shape),
        axis_names,
        layout,
        storage=storage,
    )


def _shape_for(
    axis_names: tuple[str, ...],
    layout: ShardingLayout,
    storage: ArrayStorage,
) -> tuple[int, ...]:
    if storage == "global":
        return layout.global_shape(axis_names)
    if storage == "local":
        return layout.local_shape(axis_names)
    return ()
