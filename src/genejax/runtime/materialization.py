"""Local sharded state materialization helpers."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from genejax.sharding import (
    AxisShardingSpec,
    ProcessInfo,
    ShardingLayout,
    ShardingSpec,
    resolve_sharding_layout,
)
from genejax.state import DynamicState

SUPPORTED_STATE_SHARDING_AXES = ("phi", "species", "v_parallel", "mu")

_DISTRIBUTION_AXIS_INDEX = {
    "phi": 0,
    "species": 1,
    "v_parallel": 3,
    "mu": 4,
}


@dataclass(frozen=True)
class ProcessLocalRuntimeContext:
    """Process-local view of one distributed single-axis runtime."""

    axis: str
    process_index: int
    process_count: int
    local_layout: ShardingLayout
    primary_writer: bool
    materialization_mode: str = "process_local_no_distribution_gather"

    @property
    def process_local_slice(self) -> tuple[int, int]:
        partition = self.local_layout.axis(self.axis)
        return partition.local_start, partition.local_end

    def metadata(self) -> tuple[tuple[str, Any], ...]:
        start, end = self.process_local_slice
        return (
            ("runtime_storage", "process_local"),
            ("process_local_axis", self.axis),
            ("process_local_slice", (start, end)),
            ("process_local_process_index", self.process_index),
            ("process_local_process_count", self.process_count),
            ("process_local_materialization", self.materialization_mode),
        )


@dataclass(frozen=True)
class ProcessLocalStageDiagnostics:
    """Communication counters for process-local stage evaluation."""

    full_distribution_gather_count: int = 0
    field_source_reduce_count: int = 0
    field_broadcast_count: int = 0
    halo_exchange_count: int = 0
    velocity_halo_exchange_count: int = 0
    local_rhs_term_count: int = 0
    unsupported_global_term_count: int = 0

    def metadata(self) -> tuple[tuple[str, Any], ...]:
        return (
            ("full_distribution_gather_count", self.full_distribution_gather_count),
            ("field_source_reduce_count", self.field_source_reduce_count),
            ("field_broadcast_count", self.field_broadcast_count),
            ("halo_exchange_count", self.halo_exchange_count),
            ("velocity_halo_exchange_count", self.velocity_halo_exchange_count),
            ("local_rhs_term_count", self.local_rhs_term_count),
            ("unsupported_global_term_count", self.unsupported_global_term_count),
        )


def process_local_stage_diagnostics(
    *,
    process_count: int,
    field_solve_distribution: str,
) -> ProcessLocalStageDiagnostics:
    """Return process-local communication counters for one runtime stage.

    The workflow layer decides which runtime branch is active; the meaning of
    process-local communication counters belongs to the runtime materialization
    contract.
    """

    source_reduce = field_solve_distribution == "source_reduce"
    return ProcessLocalStageDiagnostics(
        full_distribution_gather_count=0 if source_reduce else (0 if int(process_count) == 1 else 1),
        field_source_reduce_count=1 if source_reduce else 0,
        field_broadcast_count=1,
        halo_exchange_count=0,
        velocity_halo_exchange_count=0,
        local_rhs_term_count=1 if source_reduce or int(process_count) == 1 else 0,
        unsupported_global_term_count=0,
    )


def assert_process_local_distribution(
    state: DynamicState,
    *,
    context: ProcessLocalRuntimeContext,
) -> None:
    """Raise if ``state.distribution`` is not shaped like the current process shard."""

    shape = getattr(state.distribution, "shape", None)
    if shape is None:
        raise ValueError("process-local distribution must expose a shape")
    expected = context.local_layout.local_shape(state.axes.distribution)
    if tuple(shape) != tuple(expected):
        raise ValueError(
            "process-local distribution shape mismatch: "
            f"expected {tuple(expected)} for process {context.process_index}, got {tuple(shape)}"
        )


def phi_sharding_spec(*, parts: int = 2) -> ShardingSpec:
    """Return the v1 local phi-axis sharding request."""

    return axis_sharding_spec("phi", parts=parts)


def axis_sharding_spec(axis: str, *, parts: int = 2) -> ShardingSpec:
    """Return the v1 local single-axis sharding request."""

    axis = _normalize_axis(axis)
    return ShardingSpec((AxisShardingSpec(axis, parts=parts),))


def local_phi_rank_layouts(
    axis_sizes: dict[str, int],
    *,
    parts: int = 2,
) -> tuple[ShardingLayout, ...]:
    """Resolve all local logical-rank layouts for phi sharding."""

    return local_rank_layouts(axis_sizes, axis="phi", parts=parts)


def local_rank_layouts(
    axis_sizes: dict[str, int],
    *,
    axis: str,
    parts: int = 2,
) -> tuple[ShardingLayout, ...]:
    """Resolve all local logical-rank layouts for one sharded axis."""

    spec = axis_sharding_spec(axis, parts=parts)
    return tuple(
        resolve_sharding_layout(spec, axis_sizes, ProcessInfo(rank, parts))
        for rank in range(parts)
    )


def process_local_context(
    axis_sizes: dict[str, int],
    *,
    axis: str,
    process_index: int,
    process_count: int,
    primary_writer: bool,
    materialization_mode: str = "process_local_no_distribution_gather",
) -> ProcessLocalRuntimeContext:
    """Build the process-local runtime context for one JAX process."""

    axis = _normalize_axis(axis)
    if process_count > axis_sizes[axis]:
        raise ValueError(f"{axis} sharding requires at least one owned entry per process")
    layouts = local_rank_layouts(axis_sizes, axis=axis, parts=process_count)
    local_layout = layouts[int(process_index)]
    return ProcessLocalRuntimeContext(
        axis=axis,
        process_index=int(process_index),
        process_count=int(process_count),
        local_layout=_with_process_local_metadata(local_layout, axis=axis),
        primary_writer=bool(primary_writer),
        materialization_mode=materialization_mode,
    )


def split_state_by_phi(
    state: DynamicState,
    layouts: tuple[ShardingLayout, ...],
) -> tuple[DynamicState, ...]:
    """Split a global state into local rank states along the phi axis."""

    return split_state_by_axis(state, layouts, axis="phi")


def split_state_by_axis(
    state: DynamicState,
    layouts: tuple[ShardingLayout, ...],
    *,
    axis: str,
) -> tuple[DynamicState, ...]:
    """Split a global state into local rank states along one distribution axis."""

    axis = _normalize_axis(axis)
    axis_index = _distribution_axis_index(axis)
    distribution = np.asarray(state.distribution)
    rank_states = []
    for layout in layouts:
        partition = layout.axis(axis)
        rank_states.append(
            replace(
                state,
                distribution=_slice_distribution(
                    distribution,
                    axis_index=axis_index,
                    start=partition.local_start,
                    end=partition.local_end,
                ),
                sharding_layout=layout,
            )
        )
    return tuple(rank_states)


def local_state_for_process(
    state: DynamicState,
    *,
    axis: str,
    context: ProcessLocalRuntimeContext,
) -> DynamicState:
    """Return the shard owned by the current process."""

    if _normalize_axis(axis) != context.axis:
        raise ValueError("axis must match the process-local context")
    distribution = np.asarray(state.distribution)
    partition = context.local_layout.axis(context.axis)
    return replace(
        state,
        distribution=_slice_distribution(
            distribution,
            axis_index=_distribution_axis_index(context.axis),
            start=partition.local_start,
            end=partition.local_end,
        ),
        sharding_layout=context.local_layout,
    )


def gather_state_from_phi(
    rank_states: tuple[DynamicState, ...],
    *,
    fields: Any | None = None,
) -> DynamicState:
    """Gather local phi-rank states back into one global output state."""

    return gather_state_from_axis(rank_states, axis="phi", fields=fields)


def gather_state_from_axis(
    rank_states: tuple[DynamicState, ...],
    *,
    axis: str,
    fields: Any | None = None,
) -> DynamicState:
    """Gather local rank states back into one global output state."""

    if not rank_states:
        raise ValueError("at least one rank state is required")
    axis = _normalize_axis(axis)
    axis_index = _distribution_axis_index(axis)
    ordered = tuple(sorted(rank_states, key=lambda item: item.sharding_layout.process_index))
    distribution = np.concatenate([np.asarray(item.distribution) for item in ordered], axis=axis_index)
    layout = primary_axis_layout(ordered[0].sharding_layout, axis=axis)
    return replace(
        ordered[0],
        distribution=distribution,
        fields=ordered[0].fields if fields is None else fields,
        sharding_layout=layout,
    )


def materialize_global_state_from_process_outputs(
    local_state: DynamicState,
    *,
    axis: str,
    context: ProcessLocalRuntimeContext,
    global_distribution: Any | None = None,
    fields: Any | None = None,
) -> DynamicState:
    """Materialize a process-local state into a global primary-output state."""

    axis = _normalize_axis(axis)
    if axis != context.axis:
        raise ValueError("axis must match the process-local context")
    if global_distribution is None:
        if context.process_count != 1:
            raise ValueError("global_distribution is required when process_count > 1")
        global_distribution = local_state.distribution
    layout = primary_axis_layout(context.local_layout, axis=axis)
    return replace(
        local_state,
        distribution=global_distribution,
        fields=local_state.fields if fields is None else fields,
        sharding_layout=layout,
    )


def halo_visible_distribution_for_axis(
    state: DynamicState,
    *,
    axis: str,
    width: int,
    global_distribution: Any | None = None,
):
    """Return the halo-visible distribution slice for one process-local state."""

    axis = _normalize_axis(axis)
    if width < 0:
        raise ValueError("halo width must be non-negative")
    if state.sharding_layout is None:
        raise ValueError("halo-visible distribution requires a sharding layout")
    partition = state.sharding_layout.axis(axis)
    source = np.asarray(state.distribution if global_distribution is None else global_distribution)
    if global_distribution is None and state.sharding_layout.process_count != 1:
        raise ValueError("global_distribution is required for multi-process halo views")
    return _slice_distribution(
        source,
        axis_index=_distribution_axis_index(axis),
        start=partition.halo_start,
        end=partition.halo_end,
    )


def primary_phi_layout(layout: ShardingLayout) -> ShardingLayout:
    """Return a primary-writer global layout summary for materialized outputs."""

    return primary_axis_layout(layout, axis="phi")


def primary_axis_layout(layout: ShardingLayout, *, axis: str) -> ShardingLayout:
    """Return a primary-writer global layout summary for materialized outputs."""

    axis = _normalize_axis(axis)
    return _with_phi_metadata(
        replace(
            layout,
            axes=tuple(replace(axis, local_start=0, local_end=axis.global_size) for axis in layout.axes),
            process_index=0,
        ),
        axis=axis,
        materialized=True,
    )


def _with_phi_metadata(layout: ShardingLayout, *, axis: str, materialized: bool) -> ShardingLayout:
    return replace(
        layout,
        metadata=(
            ("mode", axis),
            ("primary_writer", layout.process_index == 0),
            ("storage", "global_primary_materialized" if materialized else "local_phi_rank"),
            ("materialization", "gather_to_primary"),
        ),
    )


def _with_process_local_metadata(layout: ShardingLayout, *, axis: str) -> ShardingLayout:
    partition = layout.axis(axis)
    return replace(
        layout,
        metadata=(
            ("mode", axis),
            ("primary_writer", layout.process_index == 0),
            ("storage", "process_local"),
            ("materialization", "process_local_no_distribution_gather"),
            ("local_start", partition.local_start),
            ("local_end", partition.local_end),
        ),
    )


def _normalize_axis(axis: str) -> str:
    value = str(axis).strip().lower()
    if value in {"vp", "vparallel", "v-parallel", "v_parallel"}:
        return "v_parallel"
    if value in {"sp", "species"}:
        return "species"
    if value not in SUPPORTED_STATE_SHARDING_AXES:
        raise ValueError(f"unsupported state sharding axis: {axis!r}")
    return value


def distribution_axis_index(axis: str) -> int:
    """Return the distribution-array dimension for a supported sharding axis."""

    return _distribution_axis_index(_normalize_axis(axis))


def _distribution_axis_index(axis: str) -> int:
    try:
        return _DISTRIBUTION_AXIS_INDEX[axis]
    except KeyError as exc:
        raise ValueError(f"axis {axis!r} is not a distribution sharding axis") from exc


def _slice_distribution(distribution, *, axis_index: int, start: int, end: int):
    slices = [slice(None)] * distribution.ndim
    slices[axis_index] = slice(start, end)
    return distribution[tuple(slices)]
