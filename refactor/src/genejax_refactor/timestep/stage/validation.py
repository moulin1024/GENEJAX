"""Validate data ownership at the kinetic-field stage boundary."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from genejax_refactor.field_solver import (
    FieldSolverPlacement,
    validate_field_solver_stage_boundary,
)
from genejax_refactor.sharding import LocalArrayView, ShardingLayout
from genejax_refactor.timestep.stage.types import KineticFieldStageInputs

DEFAULT_DISTRIBUTION_AXES = ("phi", "species", "mesh", "v_parallel", "mu")
DEFAULT_FIELD_AXES = ("phi", "mesh")


def validate_kinetic_field_stage_inputs(
    inputs: KineticFieldStageInputs,
    *,
    distribution_axes: tuple[str, ...] = DEFAULT_DISTRIBUTION_AXES,
    field_axes: tuple[str, ...] = DEFAULT_FIELD_AXES,
) -> None:
    """Validate sharding-aware stage input ownership."""

    layout = _stage_layout(inputs)
    _validate_view(inputs.distribution, layout, distribution_axes, "distribution")
    for group_name, fields in (
        ("static", inputs.static_inputs.fields),
        ("collision", inputs.collision_inputs.fields),
        ("induction", inputs.induction_inputs.fields),
    ):
        _validate_field_views(fields, layout, field_axes, group_name)
    placement = inputs.field_solver_placement or FieldSolverPlacement()
    validate_field_solver_stage_boundary(placement, layout, inputs.communication_plan)


def _stage_layout(inputs: KineticFieldStageInputs) -> ShardingLayout | None:
    if inputs.shard_context is not None:
        if inputs.sharding_layout is not None and inputs.sharding_layout != inputs.shard_context.layout:
            raise ValueError("stage input sharding layout conflicts with shard context")
        return inputs.shard_context.layout
    return inputs.sharding_layout


def _validate_field_views(
    fields: Mapping[str, Any],
    layout: ShardingLayout | None,
    axis_names: tuple[str, ...],
    group_name: str,
) -> None:
    for name, value in fields.items():
        _validate_view(value, layout, axis_names, f"{group_name}.{name}")


def _validate_view(
    value: Any,
    layout: ShardingLayout | None,
    axis_names: tuple[str, ...],
    name: str,
) -> None:
    if not isinstance(value, LocalArrayView):
        return
    if value.spec.axis_names != axis_names:
        raise ValueError(f"{name} axes do not match stage contract")
    if layout is not None and value.layout != layout:
        raise ValueError(f"{name} layout does not match stage layout")
