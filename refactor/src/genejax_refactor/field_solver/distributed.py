"""Distributed field-solver interface contracts."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

import jax.numpy as jnp

from genejax_refactor.field_solver.inputs import (
    MaxwellFieldInputs,
    OhmInputs,
    build_maxwell_field_inputs,
)
from genejax_refactor.field_solver.ohm import build_ohm_inputs_from_distribution

FieldSolveDistributionMode = Literal["owner_broadcast", "source_reduce", "distributed_solver"]


@dataclass(frozen=True)
class DistributedFieldSolverInputs:
    """Field-solver inputs after distributed source communication."""

    mode: FieldSolveDistributionMode
    maxwell: MaxwellFieldInputs
    ohm: OhmInputs | None = None
    axis: str | None = None
    source_storage: str = "global"


@dataclass(frozen=True)
class DistributedFieldSolveResult:
    """Field-solver result with ownership metadata."""

    fields: Any
    diagnostics: Any | None = None
    owner_process: int = 0
    field_storage: str = "global"


def owner_broadcast_field_inputs(
    maxwell: MaxwellFieldInputs,
    *,
    ohm: OhmInputs | None = None,
    axis: str | None = None,
) -> DistributedFieldSolverInputs:
    """Wrap owner/global field inputs in the distributed field-solver contract."""

    return DistributedFieldSolverInputs(
        mode="owner_broadcast",
        maxwell=maxwell,
        ohm=ohm,
        axis=axis,
        source_storage="global",
    )


def source_reduce_field_inputs(
    maxwell: MaxwellFieldInputs,
    *,
    ohm: OhmInputs | None = None,
    axis: str | None = None,
) -> DistributedFieldSolverInputs:
    """Wrap reduced field source inputs before an owner/global solve."""

    return DistributedFieldSolverInputs(
        mode="source_reduce",
        maxwell=maxwell,
        ohm=ohm,
        axis=axis,
        source_storage="reduced",
    )


def compute_local_maxwell_source(distribution_shard, static_arrays) -> MaxwellFieldInputs:
    """Compute the Maxwell source contribution visible to one local shard."""

    return build_maxwell_field_inputs(distribution_shard, static_arrays)


def reduce_maxwell_sources(
    local_source: MaxwellFieldInputs,
    reducer: Callable[[Any], Any] | None = None,
) -> MaxwellFieldInputs:
    """Reduce local Maxwell source buffers through a backend-provided reducer."""

    reducer = _identity if reducer is None else reducer
    return MaxwellFieldInputs(
        co_qn=reducer(local_source.co_qn),
        b_qn=reducer(local_source.b_qn),
        b_amps_law=reducer(local_source.b_amps_law),
        b_bpar=reducer(local_source.b_bpar),
    )


def compute_local_ohm_source(distribution_shard, pre_dynamic_shard, static_arrays) -> OhmInputs:
    """Compute the Ohm source contribution visible to one local shard."""

    return build_ohm_inputs_from_distribution(distribution_shard, pre_dynamic_shard, static_arrays)


def slice_field_source_arrays_for_layout(static_arrays, layout, *, axis: str):
    """Return field-source arrays consistent with one local distribution shard."""

    axis = _normalize_axis(axis)
    partition = layout.axis(axis)
    start = int(partition.local_start)
    end = int(partition.local_end)
    arrays = dict(static_arrays)
    if axis == "v_parallel":
        for key in ("vp", "vp_weights"):
            if key in arrays:
                arrays[key] = _slice_1d(arrays[key], start, end)
    elif axis == "mu":
        for key in ("mu", "mu_weights"):
            if key in arrays:
                arrays[key] = _slice_1d(arrays[key], start, end)
    elif axis == "species":
        for key in (
            "charge",
            "prefac_co_qn",
            "prefac_b_amp",
            "prefac_b_bpar",
            "prefac_bps",
            "lambda_prefactors",
            "b_prefactors",
        ):
            if key in arrays:
                arrays[key] = _slice_1d(arrays[key], start, end)
    return arrays


def reduce_ohm_sources(
    local_source: OhmInputs,
    reducer: Callable[[Any], Any] | None = None,
) -> OhmInputs:
    """Reduce local Ohm source buffers through a backend-provided reducer."""

    reducer = _identity if reducer is None else reducer
    return OhmInputs(
        lambda_ohm=reducer(local_source.lambda_ohm),
        b_ohm=reducer(local_source.b_ohm),
    )


def distributed_solver_not_implemented(*_args, **_kwargs):
    """Fail explicitly for the planned distributed field solver slot."""

    raise NotImplementedError("distributed field solver is planned but not implemented")


def _identity(value):
    return value


def _slice_1d(value, start: int, end: int):
    return jnp.asarray(value)[start:end]


def _normalize_axis(axis: str) -> str:
    value = str(axis).strip().lower()
    if value in {"vp", "vparallel", "v-parallel", "v_parallel"}:
        return "v_parallel"
    if value in {"sp", "species"}:
        return "species"
    if value in {"phi", "mu"}:
        return value
    raise ValueError(f"unsupported field-source sharding axis: {axis!r}")
