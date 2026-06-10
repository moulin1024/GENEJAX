"""Apply stage-facing communication context to timestep inputs."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from genejax_refactor.model import StageContext
from genejax_refactor.sharding import AppliedCommunicationContext


def distribution_with_halo(distribution: Any, context: StageContext, applied):
    """Return the halo-visible distribution for this rank when available."""

    if applied is None:
        return distribution
    rank = _stage_rank(context)
    for process_index, lowered in applied.halo_distribution_by_rank:
        if process_index == rank:
            return _payload(lowered)
    return distribution


def fields_with_broadcasts(
    fields: Mapping[str, Any],
    context: StageContext,
    applied: AppliedCommunicationContext | None,
) -> dict[str, Any]:
    """Overlay broadcast field payloads for this rank."""

    if applied is None:
        return dict(fields)
    rank = _stage_rank(context)
    updated = dict(fields)
    for process_index, lowered in applied.broadcast_fields_by_rank:
        if process_index == rank:
            updated[lowered.name] = _payload(lowered)
    return updated


def static_arrays_with_reductions(
    arrays: Mapping[str, Any],
    applied: AppliedCommunicationContext | None,
) -> Mapping[str, Any]:
    """Expose applied reductions through explicit static-array keys."""

    if applied is None or not applied.reductions:
        return arrays
    updated = dict(arrays)
    reductions = {name: _payload(value) for name, value in applied.reductions}
    updated["communication_reductions"] = reductions
    for name, value in reductions.items():
        updated[f"communication:{name}"] = value
    return updated


def _stage_rank(context: StageContext) -> int:
    if context.sharding_layout is None:
        return 0
    return context.sharding_layout.process_index


def _payload(value):
    return value.payload if hasattr(value, "payload") else value
