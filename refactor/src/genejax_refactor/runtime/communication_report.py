"""Runtime communication audit records."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from genejax_refactor.backend.adapter import CommunicationAdapterResult
from genejax_refactor.backend.types import LoweredCommunicationAction
from genejax_refactor.sharding import AppliedCommunicationContext


@dataclass(frozen=True)
class CommunicationActionReport:
    """JSON-friendly summary of one communication action/result."""

    kind: str
    axis: str
    payload: tuple[tuple[str, Any], ...] = ()
    output_storage: str | None = None
    output_shape: Any | None = None
    metadata: tuple[tuple[str, Any], ...] = ()


@dataclass(frozen=True)
class AppliedCommunicationReport:
    """JSON-friendly summary of stage-visible applied communication."""

    halo_rank_count: int = 0
    halo_shapes: tuple[tuple[int, Any], ...] = ()
    reductions: tuple[tuple[str, Any], ...] = ()
    field_solver_input_shape: Any | None = None
    field_solver_input_storage: str | None = None
    broadcast_rank_count: int = 0
    broadcast_shapes: tuple[tuple[int, Any], ...] = ()


@dataclass(frozen=True)
class StageCommunicationReport:
    """Communication audit record for one RK stage."""

    stage_index: int
    required_actions: tuple[CommunicationActionReport, ...]
    executed_actions: tuple[CommunicationActionReport, ...]
    applied: AppliedCommunicationReport


def build_stage_communication_report(
    stage_index: int,
    *,
    required_actions: Iterable[LoweredCommunicationAction],
    results: Iterable[CommunicationAdapterResult],
    applied: AppliedCommunicationContext,
) -> StageCommunicationReport:
    """Build a compact communication audit record for one stage."""

    return StageCommunicationReport(
        stage_index=stage_index,
        required_actions=tuple(_action_report(action) for action in required_actions),
        executed_actions=tuple(_result_report(result) for result in results),
        applied=_applied_report(applied),
    )


def _action_report(action: LoweredCommunicationAction) -> CommunicationActionReport:
    return CommunicationActionReport(kind=action.kind, axis=action.axis, payload=action.payload)


def _result_report(result: CommunicationAdapterResult) -> CommunicationActionReport:
    report = _action_report(result.action)
    return CommunicationActionReport(
        kind=report.kind,
        axis=report.axis,
        payload=report.payload,
        output_storage=result.output_storage,
        output_shape=result.output_shape or _shape_summary(result.output),
        metadata=result.metadata,
    )


def _applied_report(applied: AppliedCommunicationContext) -> AppliedCommunicationReport:
    field_input = applied.field_solver_input
    return AppliedCommunicationReport(
        halo_rank_count=len(applied.halo_distribution_by_rank),
        halo_shapes=_ranked_shapes(applied.halo_distribution_by_rank),
        reductions=tuple((name, _shape_summary(value)) for name, value in applied.reductions),
        field_solver_input_shape=_shape_summary(field_input),
        field_solver_input_storage=_storage(field_input),
        broadcast_rank_count=len(applied.broadcast_fields_by_rank),
        broadcast_shapes=_ranked_shapes(applied.broadcast_fields_by_rank),
    )


def _ranked_shapes(items) -> tuple[tuple[int, Any], ...]:
    return tuple((rank, _shape_summary(value)) for rank, value in items)


def _shape_summary(value):
    if value is None:
        return None
    if hasattr(value, "local_shape"):
        return value.local_shape
    if hasattr(value, "global_shape"):
        return value.global_shape
    if hasattr(value, "shape"):
        return tuple(value.shape)
    return None


def _storage(value) -> str | None:
    return value.storage if hasattr(value, "storage") else None
