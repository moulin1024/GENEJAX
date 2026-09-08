"""Runtime report records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from genejax.runtime.observers import EventSummary
from genejax.runtime.types import RuntimeRunResult


@dataclass(frozen=True)
class RuntimeReport:
    """Small JSON-friendly summary of one runtime run."""

    final_step: int
    final_time: Any
    step_count: int
    event_count: int
    event_counts: tuple[tuple[str, int], ...] = ()
    sharding: tuple[tuple[str, Any], ...] = ()
    metadata: tuple[tuple[str, Any], ...] = ()


def build_runtime_report(
    run_result: RuntimeRunResult,
    *,
    event_summary: EventSummary | None = None,
    metadata: tuple[tuple[str, Any], ...] = (),
    step_count: int | None = None,
) -> RuntimeReport:
    """Build a compact report from runtime result data."""

    summary = event_summary or run_result.event_summary
    if summary is None:
        summary = _summarize_events(run_result)

    return RuntimeReport(
        final_step=run_result.state.step,
        final_time=run_result.state.time,
        step_count=(
            run_result.completed_steps if run_result.completed_steps is not None
            else len(run_result.step_results)
        ) if step_count is None else int(step_count),
        event_count=summary.total,
        event_counts=summary.counts,
        sharding=_sharding_summary(run_result),
        metadata=tuple(metadata),
    )


def _summarize_events(run_result: RuntimeRunResult) -> EventSummary:
    counts: dict[str, int] = {}
    last_step: int | None = None
    last_time: Any | None = None
    for event in run_result.events:
        counts[event.name] = counts.get(event.name, 0) + 1
        last_step = event.step
        if "time" in event.payload:
            last_time = event.payload["time"]
    return EventSummary(
        counts=tuple(counts.items()),
        total=len(run_result.events),
        last_step=last_step,
        last_time=last_time,
    )


def _sharding_summary(run_result: RuntimeRunResult) -> tuple[tuple[str, Any], ...]:
    layout = run_result.state.sharding_layout
    if layout is None:
        return ()
    return layout.summary()
