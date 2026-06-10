"""Sharded RK runtime proof path."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from genejax_refactor.backend import (
    apply_communication_results,
    execute_local_communication_actions,
)
from genejax_refactor.numerics.time_integration import CLASSICAL_RK4_STEPPER, ExplicitRungeKutta
from genejax_refactor.runtime.communication_report import (
    StageCommunicationReport,
    build_stage_communication_report,
)


@dataclass(frozen=True)
class ShardedRKStageRecord:
    """One sharded RK stage communication/evaluation record."""

    stage_index: int
    communication: Any
    communication_report: StageCommunicationReport
    output: Any


@dataclass(frozen=True)
class ShardedRKStepResult:
    """Result of a sharded RK proof step."""

    state: Any
    stage_records: tuple[ShardedRKStageRecord, ...]
    stage_diagnostics: tuple[Any, ...]


def step_sharded_kinetic_field_rk(
    state,
    *,
    t0,
    dt,
    prepared_execution_builder: Callable[[Any, int, float], Sequence[object]],
    stage_evaluator: Callable[[Any, Any], Any],
    state_update: Callable[[Any, Any, float, float], Any],
    communication_runner: Callable[[Sequence[object]], Any] = execute_local_communication_actions,
    stepper: ExplicitRungeKutta = CLASSICAL_RK4_STEPPER,
) -> ShardedRKStepResult:
    """Advance one RK step while applying communication before every stage."""

    records = []

    def term(t, stage_state, args, *, stage_index: int):
        prepared = prepared_execution_builder(stage_state, stage_index, float(t))
        communication_run = communication_runner(prepared)
        required_actions = communication_run.required_actions
        communication = apply_communication_results(
            communication_run.results,
            required_actions=required_actions,
        )
        communication_report = build_stage_communication_report(
            stage_index,
            required_actions=required_actions,
            results=communication_run.results,
            applied=communication,
        )
        output = stage_evaluator(stage_state, communication)
        records.append(
            ShardedRKStageRecord(stage_index, communication, communication_report, output)
        )
        return output.full.total, output.diagnostics

    result = stepper.step(
        term,
        state,
        t0=t0,
        dt=dt,
        args=None,
        state_update=state_update,
    )
    return ShardedRKStepResult(
        state=result.state,
        stage_records=tuple(records),
        stage_diagnostics=result.stage_diagnostics,
    )
