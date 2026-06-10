"""Stage-level field solve records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from genejax_refactor.field_solver.placement import FieldSolverPlacement


@dataclass(frozen=True)
class EquationSolveDiagnostics:
    """Per-plane diagnostics for one field equation."""

    max_residual_norm: Any
    max_relative_residual: Any
    iterations: Any


@dataclass(frozen=True)
class FieldSolveDiagnostics:
    """Diagnostics for the field solve part of one stage."""

    quasineutrality: EquationSolveDiagnostics
    ampere: EquationSolveDiagnostics
    ohm: EquationSolveDiagnostics | None = None
    placement: FieldSolverPlacement = field(default_factory=FieldSolverPlacement)


@dataclass(frozen=True)
class FieldInitialGuess:
    """Optional initial guesses for stage-level solves."""

    phi: Any | None = None
    apar: Any | None = None
    epar: Any | None = None


@dataclass(frozen=True)
class FieldSolveOutputs:
    """Field values produced by stage-level field solve orchestration."""

    phi: Any
    apar: Any
    bpar: Any
    epar: Any | None
    diagnostics: FieldSolveDiagnostics
