"""Typed diagnostics for the math-first physics layer."""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any


@dataclass(frozen=True)
class EquationDiagnostics:
    """Diagnostics for a field-like equation solved plane by plane."""

    schema: str
    n_planes: int
    max_residual_norm: Any
    max_relative_residual: Any
    raw: Any

    def to_dict(self) -> dict[str, Any]:
        return diagnostics_to_dict(self)


@dataclass(frozen=True)
class RhsDiagnostics:
    """Diagnostics for one gyrokinetic RHS evaluation."""

    field_equations: EquationDiagnostics
    ohms_law: EquationDiagnostics
    terms: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return diagnostics_to_dict(self)


@dataclass(frozen=True)
class Rk4StageDiagnostics:
    """Diagnostics for one RK4 stage."""

    stage: int
    rhs: RhsDiagnostics

    def to_dict(self) -> dict[str, Any]:
        return {"stage": self.stage, **self.rhs.to_dict()}


@dataclass(frozen=True)
class StepDiagnostics:
    """Diagnostics for one completed time step."""

    schema: str
    dt: Any
    stages: tuple[Rk4StageDiagnostics, ...]
    final_field_equations: EquationDiagnostics
    rhs_max_abs: Any

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "dt": self.dt,
            "stages": [stage.to_dict() for stage in self.stages],
            "final_field_equations": self.final_field_equations.to_dict(),
            "rhs_max_abs": self.rhs_max_abs,
        }


def diagnostics_to_dict(value: Any) -> Any:
    """Convert typed diagnostics recursively, preserving array/scalar leaves."""

    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: diagnostics_to_dict(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, dict):
        return {key: diagnostics_to_dict(item) for key, item in value.items()}
    if isinstance(value, list):
        return [diagnostics_to_dict(item) for item in value]
    if isinstance(value, tuple):
        return tuple(diagnostics_to_dict(item) for item in value)
    return value
