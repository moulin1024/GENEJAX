"""Field-equation adapter records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

FieldEquationKind = Literal["quasineutrality", "ampere", "ohm"]


@dataclass(frozen=True)
class FieldEquationRequest:
    """Matrix-free field-equation request consumed by a solver policy."""

    equation: FieldEquationKind
    coeffs: object
    rhs: object
    diag: object
    level_operators: tuple[dict[str, object], ...]


@dataclass(frozen=True)
class FieldEquationStaticCaches:
    """Equation-specific static levels derived from mesh and equilibrium fields."""

    quasineutrality: dict[str, object]
    ampere: dict[str, object]
    ohm: dict[str, object]

