"""Solver policies for stage-level field solve orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class FieldSolvePolicy:
    """Iterative field-solve policy for HYPRE stage orchestration."""

    tol: float = 1.0e-10
    atol: float = 1.0e-12
    maxiter: int = 100
    bpar_mode: Literal["source", "zero"] = "source"
