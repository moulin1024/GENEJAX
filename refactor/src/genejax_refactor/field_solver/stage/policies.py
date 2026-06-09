"""Solver policies for stage-level field solve orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class GMGPolicy:
    """GMG-preconditioned BiCGSTAB policy for field-equation requests."""

    tol: float = 1.0e-8
    atol: float = 1.0e-12
    maxiter: int = 80
    presweeps: int = 4
    postsweeps: int = 4
    coarsest_sweeps: int = 20
    bpar_mode: Literal["source", "zero"] = "source"

