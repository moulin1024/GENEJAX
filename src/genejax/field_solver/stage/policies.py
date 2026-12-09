"""Solver policies for stage-level field solve orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class GMGPolicy:
    """GMG-preconditioned BiCGSTAB policy for field-equation requests."""

    tol: float = 1.0e-8
    atol: float = 1.0e-12
    maxiter: int = 15
    presweeps: int = 2
    postsweeps: int = 2
    coarsest_sweeps: int = 10
    bpar_mode: Literal["source", "zero"] = "source"
    preconditioner_precision: Literal["fp32", "fp64"] = "fp32"
    smoother_unroll: int | None = None
