"""Run-owned executable handles and explicit execution selection."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExecutionSpec:
    axis: str = "single"
    backend: str = "local"
    parts: int = 1


@dataclass(frozen=True)
class SolverResources:
    field_solver: Callable[..., Any] | None = None
    ohm_solver: Callable[..., Any] | None = None
    ohm_input_runner: Callable[..., Any] | None = None
    maxwell_input_kernel: Callable[..., Any] | None = None
    induction_rhs_kernel: Callable[..., Any] | None = None
