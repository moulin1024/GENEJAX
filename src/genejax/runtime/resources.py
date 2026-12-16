"""Run-owned executable handles and explicit execution selection."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ExecutionSpec:
    """Declared execution mode, backend family, and partition count for a run."""

    axis: str = "single"
    backend: str = "local"
    parts: int = 1


@dataclass(frozen=True)
class SolverResources:
    """Run-owned Maxwell and Ohm field-solver callables bound to a ``StaticModel``."""

    field_solver: Callable[..., Any] | None = None
    ohm_solver: Callable[..., Any] | None = None
