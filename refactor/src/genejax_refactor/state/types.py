"""Backend-neutral dynamic state records."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from genejax_refactor.sharding import ArrayStorage, ShardingLayout


@dataclass(frozen=True)
class StateAxes:
    """Named logical axes for dynamic state arrays."""

    distribution: tuple[str, ...] = ("phi", "species", "mesh", "v_parallel", "mu")
    fields: tuple[str, ...] = ("phi", "mesh")
    storage: ArrayStorage = "local"

    def __post_init__(self) -> None:
        if self.storage not in ("local", "global", "backend"):
            raise ValueError("state axes storage must be 'local', 'global', or 'backend'")


@dataclass(frozen=True)
class FieldState:
    """Dynamic electromagnetic field values carried with a state."""

    phi: Any | None = None
    apar: Any | None = None
    bpar: Any | None = None
    epar: Any | None = None


@dataclass(frozen=True)
class DynamicState:
    """Dynamic state visible to timestep orchestration."""

    time: float
    step: int
    distribution: Any
    fields: FieldState = FieldState()
    axes: StateAxes = StateAxes()
    sharding_layout: ShardingLayout | None = None
