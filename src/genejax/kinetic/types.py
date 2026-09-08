"""Kinetic RHS data contracts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Protocol


class KineticTermBuilder(Protocol):
    """Protocol for physics term builders."""

    def __call__(self, inputs: KineticTermInputs) -> KineticTermResult:
        """Return one RHS contribution and diagnostics."""


@dataclass(frozen=True)
class KineticTermInputs:
    """Inputs visible to one kinetic physics term.

    The record deliberately contains data only.  Runtime layout, field-solver
    requests, RK stage scheduling, and backend lowering are outside this layer.
    """

    distribution: Any
    fields: Mapping[str, Any] = field(default_factory=dict)
    static_arrays: Mapping[str, Any] = field(default_factory=dict)
    parameters: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class KineticTermResult:
    """One kinetic RHS contribution plus lightweight diagnostics."""

    rhs: Any
    diagnostics: Any | None = None


@dataclass(frozen=True)
class KineticTermRequest:
    """Describe a kinetic physics term without backend lowering details."""

    name: str
    required_fields: tuple[str, ...]
    math_ops: tuple[str, ...]


@dataclass(frozen=True)
class KineticRHSComponents:
    """RHS component record used by stage composition."""

    static: Any | None = None
    collision: Any | None = None
    pre_dynamic: Any | None = None
    dynamic: Any | None = None
    total: Any | None = None
    diagnostics: Any | None = None


@dataclass(frozen=True)
class KineticPreDynamicDiagnostics:
    """Diagnostics retained when composing pre-dynamic kinetic terms."""

    static: Any | None = None
    collision: Any | None = None


@dataclass(frozen=True)
class KineticDynamicDiagnostics:
    """Diagnostics retained when composing dynamic kinetic terms."""

    induction: Any | None = None


@dataclass(frozen=True)
class KineticFullDiagnostics:
    """Diagnostics retained when composing full kinetic RHS terms."""

    pre_dynamic: KineticPreDynamicDiagnostics | None = None
    dynamic: KineticDynamicDiagnostics | None = None
