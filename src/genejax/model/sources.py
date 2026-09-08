"""Prescribed, state-independent sources for single-layout verification runs."""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PrescribedSources:
    """Callbacks bound to a model's coordinates, accepting the physical time.

    ``maxwell`` returns additive quasineutrality, Ampere, and B-parallel RHSs.
    ``kinetic`` is added before taking the Ohm moment. ``ohm`` supplies the
    corresponding additional Ohm RHS (including time-dependent Ampere forcing).
    Callbacks must be pure and JAX traceable. Initial data also defines the
    fixed-initial collision logarithm on restart; it never replaces stage data.
    """

    initial_distribution: Callable[[], Any]
    kinetic: Callable[[Any], Any]
    maxwell: Callable[[Any], tuple[Any, Any, Any]]
    ohm: Callable[[Any], Any]
