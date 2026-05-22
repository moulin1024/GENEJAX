"""Linear solver boundary for discrete field equations."""

from __future__ import annotations

from typing import Any

from refactor.runtime.jax_backend.field_assembly import solve_assembled_jax_direct
from refactor.runtime.jax_backend.types import JaxStaticContext

from ..operators.field_systems import LinearFieldSystem
from ..system import GyrokineticSystem, backend_static


SystemLike = GyrokineticSystem | JaxStaticContext


def solve_linear_field_system(
    linear_system: LinearFieldSystem,
    system: SystemLike,
    *,
    equation: str,
) -> tuple[Any, dict[str, Any]]:
    """Solve one assembled sparse field equation.

    This is the numerical linear-algebra boundary for physics equations.  The
    current implementation uses the JAX direct sparse surrogate; future
    iterative/GPU solvers should be swapped in here.
    """

    return solve_assembled_jax_direct(
        linear_system.data,
        linear_system.rhs,
        backend_static(system),
        equation=equation,
    )


def solve_quasineutrality(
    linear_system: LinearFieldSystem,
    system: SystemLike,
) -> tuple[Any, dict[str, Any]]:
    """Solve the quasineutrality equation for phi."""

    return solve_linear_field_system(
        linear_system,
        system,
        equation="quasineutrality",
    )


def solve_ampere(
    linear_system: LinearFieldSystem,
    system: SystemLike,
) -> tuple[Any, dict[str, Any]]:
    """Solve the parallel Ampere equation for A_parallel."""

    return solve_linear_field_system(
        linear_system,
        system,
        equation="ampere",
    )


def solve_ohms_law(
    linear_system: LinearFieldSystem,
    system: SystemLike,
) -> tuple[Any, dict[str, Any]]:
    """Solve the discrete Ohm-law equation for E_parallel."""

    return solve_linear_field_system(
        linear_system,
        system,
        equation="ohms_law",
    )
