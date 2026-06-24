"""Generic time-integration primitives.

The functions in this module do not know about the MMS problem, moments, field
equations, or GENE-X.  They operate on array-like states through user-provided
RHS callbacks and history values.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

State = TypeVar("State")
Rhs = TypeVar("Rhs")


def rk4_step(state: State,
             time: float,
             dt: float,
             rhs: Callable[[float, State], Rhs]) -> State:
    """Classical RK4 step for array-like states."""
    k1 = rhs(time, state)
    k2 = rhs(time + 0.5 * dt, state + 0.5 * dt * k1)
    k3 = rhs(time + 0.5 * dt, state + 0.5 * dt * k2)
    k4 = rhs(time + dt, state + dt * k3)
    return state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

def smooth_endpoint_weight(alpha: float) -> float:
    """Cubic smoothstep endpoint weight on [0, 1]."""
    clipped = min(max(alpha, 0.0), 1.0)
    return clipped * clipped * (3.0 - 2.0 * clipped)
