"""Reusable comparison integrators for MMS benchmarks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TypeVar


State = TypeVar("State")
Rhs = TypeVar("Rhs")


def ab4_predict(state: State, dt: float, rhs_history: Sequence[Rhs]) -> State:
    """Fourth-order Adams-Bashforth prediction."""
    if len(rhs_history) < 4:
        raise ValueError("AB4 requires at least four RHS history entries")
    g_nm3, g_nm2, g_nm1, g_n = rhs_history[-4:]
    return state + (dt / 24.0) * (
        55.0 * g_n - 59.0 * g_nm1 + 37.0 * g_nm2 - 9.0 * g_nm3)


def am4_correct(state: State,
                dt: float,
                rhs_pred: Rhs,
                rhs_history: Sequence[Rhs]) -> State:
    """Fourth-order Adams-Moulton endpoint correction."""
    if len(rhs_history) < 3:
        raise ValueError("AM4 requires at least three previous RHS entries")
    g_nm2, g_nm1, g_n = rhs_history[-3:]
    return state + (dt / 24.0) * (
        9.0 * rhs_pred + 19.0 * g_n - 5.0 * g_nm1 + g_nm2)
