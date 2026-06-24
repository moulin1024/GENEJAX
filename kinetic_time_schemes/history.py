"""Generic history-based reconstruction utilities."""

from __future__ import annotations

from typing import Sequence, TypeVar


State = TypeVar("State")


def lagrange_predict(history: Sequence[tuple[float, State]],
                     target_time: float,
                     order: int) -> State:
    """Evaluate a Lagrange extrapolant from endpoint history.

    The state type only needs to support scalar multiplication and addition,
    which covers NumPy arrays as well as lightweight vector-like containers.
    """
    if order < 0:
        raise ValueError("Lagrange order must be nonnegative")
    needed = order + 1
    if len(history) < needed:
        raise ValueError(f"need at least {needed} history values")

    points = history[-needed:]
    result = None
    for i, (time_i, value_i) in enumerate(points):
        weight = 1.0
        for j, (time_j, _value_j) in enumerate(points):
            if i == j:
                continue
            denom = time_i - time_j
            if denom == 0.0:
                raise ValueError("duplicate history times are not allowed")
            weight *= (target_time - time_j) / denom
        term = weight * value_i
        result = term if result is None else result + term
    if result is None:
        raise ValueError("empty history")
    return result
