"""Runge-Kutta tableaus and fixed-step helpers."""

from __future__ import annotations

from .base import ButcherTableau, ExplicitRungeKutta, StepResult, explicit_runge_kutta_step


Rk4Tableau = ButcherTableau


CLASSICAL_RK4 = ButcherTableau(
    nodes=(0.0, 0.5, 0.5, 1.0),
    weights=(1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
)
CLASSICAL_RK4_STEPPER = ExplicitRungeKutta(tableau=CLASSICAL_RK4)


__all__ = [
    "ButcherTableau",
    "CLASSICAL_RK4",
    "CLASSICAL_RK4_STEPPER",
    "ExplicitRungeKutta",
    "Rk4Tableau",
    "StepResult",
    "explicit_runge_kutta_step",
]
