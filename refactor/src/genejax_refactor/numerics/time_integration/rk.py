"""Runge-Kutta tableaus and fixed-step helpers."""

from __future__ import annotations

from .base import ButcherTableau, ExplicitRungeKutta, StepResult, explicit_runge_kutta_step

Rk4Tableau = ButcherTableau


CLASSICAL_RK4 = ButcherTableau(
    nodes=(0.0, 0.5, 0.5, 1.0),
    weights=(1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
    stage_coefficients=(
        (),
        (0.5,),
        (0.0, 0.5),
        (0.0, 0.0, 1.0),
    ),
)
CLASSICAL_RK4_STEPPER = ExplicitRungeKutta(tableau=CLASSICAL_RK4)

RK4_3_8 = ButcherTableau(
    nodes=(0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0),
    weights=(1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0),
    stage_coefficients=(
        (),
        (1.0 / 3.0,),
        (-1.0 / 3.0, 1.0),
        (1.0, -1.0, 1.0),
    ),
)
RK4_3_8_STEPPER = ExplicitRungeKutta(tableau=RK4_3_8)


__all__ = [
    "ButcherTableau",
    "CLASSICAL_RK4",
    "CLASSICAL_RK4_STEPPER",
    "ExplicitRungeKutta",
    "RK4_3_8",
    "RK4_3_8_STEPPER",
    "Rk4Tableau",
    "StepResult",
    "explicit_runge_kutta_step",
]
