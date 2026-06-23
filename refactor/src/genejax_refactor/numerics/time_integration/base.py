"""Diffrax-like fixed-step time integration interfaces."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple


class ButcherTableau(NamedTuple):
    """Explicit Runge-Kutta nodes, final weights, and optional stage coefficients."""

    nodes: tuple[float, ...]
    weights: tuple[float, ...]
    stage_coefficients: tuple[tuple[float, ...], ...] = ()


class StepResult(NamedTuple):
    """Result of one fixed-step integrator call."""

    state: Any
    derivative: Any
    stage_diagnostics: tuple[Any, ...]


class ExplicitRungeKutta(NamedTuple):
    """Fixed-step explicit Runge-Kutta solver.

    ``term`` follows a Diffrax-like shape:
    ``term(t, y, args, stage_index=i) -> (dy, diagnostics)``.
    ``state_update`` owns state algebra so the integrator does not need to know
    the structure of the evolved state.
    """

    tableau: ButcherTableau

    def step(
        self,
        term: Callable[..., tuple[Any, Any]],
        y0,
        *,
        t0,
        dt,
        args=None,
        state_update: Callable[..., Any],
    ) -> StepResult:

        accumulated = y0
        derivatives = []
        stage_diagnostics = []
        for stage_index, (node, weight) in enumerate(
            zip(self.tableau.nodes, self.tableau.weights, strict=True),
            start=1,
        ):
            stage_time = t0 + node * dt
            if stage_index == 1:
                stage_state = y0
            elif self.tableau.stage_coefficients:
                stage_state = y0
                for derivative, coefficient in zip(
                    derivatives,
                    self.tableau.stage_coefficients[stage_index - 1],
                    strict=True,
                ):
                    if coefficient != 0.0:
                        stage_state = state_update(
                            stage_state,
                            derivative,
                            coefficient * dt,
                            stage_time,
                        )
            else:
                if not derivatives:
                    raise RuntimeError("RK previous stage derivative is missing")
                stage_state = state_update(
                    y0,
                    derivatives[-1],
                    node * dt,
                    stage_time,
                )

            derivative, diagnostics = term(
                stage_time,
                stage_state,
                args,
                stage_index=stage_index,
            )
            accumulated = state_update(
                accumulated,
                derivative,
                weight * dt,
                t0,
            )
            derivatives.append(derivative)
            stage_diagnostics.append(diagnostics)

        return StepResult(
            state=accumulated,
            derivative=derivatives[-1] if derivatives else None,
            stage_diagnostics=tuple(stage_diagnostics),
        )


def explicit_runge_kutta_step(
    term: Callable[..., tuple[Any, Any]],
    y0,
    *,
    t0,
    dt,
    args=None,
    state_update: Callable[..., Any],
    tableau: ButcherTableau,
) -> StepResult:
    """Functional wrapper around ``ExplicitRungeKutta.step``."""

    return ExplicitRungeKutta(tableau=tableau).step(
        term,
        y0,
        t0=t0,
        dt=dt,
        args=args,
        state_update=state_update,
    )
