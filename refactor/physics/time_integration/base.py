"""Diffrax-like fixed-step time integration interfaces."""

from __future__ import annotations

from typing import Any, Callable, NamedTuple


class ButcherTableau(NamedTuple):
    """Explicit Runge-Kutta nodes and final weights."""

    nodes: tuple[float, ...]
    weights: tuple[float, ...]


class StepResult(NamedTuple):
    """Result of one fixed-step integrator call."""

    state: Any
    derivative: Any
    stage_diagnostics: tuple[Any, ...]


class ExplicitRungeKutta(NamedTuple):
    """Fixed-step explicit Runge-Kutta solver.

    ``term`` follows a Diffrax-like shape:
    ``term(t, y, args, stage_index=i) -> (dy, diagnostics)``.
    ``state_update`` owns state algebra because ``PlasmaState`` only advances
    its distribution inside the RK accumulation.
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
        import jax.numpy as jnp

        accumulated = y0
        previous_derivative = None
        stage_diagnostics = []
        for stage_index, (node, weight) in enumerate(
            zip(self.tableau.nodes, self.tableau.weights, strict=True),
            start=1,
        ):
            stage_time = t0 + jnp.asarray(node, dtype=jnp.float64) * dt
            if stage_index == 1:
                stage_state = y0
            else:
                if previous_derivative is None:
                    raise RuntimeError("RK previous stage derivative is missing")
                stage_state = state_update(
                    y0,
                    previous_derivative,
                    jnp.asarray(node, dtype=jnp.float64) * dt,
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
                jnp.asarray(weight, dtype=jnp.float64) * dt,
                t0,
            )
            previous_derivative = derivative
            stage_diagnostics.append(diagnostics)

        return StepResult(
            state=accumulated,
            derivative=previous_derivative,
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
