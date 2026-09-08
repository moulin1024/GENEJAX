"""Shared RK4 lifecycle; execution adapters own kernels and communication."""

from dataclasses import replace

from genejax.numerics.time_integration import CLASSICAL_RK4, StepResult


def run_rk4_schedule(state, dt, *, initial_guess, evaluate, update, finish):
    """Evaluate four stages and a final field solve without retaining stage arrays.

    ``evaluate`` returns (derivative, next_field_guess, diagnostics).
    ``update`` receives the stage index and either 'stage' or 'accumulate',
    allowing execution adapters to preserve buffer donation boundaries.
    """
    accumulated = state.distribution
    previous_derivative = None
    guess = initial_guess
    diagnostics = []
    for index, (node, weight) in enumerate(
        zip(CLASSICAL_RK4.nodes, CLASSICAL_RK4.weights, strict=True),
        start=1,
    ):
        distribution = (
            state.distribution
            if index == 1
            else update(
                state.distribution,
                previous_derivative,
                node * dt,
                index,
                "stage",
            )
        )
        previous_derivative = None
        derivative, guess, diagnostic = evaluate(
            distribution,
            float(state.time + node * dt),
            index,
            guess,
        )
        distribution = None
        accumulated = update(accumulated, derivative, weight * dt, index, "accumulate")
        previous_derivative = derivative
        derivative = None
        diagnostics.append(diagnostic)
    previous_derivative = None
    next_state = replace(
        state,
        distribution=accumulated,
        time=float(state.time + dt),
        step=int(state.step + 1),
        fields=replace(state.fields, epar=guess.epar),
    )
    return StepResult(
        state=finish(next_state, guess),
        derivative=None,
        stage_diagnostics=tuple(diagnostics),
    )
