"""Manufactured-solution sanity check for GeneJAX timestep orchestration."""

from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import Any

import numpy as np

from genejax_refactor.numerics.time_integration import CLASSICAL_RK4_STEPPER, RK4_3_8_STEPPER
from genejax_refactor.state import DynamicState
from genejax_refactor.timestep.rk import step_kinetic_field_rk


@dataclass(frozen=True)
class TimestepMMSConfig:
    """Configuration for the timestep manufactured-solution check."""

    final_time: float = 0.75
    step_counts: tuple[int, ...] = (4, 8, 16, 32)
    schemes: tuple[str, ...] = ("rk4", "rk4-3/8")
    lambdas: tuple[float, ...] = (-0.35, 0.15, -0.10, 0.25)
    frequencies: tuple[float, ...] = (0.7, 1.2, 1.9, 2.6)
    phases: tuple[float, ...] = (0.1, -0.35, 0.55, 0.9)
    min_observed_order: float = 3.75
    final_error_tol: float = 1.0e-7


STEPPERS = {
    "rk4": CLASSICAL_RK4_STEPPER,
    "rk4-3/8": RK4_3_8_STEPPER,
}


def run_timestep_mms(config: TimestepMMSConfig | None = None) -> dict[str, Any]:
    """Run a compact MMS check through ``step_kinetic_field_rk``.

    The manufactured equation is

    ``df/dt = lambda * f + S(t)``

    where ``S(t)`` is chosen so that ``manufactured_exact(t)`` is the exact
    solution. This exercises stage time, stage state, RK coefficients, and the
    injected GeneJAX state-update path without requiring a full kinetic case.
    """

    resolved_config = TimestepMMSConfig() if config is None else config
    _validate_config(resolved_config)
    scheme_reports = [
        _run_scheme_mms(resolved_config, scheme)
        for scheme in resolved_config.schemes
    ]
    return {
        "schema": "genejax_refactor.validation.timestep_mms.v1",
        "final_time": float(resolved_config.final_time),
        "step_counts": [int(n) for n in resolved_config.step_counts],
        "min_observed_order": float(resolved_config.min_observed_order),
        "final_error_tol": float(resolved_config.final_error_tol),
        "schemes": scheme_reports,
        "ok": all(bool(report["ok"]) for report in scheme_reports),
    }


def manufactured_exact(t: float, config: TimestepMMSConfig) -> np.ndarray:
    """Return the manufactured distribution at time ``t``."""

    lambdas = np.asarray(config.lambdas, dtype=np.float64)
    frequencies = np.asarray(config.frequencies, dtype=np.float64)
    phases = np.asarray(config.phases, dtype=np.float64)
    offsets = np.linspace(0.5, 1.2, lambdas.size, dtype=np.float64)
    amplitudes = np.linspace(0.8, 0.35, lambdas.size, dtype=np.float64)
    secondary = 0.125 * np.cos((frequencies + 0.45) * float(t) - phases)
    return offsets + amplitudes * np.sin(frequencies * float(t) + phases) + secondary


def manufactured_derivative(t: float, config: TimestepMMSConfig) -> np.ndarray:
    """Return the exact time derivative of ``manufactured_exact``."""

    frequencies = np.asarray(config.frequencies, dtype=np.float64)
    phases = np.asarray(config.phases, dtype=np.float64)
    amplitudes = np.linspace(0.8, 0.35, frequencies.size, dtype=np.float64)
    primary = amplitudes * frequencies * np.cos(frequencies * float(t) + phases)
    secondary = -0.125 * (frequencies + 0.45) * np.sin((frequencies + 0.45) * float(t) - phases)
    return primary + secondary


def manufactured_source(t: float, config: TimestepMMSConfig) -> np.ndarray:
    """Return the MMS forcing term for the linear manufactured equation."""

    lambdas = np.asarray(config.lambdas, dtype=np.float64)
    return manufactured_derivative(t, config) - lambdas * manufactured_exact(t, config)


def _run_scheme_mms(config: TimestepMMSConfig, scheme: str) -> dict[str, Any]:
    stepper = STEPPERS[scheme]
    errors = []
    dts = []
    for step_count in config.step_counts:
        state = _integrate(config, stepper=stepper, step_count=step_count)
        exact = manufactured_exact(config.final_time, config)
        error = np.linalg.norm(np.asarray(state.distribution) - exact) / np.linalg.norm(exact)
        errors.append(float(error))
        dts.append(float(config.final_time) / float(step_count))

    orders = [
        float(np.log(errors[index - 1] / errors[index]) / np.log(dts[index - 1] / dts[index]))
        for index in range(1, len(errors))
    ]
    observed_order = float(min(orders)) if orders else float("nan")
    final_error = float(errors[-1])
    return {
        "scheme": scheme,
        "errors": errors,
        "dts": dts,
        "observed_orders": orders,
        "observed_order": observed_order,
        "final_error": final_error,
        "ok": bool(
            final_error <= float(config.final_error_tol)
            and observed_order >= float(config.min_observed_order)
        ),
    }


def _integrate(config: TimestepMMSConfig, *, stepper, step_count: int) -> DynamicState:
    state = DynamicState(
        time=0.0,
        step=0,
        distribution=manufactured_exact(0.0, config),
    )
    dt = float(config.final_time) / float(step_count)
    lambdas = np.asarray(config.lambdas, dtype=np.float64)

    def state_update(stage_state: DynamicState, derivative, scale, time):
        return replace(
            stage_state,
            time=float(time),
            distribution=stage_state.distribution + float(scale) * derivative,
        )

    def stage_input_builder(t, stage_state: DynamicState, args, *, stage_index: int):
        return SimpleNamespace(
            t=float(t),
            state=stage_state,
            config=args,
            stage_index=int(stage_index),
        )

    def stage_evaluator(stage_inputs):
        derivative = lambdas * stage_inputs.state.distribution + manufactured_source(
            stage_inputs.t,
            stage_inputs.config,
        )
        exact_stage = manufactured_exact(stage_inputs.t, stage_inputs.config)
        stage_delta = stage_inputs.state.distribution - exact_stage
        state_error = np.linalg.norm(stage_delta) / np.linalg.norm(exact_stage)
        return SimpleNamespace(
            full=SimpleNamespace(total=derivative),
            diagnostics={
                "stage_index": stage_inputs.stage_index,
                "stage_time": stage_inputs.t,
                "relative_state_error": float(state_error),
            },
        )

    for step in range(int(step_count)):
        result = step_kinetic_field_rk(
            state,
            t0=state.time,
            dt=dt,
            args=config,
            state_update=state_update,
            stage_input_builder=stage_input_builder,
            stage_evaluator=stage_evaluator,
            stepper=stepper,
        )
        state = replace(
            result.state,
            time=(step + 1) * dt,
            step=step + 1,
        )
    return state


def _validate_config(config: TimestepMMSConfig) -> None:
    if config.final_time <= 0.0:
        raise ValueError("final_time must be positive")
    if len(config.step_counts) < 2:
        raise ValueError("at least two step_counts are required to estimate convergence order")
    if any(int(step_count) <= 0 for step_count in config.step_counts):
        raise ValueError("all step_counts must be positive")
    if tuple(sorted(config.step_counts)) != tuple(config.step_counts):
        raise ValueError("step_counts must be sorted from coarse to fine")
    if len(set(config.step_counts)) != len(config.step_counts):
        raise ValueError("step_counts must be unique")
    if not (len(config.lambdas) == len(config.frequencies) == len(config.phases)):
        raise ValueError("lambdas, frequencies, and phases must have the same length")
    unknown = sorted(set(config.schemes) - set(STEPPERS))
    if unknown:
        raise ValueError(f"unknown timestep MMS scheme(s): {', '.join(unknown)}")
