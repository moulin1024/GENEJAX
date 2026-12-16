"""Three backend-neutral time integrators driven by LoweredStageBundle + RuntimeObserver."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from genejax.backend.stage_bundle import LoweredStageBundle, ResidualRegister
from genejax.numerics.time_integration import StepResult
from genejax.observers.contracts import NullObserver, RuntimeObserver
from genejax.state import FieldState
from genejax.timestep.extrapolation import (
    CK54_A,
    CK54_B,
    CK54_C,
    FERK4_ENDPOINT_WEIGHTS,
    FERK4_HALF_STEP_WEIGHTS,
    RK4_STAGES,
    ck54_field_weights,
    extrapolate_endpoint_guess,
    extrapolate_fields,
)


def _signature_matches(expected: tuple[Any, ...] | None, state: Any, dt: float) -> bool:
    if expected is None:
        return False
    return (
        state.distribution is expected[0]
        and state.fields is expected[1]
        and (state.time, state.step, dt) == expected[2:]
    )


def _stage_args(fields: FieldState, log: Any) -> tuple[Any, ...]:
    return (fields.phi, fields.apar, fields.bpar, fields.epar, log)


def _resolve_hooks(bundle: LoweredStageBundle, solve_maxwell: Any, solve_ohm: Any):
    maxwell_fn = bundle.solve_maxwell if solve_maxwell is None else solve_maxwell
    ohm_fn = (
        (lambda f, fld, lg, retain=False: bundle.solve_ohm(f, fld, lg, retain_endpoint_rhs=retain))
        if solve_ohm is None
        else solve_ohm
    )
    return maxwell_fn, ohm_fn


def _rk4_stage_update(
    bundle: LoweredStageBundle,
    obs: RuntimeObserver,
    index: int,
    original: Any,
    accumulated: Any,
    stage: Any,
    args: tuple[Any, ...],
    weight_dt: float,
    scale_dt: float,
    *,
    cached_rhs: Any | None = None,
) -> tuple[Any, Any]:
    if index == 4:
        return obs.observe_section("kinetic_fused", bundle.rk4_final, stage, accumulated, args, weight_dt), None
    if index == 1 and cached_rhs is not None:
        return obs.observe_section("kinetic_fused", bundle.rk4_cached_first, original, cached_rhs, weight_dt, scale_dt)
    if index == 1:
        return obs.observe_section("kinetic_fused", bundle.rk4_first, original, args, weight_dt, scale_dt)
    return obs.observe_section(
        "kinetic_fused", bundle.rk4_advance, original, accumulated, stage, args, weight_dt, scale_dt
    )


class RK4Integrator:
    """Classic 4-stage RK4 over a unified ``LoweredStageBundle`` + ``RuntimeObserver``."""

    def __init__(self, bundle: LoweredStageBundle, *, observer: RuntimeObserver | None = None) -> None:
        self.bundle = bundle
        self.observer: RuntimeObserver = NullObserver() if observer is None else observer

    def step(
        self,
        plan: Any,
        state: Any,
        *,
        solve_maxwell: Callable[[Any, FieldState], tuple[FieldState, Any]] | None = None,
        solve_ohm: Callable[[Any, FieldState, Any, bool], tuple[FieldState, Any, Any | None]] | None = None,
    ) -> StepResult:
        obs = self.observer
        maxwell_fn, ohm_fn = _resolve_hooks(self.bundle, solve_maxwell, solve_ohm)
        obs.on_step_start()
        log = self.bundle.log_for(state.distribution)
        fields = self.bundle.place_fields(state.fields)
        original = state.distribution
        accumulated = None
        stage = original
        diagnostics = []
        stage_times = (state.time, state.time + 0.5 * plan.dt, state.time + 0.5 * plan.dt, state.time + plan.dt)
        set_time = getattr(self.bundle, "set_stage_time", None)
        for index, (weight, next_scale) in enumerate(RK4_STAGES, start=1):
            if set_time is not None:
                set_time(stage_times[index - 1])
            solved, diag = obs.observe_section("maxwell", maxwell_fn, stage, fields)
            stage_fields = fields if index == 1 else solved
            stage_fields, ohm_diag, _ = obs.observe_section("ohm", ohm_fn, stage, stage_fields, log, False)
            diag = replace(diag, ohm=ohm_diag)
            fields = stage_fields
            args = _stage_args(stage_fields, log)
            accumulated, stage = _rk4_stage_update(
                self.bundle, obs, index, original, accumulated, stage, args, weight * plan.dt, next_scale * plan.dt
            )
            diagnostics.append(diag)
        stage = None
        if set_time is not None:
            set_time(state.time + plan.dt)
        endpoint_fields, diag = obs.observe_section("maxwell", maxwell_fn, accumulated, fields)
        if getattr(self.bundle, "has_prescribed_sources", False):
            endpoint_fields, _, _ = obs.observe_section("ohm", ohm_fn, accumulated, endpoint_fields, log, False)
        next_state = replace(
            state,
            distribution=accumulated,
            fields=endpoint_fields,
            time=float(state.time + plan.dt),
            step=state.step + 1,
        )
        self.bundle.synchronize((next_state.distribution, next_state.fields.epar, None))
        obs.on_step_end()
        return StepResult(state=next_state, derivative=None, stage_diagnostics=(*diagnostics, diag))


class FERK4Integrator:
    """Field-extrapolated 4-stage RK4 with 4-endpoint cubic history and optional RHS cache."""

    def __init__(
        self,
        bundle: LoweredStageBundle,
        *,
        observer: RuntimeObserver | None = None,
        cache_endpoint_rhs: bool = False,
        batch_predict: bool = False,
        predict_fields_fn: Callable[[Sequence[FieldState], Sequence[float]], FieldState] | None = None,
        predict_pair_fn: Callable[[Sequence[FieldState]], tuple[FieldState, FieldState]] | None = None,
    ) -> None:
        self.bundle = bundle
        self.observer: RuntimeObserver = NullObserver() if observer is None else observer
        self.cache_endpoint_rhs = cache_endpoint_rhs
        self.batch_predict = batch_predict
        self._predict_fields = extrapolate_fields if predict_fields_fn is None else predict_fields_fn
        self._predict_pair = predict_pair_fn
        self.history: list[FieldState] = []
        self.endpoint_rhs: Any | None = None
        self.expected: tuple[Any, ...] | None = None

    def step(
        self,
        plan: Any,
        state: Any,
        *,
        solve_maxwell: Callable[[Any, FieldState], tuple[FieldState, Any]] | None = None,
        solve_ohm: Callable[[Any, FieldState, Any, bool], tuple[FieldState, Any, Any | None]] | None = None,
    ) -> StepResult:
        obs = self.observer
        maxwell_fn, ohm_fn = _resolve_hooks(self.bundle, solve_maxwell, solve_ohm)
        obs.on_step_start()
        valid = _signature_matches(self.expected, state, plan.dt)
        self.expected = None
        log = self.bundle.log_for(state.distribution)
        fields = self.bundle.place_fields(state.fields)
        if not valid:
            self.history = []
            self.endpoint_rhs = None
            fields, _, _ = obs.observe_section("ohm", ohm_fn, state.distribution, fields, log, False)
            self.history.append(fields)
        steady = len(self.history) == 4
        if steady and self.batch_predict and self._predict_pair is not None:
            half, end = self._predict_pair(self.history)
        else:
            half = self._predict_fields(self.history, FERK4_HALF_STEP_WEIGHTS) if steady else None
            end = self._predict_fields(self.history, FERK4_ENDPOINT_WEIGHTS) if steady else None

        original = state.distribution
        accumulated = None
        stage = original
        diagnostics = []
        cached, self.endpoint_rhs = self.endpoint_rhs, None
        for index, (weight, next_scale) in enumerate(RK4_STAGES, start=1):
            if steady:
                stage_fields = (
                    fields
                    if index == 1
                    else self.bundle.source_bpar(stage, half if index in (2, 3) else end)
                )
                diag = None
            else:
                solved, diag = obs.observe_section("maxwell", maxwell_fn, stage, fields)
                stage_fields = fields if index == 1 else solved
                stage_fields, ohm_diag, _ = obs.observe_section("ohm", ohm_fn, stage, stage_fields, log, False)
                diag = replace(diag, ohm=ohm_diag)
                fields = stage_fields
            args = _stage_args(stage_fields, log)
            use_cached = cached if (index == 1 and steady and cached is not None) else None
            if use_cached is not None:
                stage = None
            accumulated, stage = _rk4_stage_update(
                self.bundle,
                obs,
                index,
                original,
                accumulated,
                stage,
                args,
                weight * plan.dt,
                next_scale * plan.dt,
                cached_rhs=use_cached,
            )
            if use_cached is not None:
                cached = None
            diagnostics.append(diag)
        stage = cached = None
        endpoint_fields, diag = obs.observe_section("maxwell", maxwell_fn, accumulated, fields)
        retain = self.cache_endpoint_rhs and len(self.history) >= 3
        endpoint_fields, ohm_diag, retained_rhs = obs.observe_section(
            "ohm", ohm_fn, accumulated, endpoint_fields, log, retain
        )
        if retain:
            self.endpoint_rhs = retained_rhs
        diag = replace(diag, ohm=ohm_diag)
        self.history = [*self.history[-3:], endpoint_fields]
        next_state = replace(
            state,
            distribution=accumulated,
            fields=endpoint_fields,
            time=float(state.time + plan.dt),
            step=state.step + 1,
        )
        self.bundle.synchronize((next_state.distribution, next_state.fields.epar, self.endpoint_rhs))
        obs.on_step_end()
        self.expected = (
            next_state.distribution,
            next_state.fields,
            next_state.time,
            next_state.step,
            plan.dt,
        )
        return StepResult(state=next_state, derivative=None, stage_diagnostics=(*diagnostics, diag))


class FeLsrk54Integrator:
    """Field-extrapolated 5-stage 2N Carpenter--Kennedy RK(5,4) over ``ResidualRegister``."""

    consumes_distribution = True

    def __init__(
        self,
        bundle: LoweredStageBundle,
        *,
        register: ResidualRegister | None = None,
        observer: RuntimeObserver | None = None,
        extrapolate_fields_enabled: bool = True,
        reuse_endpoint_rhs: bool = False,
        extrapolate_endpoint_guess_enabled: bool = False,
        batch_predict: bool = False,
        predict_fields_fn: Callable[[Sequence[FieldState], Sequence[float]], FieldState] | None = None,
        predict_stage_fields_fn: Callable[..., tuple[FieldState, ...]] | None = None,
        predict_endpoint_guess_fn: Callable[[Sequence[FieldState], FieldState], FieldState] | None = None,
    ) -> None:
        resolved_register = bundle.residual_register if register is None else register
        if resolved_register is None:
            raise ValueError("FeLsrk54Integrator requires a ResidualRegister")
        self.bundle = bundle
        self.register = resolved_register
        self.observer: RuntimeObserver = NullObserver() if observer is None else observer
        self.extrapolate_fields_enabled = extrapolate_fields_enabled
        self.reuse_endpoint_rhs = reuse_endpoint_rhs
        self.extrapolate_endpoint_guess_enabled = extrapolate_endpoint_guess_enabled
        self.batch_predict = batch_predict
        self._predict_fields = extrapolate_fields if predict_fields_fn is None else predict_fields_fn
        self._predict_stage_fields = predict_stage_fields_fn
        self._predict_endpoint_guess = (
            extrapolate_endpoint_guess if predict_endpoint_guess_fn is None else predict_endpoint_guess_fn
        )
        self.history: list[FieldState] = []
        self.endpoint_rhs: Any | None = None
        self.expected: tuple[Any, ...] | None = None

    def step(
        self,
        plan: Any,
        state: Any,
        *,
        solve_maxwell: Callable[[Any, FieldState], tuple[FieldState, Any]] | None = None,
        solve_ohm: Callable[[Any, FieldState, Any, bool], tuple[FieldState, Any, Any | None]] | None = None,
        predict_endpoint_guess_fn: Callable[[Sequence[FieldState], FieldState], FieldState] | None = None,
    ) -> StepResult:
        obs = self.observer
        maxwell_fn, ohm_fn = _resolve_hooks(self.bundle, solve_maxwell, solve_ohm)
        endpoint_guess_fn = (
            self._predict_endpoint_guess if predict_endpoint_guess_fn is None else predict_endpoint_guess_fn
        )
        obs.on_step_start()
        valid = _signature_matches(self.expected, state, plan.dt)
        self.expected = None
        f = state.distribution
        log = self.bundle.log_for(f)
        fields = self.bundle.place_fields(state.fields)
        if not valid:
            self.history = []
            self.endpoint_rhs = None
            fields, _ = obs.observe_section("maxwell", maxwell_fn, f, fields)
            fields, _, retained_rhs = obs.observe_section(
                "ohm", ohm_fn, f, fields, log, self.reuse_endpoint_rhs
            )
            if self.reuse_endpoint_rhs:
                self.endpoint_rhs = retained_rhs
            self.history.append(fields)
        cached, self.endpoint_rhs = self.endpoint_rhs, None
        predicted = self.extrapolate_fields_enabled and len(self.history) == 4
        predictions = (
            self._predict_stage_fields(self.history, source_bpar=self.bundle.source_bpar_mode)
            if predicted and self.batch_predict and self._predict_stage_fields is not None
            else None
        )
        diagnostics = []
        residual = None
        last_index = len(CK54_A) - 1
        for i, (a, b, c) in enumerate(zip(CK54_A, CK54_B, CK54_C, strict=True)):
            diag = None
            if i == 0:
                stage_fields = fields
            elif predicted:
                stage_fields = self.bundle.source_bpar(
                    f,
                    predictions[i - 1]
                    if predictions is not None
                    else self._predict_fields(self.history, ck54_field_weights(c)),
                )
            else:
                stage_fields, diag = obs.observe_section("maxwell", maxwell_fn, f, fields)
                stage_fields, ohm_diag, _ = obs.observe_section("ohm", ohm_fn, f, stage_fields, log, False)
                diag = replace(diag, ohm=ohm_diag)
                fields = stage_fields
            args = _stage_args(stage_fields, log)
            f, residual = self.register.advance_stage(
                f,
                residual,
                args,
                stage_index=i,
                a=a,
                b=b,
                dt=plan.dt,
                is_last=(i == last_index),
                cached_rhs=cached if i == 0 else None,
                observer=obs,
            )
            if i == 0:
                cached = None
            diagnostics.append(diag)
        self.register.release(residual)
        residual = None
        if self.extrapolate_endpoint_guess_enabled and predicted:
            fields = endpoint_guess_fn(self.history, fields)
        fields, diag = obs.observe_section("maxwell", maxwell_fn, f, fields)
        fields, ohm_diag, retained_rhs = obs.observe_section(
            "ohm", ohm_fn, f, fields, log, self.reuse_endpoint_rhs
        )
        if self.reuse_endpoint_rhs:
            self.endpoint_rhs = retained_rhs
        diag = replace(diag, ohm=ohm_diag)
        self.history = [*self.history[-3:], fields]
        next_state = replace(
            state,
            distribution=f,
            fields=fields,
            time=float(state.time + plan.dt),
            step=state.step + 1,
        )
        self.bundle.synchronize((f, fields.epar, self.endpoint_rhs))
        obs.on_step_end()
        self.expected = (f, fields, next_state.time, next_state.step, plan.dt)
        return StepResult(state=next_state, derivative=None, stage_diagnostics=(*diagnostics, diag))
