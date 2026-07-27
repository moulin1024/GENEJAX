"""Time-scheme comparisons for the Vlasov-Poisson MMS."""

from __future__ import annotations

import argparse
import math

from ...history import lagrange_predict
from ...integrators import smooth_endpoint_weight
from ...mms.integrators import ab4_predict, am4_correct
from ...mms.vlasov_poisson.problem import *  # noqa: F401,F403
from .responses import (
    append_response_pair,
    efield_from_phi_correction,
    residual_minimizing_poisson_correction,
)
from .types import PREDICTOR_ORDER, ResponseBasis, RunConfig, RunDiagnostics


def state_from_phi(grid: Grid,
                   _params: ModelParams,
                   f: Array,
                   phi: Array) -> FieldState:
    return field_from_phi(grid, f, phi)


def append_histories(histories: dict[str, list[tuple[float, Array]]],
                     time: float,
                     field: FieldState) -> None:
    histories["phi"].append((time, field.phi))
    histories["charge"].append((time, field.charge))


def fill_startup_histories(
    grid: Grid,
    params: ModelParams,
    config: RunConfig,
    f0: Array,
) -> tuple[dict[str, list[tuple[float, Array]]], int]:
    order = PREDICTOR_ORDER[config.predictor]
    histories = {"phi": [], "charge": []}
    if config.startup == "exact":
        for offset in range(order, 0, -1):
            time = -offset * config.dt
            append_histories(histories, time, exact_field(grid, params, time))
    initial = field_solve(grid, params, f0)
    append_histories(histories, 0.0, initial)
    return histories, 1


def rk4_step_with_field_function(grid: Grid,
                                 params: ModelParams,
                                 time: float,
                                 f: Array,
                                 dt: float,
                                 field_at) -> Array:
    """Advance one step with the four-stage RK4 3/8-rule tableau."""
    field1 = field_at(time, f)
    k1 = rhs_with_field(grid, params, time, f, field1)

    t2 = time + (dt / 3.0)
    f2 = f + (dt / 3.0) * k1
    field2 = field_at(t2, f2)
    k2 = rhs_with_field(grid, params, t2, f2, field2)

    t3 = time + (2.0 * dt / 3.0)
    f3 = f + dt * ((-1.0 / 3.0) * k1 + k2)
    field3 = field_at(t3, f3)
    k3 = rhs_with_field(grid, params, t3, f3, field3)

    t4 = time + dt
    f4 = f + dt * (k1 - k2 + k3)
    field4 = field_at(t4, f4)
    k4 = rhs_with_field(grid, params, t4, f4, field4)
    return f + (dt / 8.0) * (k1 + 3.0 * k2 + 3.0 * k3 + k4)


def summarize_run(grid: Grid,
                  params: ModelParams,
                  config: RunConfig,
                  method: str,
                  steps: int,
                  f: Array,
                  field_solves: int,
                  stable_rel_max: float) -> RunDiagnostics:
    f_exact, _ = exact_distribution_and_dt(grid, params, config.tfinal)
    field_exact = exact_field(grid, params, config.tfinal)
    field_num = field_solve(grid, params, f)
    rel_f = relative_l2(f - f_exact, f_exact, (grid.dx, grid.dv))
    rel_density = relative_l2(field_num.density - field_exact.density,
                              field_exact.density,
                              grid.dx)
    rel_phi = relative_l2(field_num.phi - field_exact.phi,
                          field_exact.phi,
                          grid.dx)
    rel_efield = relative_l2(field_num.efield - field_exact.efield,
                             field_exact.efield,
                             grid.dx)
    values = [rel_f, rel_density, rel_phi, rel_efield]
    stable = all(math.isfinite(value) for value in values) and max(values) <= stable_rel_max
    return RunDiagnostics(method, config.dt, steps, field_solves, rel_f,
                          rel_density, rel_phi, rel_efield, stable)


def run_full_rk4(grid: Grid,
                 params: ModelParams,
                 config: RunConfig,
                 stable_rel_max: float) -> RunDiagnostics:
    f, _ = exact_distribution_and_dt(grid, params, 0.0)
    steps = round(config.tfinal / config.dt)
    field_solves = 0

    def full_field(_stage_time: float, stage_f: Array) -> FieldState:
        nonlocal field_solves
        field_solves += 1
        return field_solve(grid, params, stage_f)

    time = 0.0
    for _ in range(steps):
        f = rk4_step_with_field_function(grid, params, time, f, config.dt,
                                         full_field)
        time += config.dt
    return summarize_run(grid, params, config, "full-rk4-38", steps, f,
                         field_solves, stable_rel_max)


def run_cubic(grid: Grid,
              params: ModelParams,
              config: RunConfig,
              stable_rel_max: float) -> RunDiagnostics:
    f, _ = exact_distribution_and_dt(grid, params, 0.0)
    steps = round(config.tfinal / config.dt)
    order = PREDICTOR_ORDER[config.predictor]
    histories, field_solves = fill_startup_histories(grid, params, config, f)

    def predicted_field(stage_time: float, stage_f: Array) -> FieldState:
        local_order = order
        if config.startup == "bootstrap":
            local_order = min(order, len(histories["phi"]) - 1)
        phi = lagrange_predict(histories["phi"], stage_time, local_order)
        return state_from_phi(grid, params, stage_f, phi)

    time = 0.0
    for _ in range(steps):
        f = rk4_step_with_field_function(grid, params, time, f, config.dt,
                                         predicted_field)
        time += config.dt
        endpoint = field_solve(grid, params, f)
        field_solves += 1
        append_histories(histories, time, endpoint)
    return summarize_run(grid, params, config, "cubic-ferk4", steps, f,
                         field_solves, stable_rel_max)


def run_galerkin(grid: Grid,
                 params: ModelParams,
                 config: RunConfig,
                 stable_rel_max: float) -> RunDiagnostics:
    f, _ = exact_distribution_and_dt(grid, params, 0.0)
    steps = round(config.tfinal / config.dt)
    order = PREDICTOR_ORDER[config.predictor]
    histories, field_solves = fill_startup_histories(grid, params, config, f)
    response_basis = ResponseBasis(fields=[], sources=[])

    def corrected_field(stage_time: float, stage_f: Array) -> FieldState:
        local_order = order
        if config.startup == "bootstrap":
            local_order = min(order, len(histories["phi"]) - 1)
        phi_pred = lagrange_predict(histories["phi"], stage_time, local_order)
        predicted = state_from_phi(grid, params, stage_f, phi_pred)
        phi_correction = residual_minimizing_poisson_correction(
            grid,
            phi_pred,
            predicted.charge,
            response_basis,
            config,
        )
        phi = phi_pred + phi_correction
        efield = predicted.efield + efield_from_phi_correction(
            grid, phi_correction)
        return FieldState(phi=phi,
                          efield=efield,
                          density=predicted.density,
                          charge=predicted.charge)

    time = 0.0
    for _ in range(steps):
        f = rk4_step_with_field_function(grid, params, time, f, config.dt,
                                         corrected_field)
        time += config.dt
        endpoint_pred = corrected_field(time, f)
        endpoint = field_solve(grid, params, f)
        field_solves += 1
        local_order = min(order, len(histories["phi"]) - 1)
        phi_pred = lagrange_predict(histories["phi"], time, local_order)
        charge_pred = lagrange_predict(histories["charge"], time, local_order)
        append_response_pair(grid,
                             response_basis,
                             endpoint.phi - phi_pred,
                             endpoint.charge - charge_pred,
                             config)
        append_histories(histories, time, endpoint)
        _ = endpoint_pred
    return summarize_run(grid, params, config, "galerkin-corrector", steps, f,
                         field_solves, stable_rel_max)


def run_ab4(grid: Grid,
            params: ModelParams,
            config: RunConfig,
            stable_rel_max: float) -> RunDiagnostics:
    f, _ = exact_distribution_and_dt(grid, params, 0.0)
    steps = round(config.tfinal / config.dt)
    field_solves = 0
    rhs_history: list[Array] = []
    time = 0.0

    def full_field(_stage_time: float, stage_f: Array) -> FieldState:
        nonlocal field_solves
        field_solves += 1
        return field_solve(grid, params, stage_f)

    endpoint = field_solve(grid, params, f)
    field_solves += 1
    rhs_history.append(rhs_with_field(grid, params, time, f, endpoint))
    startup = min(3, steps)
    for _ in range(startup):
        f = rk4_step_with_field_function(grid, params, time, f, config.dt,
                                         full_field)
        time += config.dt
        endpoint = field_solve(grid, params, f)
        field_solves += 1
        rhs_history.append(rhs_with_field(grid, params, time, f, endpoint))
    for _ in range(startup, steps):
        f = ab4_predict(f, config.dt, rhs_history)
        time += config.dt
        endpoint = field_solve(grid, params, f)
        field_solves += 1
        rhs_history.append(rhs_with_field(grid, params, time, f, endpoint))
        rhs_history = rhs_history[-4:]
    return summarize_run(grid, params, config, "ab4", steps, f,
                         field_solves, stable_rel_max)


def run_abm_pece(grid: Grid,
                 params: ModelParams,
                 config: RunConfig,
                 stable_rel_max: float) -> RunDiagnostics:
    f, _ = exact_distribution_and_dt(grid, params, 0.0)
    steps = round(config.tfinal / config.dt)
    field_solves = 0
    rhs_history: list[Array] = []
    time = 0.0

    def full_field(_stage_time: float, stage_f: Array) -> FieldState:
        nonlocal field_solves
        field_solves += 1
        return field_solve(grid, params, stage_f)

    endpoint = field_solve(grid, params, f)
    field_solves += 1
    rhs_history.append(rhs_with_field(grid, params, time, f, endpoint))
    startup = min(3, steps)
    for _ in range(startup):
        f = rk4_step_with_field_function(grid, params, time, f, config.dt,
                                         full_field)
        time += config.dt
        endpoint = field_solve(grid, params, f)
        field_solves += 1
        rhs_history.append(rhs_with_field(grid, params, time, f, endpoint))
    for _ in range(startup, steps):
        f_pred = ab4_predict(f, config.dt, rhs_history)
        t_next = time + config.dt
        pred_field = field_solve(grid, params, f_pred)
        field_solves += 1
        g_pred = rhs_with_field(grid, params, t_next, f_pred, pred_field)
        f = am4_correct(f, config.dt, g_pred, rhs_history)
        corr_field = field_solve(grid, params, f)
        field_solves += 1
        rhs_history.append(rhs_with_field(grid, params, t_next, f, corr_field))
        rhs_history = rhs_history[-4:]
        time = t_next
    return summarize_run(grid, params, config, "abm4-pece", steps, f,
                         field_solves, stable_rel_max)


def run_am4_pece(grid: Grid,
                 params: ModelParams,
                 config: RunConfig,
                 stable_rel_max: float) -> RunDiagnostics:
    diagnostics = run_abm_pece(grid, params, config, stable_rel_max)
    diagnostics.method = "am4-pece"
    return diagnostics


def default_params(args: argparse.Namespace) -> ModelParams:
    return ModelParams(force_coupling=args.force_coupling,
                       density_amp=args.density_amp,
                       flow_amp=args.flow_amp,
                       temp_amp=args.temp_amp,
                       ripple_amp=args.ripple_amp)


def run_case(args: argparse.Namespace) -> list[RunDiagnostics]:
    grid = make_grid(args.nx, args.nv, args.vmax)
    params = default_params(args)
    config = RunConfig(dt=args.dt,
                       tfinal=args.tfinal,
                       predictor=args.predictor,
                       startup=args.startup,
                       subspace_rank=args.subspace_rank,
                       subspace_ridge=args.subspace_ridge,
                       subspace_tolerance=args.subspace_tolerance,
                       subspace_theta=args.subspace_theta)
    steps = round(config.tfinal / config.dt)
    if abs(steps * config.dt - config.tfinal) > 1.0e-12:
        raise ValueError("tfinal must be an integer multiple of dt")
    methods = {
        "full": run_full_rk4,
        "cubic": run_cubic,
        "galerkin": run_galerkin,
        "feedback": run_galerkin,
        "ab4": run_ab4,
        "am4": run_am4_pece,
        "abm-pece": run_abm_pece,
    }
    results: list[RunDiagnostics] = []
    for method in args.methods.split(","):
        method = method.strip()
        if not method:
            continue
        if method not in methods:
            raise ValueError(f"unknown method: {method}")
        results.append(methods[method](grid, params, config, args.stable_rel_max))
    return results
