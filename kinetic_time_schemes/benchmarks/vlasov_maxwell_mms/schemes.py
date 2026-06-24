#!/usr/bin/env python3
"""Time schemes for kinetic systems with endpoint field reconstruction."""

from __future__ import annotations

import argparse

from ...array_backend import seterr
from ...integrators import smooth_endpoint_weight
from ...mms.integrators import ab4_predict, am4_correct
from ...mms.vlasov_maxwell.problem import *  # noqa: F401,F403
from .responses import *  # noqa: F401,F403
from .types import (
    ProjectedRhsMemory,
    RecoveryMemory,
    ResponseBasis,
    RunConfig,
    RunDiagnostics,
    StageFallbackSignal,
)

def state_from_predicted_fields(grid: Grid,
                                params: ModelParams,
                                f: Array,
                                phi: Array,
                                apar: Array,
                                epar: Array) -> ThreeFieldState:
    density, current, energy2 = moments(grid, f)
    chi_phi, chi_a, chi_e, mu_phi, mu_a = coefficient_fields(
        grid, params, density, current, energy2)
    b_qn = qn_rhs(density, params)
    b_amp = ampere_rhs(current, params)
    reaction = reaction_from_moments(density, energy2, params)
    static_rhs = static_vlasov_rhs_without_ohm(grid, params, f, phi, apar)
    b_ohm = ohm_rhs_from_static_rhs(grid, params, density, static_rhs)
    force = total_force(grid, params, phi, apar, epar)
    return ThreeFieldState(phi, apar, epar, chi_phi, chi_a, chi_e,
                           mu_phi, mu_a, density, current, energy2,
                           b_qn, b_amp, b_ohm, reaction, force)


def append_histories(histories: dict[str, list[tuple[float, Array]]],
                     time: float,
                     state: ThreeFieldState) -> None:
    histories["phi"].append((time, state.phi))
    histories["apar"].append((time, state.apar))
    histories["epar"].append((time, state.epar))
    histories["b_qn"].append((time, state.b_qn))
    histories["b_amp"].append((time, state.b_amp))
    histories["b_ohm"].append((time, state.b_ohm))
    histories["reaction"].append((time, state.reaction))


def fill_startup_histories(
    grid: Grid,
    params: ModelParams,
    config: RunConfig,
    f0: Array,
) -> tuple[dict[str, list[tuple[float, Array]]], int]:
    order = PREDICTOR_ORDER[config.predictor]
    histories = {
        "phi": [],
        "apar": [],
        "epar": [],
        "b_qn": [],
        "b_amp": [],
        "b_ohm": [],
        "reaction": [],
    }
    field_solves = 0
    if config.startup == "exact":
        for offset in range(order, 0, -1):
            time = -offset * config.dt
            append_histories(histories, time, exact_field(grid, params, time))

    initial_state = field_solve(grid, params, f0)
    field_solves += 3
    append_histories(histories, 0.0, initial_state)
    return histories, field_solves


def rk4_step_with_field_function(grid: Grid,
                                 params: ModelParams,
                                 time: float,
                                 f: Array,
                                 dt: float,
                                 field_at,
                                 rhs_correction_at=None) -> Array:
    field1 = field_at(time, f)
    k1 = rhs_with_field(grid, params, time, f, field1)
    if rhs_correction_at is not None:
        k1 = k1 + rhs_correction_at(time, f, field1, k1)

    t2 = time + 0.5 * dt
    f2 = f + 0.5 * dt * k1
    field2 = field_at(t2, f2)
    k2 = rhs_with_field(grid, params, t2, f2, field2)
    if rhs_correction_at is not None:
        k2 = k2 + rhs_correction_at(t2, f2, field2, k2)

    f3 = f + 0.5 * dt * k2
    field3 = field_at(t2, f3)
    k3 = rhs_with_field(grid, params, t2, f3, field3)
    if rhs_correction_at is not None:
        k3 = k3 + rhs_correction_at(t2, f3, field3, k3)

    t4 = time + dt
    f4 = f + dt * k3
    field4 = field_at(t4, f4)
    k4 = rhs_with_field(grid, params, t4, f4, field4)
    if rhs_correction_at is not None:
        k4 = k4 + rhs_correction_at(t4, f4, field4, k4)

    return f + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def summarize_run(grid: Grid,
                  params: ModelParams,
                  config: RunConfig,
                  method: str,
                  steps: int,
                  f: Array,
                  field_solves: int,
                  stable_rel_max: float) -> RunDiagnostics:
    f_exact, _ = exact_distribution_and_dt(grid, config.tfinal)
    field_exact = exact_field(grid, params, config.tfinal)
    field_num = field_solve(grid, params, f)

    rel_f = relative_l2(f - f_exact, f_exact, (grid.dx, grid.dv))
    rel_density = relative_l2(field_num.density - field_exact.density,
                              field_exact.density, grid.dx)
    rel_current = relative_l2(field_num.current - field_exact.current,
                              field_exact.current, grid.dx)
    rel_phi = relative_l2(field_num.phi - field_exact.phi,
                          field_exact.phi, grid.dx)
    rel_apar = relative_l2(field_num.apar - field_exact.apar,
                           field_exact.apar, grid.dx)
    rel_epar = relative_l2(field_num.epar - field_exact.epar,
                           field_exact.epar, grid.dx)
    values = [rel_f, rel_density, rel_current, rel_phi, rel_apar, rel_epar]
    stable = all(math.isfinite(value) for value in values) and max(values) <= stable_rel_max
    return RunDiagnostics(method, config.dt, steps, field_solves, rel_f,
                          rel_density, rel_current, rel_phi, rel_apar,
                          rel_epar, stable)


def run_full_rk4(grid: Grid,
                 params: ModelParams,
                 config: RunConfig,
                 stable_rel_max: float) -> RunDiagnostics:
    f, _ = exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    field_solves = 0

    def coupled_field(_stage_time: float, stage_f: Array) -> ThreeFieldState:
        nonlocal field_solves
        field_solves += 3
        return field_solve(grid, params, stage_f)

    time = 0.0
    for _ in range(steps):
        f = rk4_step_with_field_function(grid, params, time, f, config.dt,
                                         coupled_field)
        time += config.dt

    return summarize_run(grid, params, config, "full-rk4", steps, f,
                         field_solves, stable_rel_max)


def run_cubic(grid: Grid,
              params: ModelParams,
              config: RunConfig,
              stable_rel_max: float) -> RunDiagnostics:
    f, _ = exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    order = PREDICTOR_ORDER[config.predictor]
    histories, field_solves = fill_startup_histories(grid, params, config, f)

    def predicted_field(stage_time: float, stage_f: Array) -> ThreeFieldState:
        local_order = order
        if config.startup == "bootstrap":
            local_order = min(order, len(histories["phi"]) - 1)
        phi = lagrange_predict(histories["phi"], stage_time, local_order)
        apar = lagrange_predict(histories["apar"], stage_time, local_order)
        epar = lagrange_predict(histories["epar"], stage_time, local_order)
        return state_from_predicted_fields(grid, params, stage_f, phi, apar, epar)

    time = 0.0
    for _ in range(steps):
        f = rk4_step_with_field_function(grid, params, time, f, config.dt,
                                         predicted_field)
        time += config.dt
        endpoint = field_solve(grid, params, f)
        field_solves += 3
        append_histories(histories, time, endpoint)

    return summarize_run(grid, params, config, "pure-cubic", steps, f,
                         field_solves, stable_rel_max)


def run_field_pece(grid: Grid,
                   params: ModelParams,
                   config: RunConfig,
                   stable_rel_max: float) -> RunDiagnostics:
    """Field-only endpoint PECE correction.

    The predictor is the pure-cubic RK4 step.  The first endpoint field solve
    estimates the endpoint field defect, which is blended back into all RK
    stage fields.  A second endpoint solve refreshes the field history at the
    corrected endpoint.
    """
    f, _ = exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    order = PREDICTOR_ORDER[config.predictor]
    histories, field_solves = fill_startup_histories(grid, params, config, f)

    def predicted_field(stage_time: float, stage_f: Array) -> ThreeFieldState:
        local_order = order
        if config.startup == "bootstrap":
            local_order = min(order, len(histories["phi"]) - 1)
        phi = lagrange_predict(histories["phi"], stage_time, local_order)
        apar = lagrange_predict(histories["apar"], stage_time, local_order)
        epar = lagrange_predict(histories["epar"], stage_time, local_order)
        return state_from_predicted_fields(grid, params, stage_f,
                                           phi, apar, epar)

    time = 0.0
    for _ in range(steps):
        f_start = f
        step_start = time
        f_pred = rk4_step_with_field_function(grid, params, time, f_start,
                                              config.dt, predicted_field)
        time += config.dt

        predicted_endpoint = predicted_field(time, f_pred)
        solved_endpoint = field_solve(grid, params, f_pred)
        field_solves += 3
        phi_defect = solved_endpoint.phi - predicted_endpoint.phi
        apar_defect = solved_endpoint.apar - predicted_endpoint.apar
        epar_defect = solved_endpoint.epar - predicted_endpoint.epar

        def anchored_field(stage_time: float,
                           stage_f: Array) -> ThreeFieldState:
            alpha = min(max((stage_time - step_start) / config.dt, 0.0), 1.0)
            weight = smooth_endpoint_weight(alpha)
            base_field = predicted_field(stage_time, stage_f)
            phi = base_field.phi + weight * phi_defect
            apar = base_field.apar + weight * apar_defect
            epar = base_field.epar + weight * epar_defect
            return state_from_predicted_fields(grid, params, stage_f,
                                               phi, apar, epar)

        f = rk4_step_with_field_function(grid, params, step_start, f_start,
                                         config.dt, anchored_field)
        corrected_endpoint = field_solve(grid, params, f)
        field_solves += 3
        append_histories(histories, time, corrected_endpoint)

    return summarize_run(grid, params, config, "field-pece", steps, f,
                         field_solves, stable_rel_max)


def run_ab4(grid: Grid,
            params: ModelParams,
            config: RunConfig,
            stable_rel_max: float) -> RunDiagnostics:
    """Fourth-order explicit Adams-Bashforth on the full kinetic RHS."""
    f, _ = exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    field_solves = 0
    rhs_history: list[Array] = []
    time = 0.0

    def full_field(_stage_time: float, stage_f: Array) -> ThreeFieldState:
        nonlocal field_solves
        field_solves += 3
        return field_solve(grid, params, stage_f)

    endpoint_field = field_solve(grid, params, f)
    field_solves += 3
    rhs_history.append(rhs_with_field(grid, params, time, f, endpoint_field))

    startup_steps = min(3, steps)
    for _ in range(startup_steps):
        f = rk4_step_with_field_function(grid, params, time, f, config.dt,
                                         full_field)
        time += config.dt
        endpoint_field = field_solve(grid, params, f)
        field_solves += 3
        rhs_history.append(rhs_with_field(grid, params, time, f,
                                          endpoint_field))

    for _ in range(startup_steps, steps):
        f = ab4_predict(f, config.dt, rhs_history)
        time += config.dt
        endpoint_field = field_solve(grid, params, f)
        field_solves += 3
        rhs_history.append(rhs_with_field(grid, params, time, f,
                                          endpoint_field))
        rhs_history = rhs_history[-4:]

    return summarize_run(grid, params, config, "ab4", steps, f,
                         field_solves, stable_rel_max)


def run_abm_pece(grid: Grid,
                 params: ModelParams,
                 config: RunConfig,
                 stable_rel_max: float) -> RunDiagnostics:
    """Fourth-order Adams-Bashforth / Adams-Moulton PECE.

    Startup uses full RK4 until four endpoint RHS values are available.
    After startup, each step uses one predicted endpoint field solve and one
    corrected endpoint field solve, with no RK substage field solves.
    """
    f, _ = exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    field_solves = 0
    rhs_history: list[Array] = []
    time = 0.0

    def full_field(_stage_time: float, stage_f: Array) -> ThreeFieldState:
        nonlocal field_solves
        field_solves += 3
        return field_solve(grid, params, stage_f)

    endpoint_field = field_solve(grid, params, f)
    field_solves += 3
    rhs_history.append(rhs_with_field(grid, params, time, f, endpoint_field))

    startup_steps = min(3, steps)
    for _ in range(startup_steps):
        f = rk4_step_with_field_function(grid, params, time, f, config.dt,
                                         full_field)
        time += config.dt
        endpoint_field = field_solve(grid, params, f)
        field_solves += 3
        rhs_history.append(rhs_with_field(grid, params, time, f,
                                          endpoint_field))

    for _ in range(startup_steps, steps):
        t_next = time + config.dt

        f_pred = ab4_predict(f, config.dt, rhs_history)
        pred_field = field_solve(grid, params, f_pred)
        field_solves += 3
        g_pred = rhs_with_field(grid, params, t_next, f_pred, pred_field)

        f = am4_correct(f, config.dt, g_pred, rhs_history)
        corr_field = field_solve(grid, params, f)
        field_solves += 3
        g_corr = rhs_with_field(grid, params, t_next, f, corr_field)
        rhs_history.append(g_corr)
        rhs_history = rhs_history[-4:]
        time = t_next

    return summarize_run(grid, params, config, "abm4-pece", steps, f,
                         field_solves, stable_rel_max)


def run_feedback(grid: Grid,
                 params: ModelParams,
                 config: RunConfig,
                 stable_rel_max: float) -> RunDiagnostics:
    f, _ = exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    order = PREDICTOR_ORDER[config.predictor]
    histories, field_solves = fill_startup_histories(grid, params, config, f)
    qn_basis = initialize_response_basis_from_history(
        grid, histories, "phi", "b_qn", config)
    ampere_basis = initialize_response_basis_from_history(
        grid, histories, "apar", "b_amp", config)
    ohm_basis = initialize_response_basis_from_history(
        grid, histories, "epar", "b_ohm", config)
    qn_recovery = RecoveryMemory(times=[], fields=[], sources=[])
    ampere_recovery = RecoveryMemory(times=[], fields=[], sources=[])
    ohm_recovery = RecoveryMemory(times=[], fields=[], sources=[])
    force_recovery = RecoveryMemory(times=[], fields=[], sources=[])
    projected_rhs_recovery = ProjectedRhsMemory(times=[], coeffs=[], sources=[])
    velocity_basis = velocity_projection_basis(grid, config.rhs_projection_rank)
    spatial_basis = None
    if (config.response_mode == "galerkin"
            or config.ohm_response_mode == "galerkin"):
        spatial_basis = spatial_response_basis(grid, config.spatial_response_rank)

    def corrected_field(stage_time: float, stage_f: Array) -> ThreeFieldState:
        nonlocal field_solves
        local_order = order
        if config.startup == "bootstrap":
            local_order = min(order, len(histories["phi"]) - 1)
        phi_pred = lagrange_predict(histories["phi"], stage_time, local_order)
        apar_pred = lagrange_predict(histories["apar"], stage_time, local_order)
        epar_pred = lagrange_predict(histories["epar"], stage_time, local_order)
        b_qn_pred = lagrange_predict(histories["b_qn"], stage_time, local_order)
        b_amp_pred = lagrange_predict(histories["b_amp"], stage_time, local_order)
        b_ohm_pred = lagrange_predict(histories["b_ohm"], stage_time, local_order)
        reaction_pred = lagrange_predict(histories["reaction"],
                                         stage_time,
                                         local_order)

        density, current, energy2 = moments(grid, stage_f)
        chi_phi, chi_a, chi_e, mu_phi, mu_a = coefficient_fields(
            grid, params, density, current, energy2)
        b_qn_stage = qn_rhs(density, params)
        b_amp_stage = ampere_rhs(current, params)
        delta_qn = b_qn_stage - b_qn_pred
        delta_amp = b_amp_stage - b_amp_pred

        if (stage_full_solve_signal(grid, qn_basis, delta_qn, b_qn_pred, config)
                or stage_full_solve_signal(grid,
                                           ampere_basis,
                                           delta_amp,
                                           b_amp_pred,
                                           config)):
            if config.fallback_action == "step":
                raise StageFallbackSignal
            if config.fallback_action != "stage":
                raise ValueError(
                    f"unknown fallback action: {config.fallback_action}")
            field_solves += 3
            full_field = field_solve(grid, params, stage_f)
            append_response_pair(grid,
                                 qn_basis,
                                 full_field.phi - phi_pred,
                                 full_field.b_qn - b_qn_pred,
                                 config)
            append_response_pair(grid,
                                 ampere_basis,
                                 full_field.apar - apar_pred,
                                 full_field.b_amp - b_amp_pred,
                                 config)
            return full_field

        if config.response_mode == "diagonal":
            phi_correction = elliptic_diagonal_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                delta_qn)
            apar_correction = elliptic_diagonal_response(
                grid,
                params.eps_a * params.eps_a * chi_a,
                mu_a,
                delta_amp)
        elif config.response_mode == "galerkin":
            qn_residual = (
                b_qn_stage
                - elliptic_apply(grid,
                                 params.eps_phi * params.eps_phi * chi_phi,
                                 mu_phi,
                                 phi_pred)
            )
            ampere_residual = (
                b_amp_stage
                - elliptic_apply(grid,
                                 params.eps_a * params.eps_a * chi_a,
                                 mu_a,
                                 apar_pred)
            )
            phi_correction = elliptic_galerkin_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                qn_residual,
                spatial_basis,
                config.subspace_ridge)
            apar_correction = elliptic_galerkin_response(
                grid,
                params.eps_a * params.eps_a * chi_a,
                mu_a,
                ampere_residual,
                spatial_basis,
                config.subspace_ridge)
        elif config.response_mode == "recycled-galerkin":
            qn_residual = (
                b_qn_stage
                - elliptic_apply(grid,
                                 params.eps_phi * params.eps_phi * chi_phi,
                                 mu_phi,
                                 phi_pred)
            )
            ampere_residual = (
                b_amp_stage
                - elliptic_apply(grid,
                                 params.eps_a * params.eps_a * chi_a,
                                 mu_a,
                                 apar_pred)
            )
            phi_correction = recycled_galerkin_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                qn_residual,
                qn_basis,
                config)
            apar_correction = recycled_galerkin_response(
                grid,
                params.eps_a * params.eps_a * chi_a,
                mu_a,
                ampere_residual,
                ampere_basis,
                config)
        elif config.response_mode == "attention-galerkin":
            qn_residual = (
                b_qn_stage
                - elliptic_apply(grid,
                                 params.eps_phi * params.eps_phi * chi_phi,
                                 mu_phi,
                                 phi_pred)
            )
            ampere_residual = (
                b_amp_stage
                - elliptic_apply(grid,
                                 params.eps_a * params.eps_a * chi_a,
                                 mu_a,
                                 apar_pred)
            )
            phi_correction = attention_galerkin_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                qn_residual,
                b_qn_pred,
                qn_basis,
                config)
            apar_correction = attention_galerkin_response(
                grid,
                params.eps_a * params.eps_a * chi_a,
                mu_a,
                ampere_residual,
                b_amp_pred,
                ampere_basis,
                config)
        elif config.response_mode == "attention-prior-galerkin":
            qn_residual = (
                b_qn_stage
                - elliptic_apply(grid,
                                 params.eps_phi * params.eps_phi * chi_phi,
                                 mu_phi,
                                 phi_pred)
            )
            ampere_residual = (
                b_amp_stage
                - elliptic_apply(grid,
                                 params.eps_a * params.eps_a * chi_a,
                                 mu_a,
                                 apar_pred)
            )
            phi_correction = attention_prior_galerkin_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                qn_residual,
                qn_basis,
                config)
            apar_correction = attention_prior_galerkin_response(
                grid,
                params.eps_a * params.eps_a * chi_a,
                mu_a,
                ampere_residual,
                ampere_basis,
                config)
        elif config.response_mode == "crossfield-attention-galerkin":
            qn_residual = (
                b_qn_stage
                - elliptic_apply(grid,
                                 params.eps_phi * params.eps_phi * chi_phi,
                                 mu_phi,
                                 phi_pred)
            )
            ampere_residual = (
                b_amp_stage
                - elliptic_apply(grid,
                                 params.eps_a * params.eps_a * chi_a,
                                 mu_a,
                                 apar_pred)
            )
            all_bases = (qn_basis, ampere_basis, ohm_basis)
            phi_correction = crossfield_attention_galerkin_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                qn_residual,
                b_qn_pred,
                all_bases,
                config)
            apar_correction = crossfield_attention_galerkin_response(
                grid,
                params.eps_a * params.eps_a * chi_a,
                mu_a,
                ampere_residual,
                b_amp_pred,
                all_bases,
                config)
        else:
            phi_correction = recycled_response_apply(
                grid, qn_basis, delta_qn, b_qn_pred, config)
            apar_correction = recycled_response_apply(
                grid, ampere_basis, delta_amp, b_amp_pred, config)
        phi_recovery = recovery_apply(grid,
                                      qn_recovery,
                                      stage_time,
                                      delta_qn,
                                      b_qn_pred,
                                      phi_correction,
                                      phi_pred,
                                      config)
        apar_recovery = recovery_apply(grid,
                                       ampere_recovery,
                                       stage_time,
                                       delta_amp,
                                       b_amp_pred,
                                       apar_correction,
                                       apar_pred,
                                       config)
        phi = phi_pred + phi_correction + phi_recovery
        apar = apar_pred + apar_correction + apar_recovery

        reaction_stage = reaction_from_moments(density, energy2, params)
        static_rhs = static_vlasov_rhs_without_ohm(grid, params, stage_f,
                                                   phi, apar)
        b_ohm_stage = ohm_rhs_from_static_rhs(grid, params, density, static_rhs)
        delta_ohm = b_ohm_stage - b_ohm_pred
        if local_full_solve_signal(grid, delta_ohm, b_ohm_pred, config):
            if config.fallback_action == "step":
                raise StageFallbackSignal
            if config.fallback_action != "stage":
                raise ValueError(
                    f"unknown fallback action: {config.fallback_action}")
            field_solves += 3
            full_field = field_solve(grid, params, stage_f)
            append_response_pair(grid,
                                 qn_basis,
                                 full_field.phi - phi_pred,
                                 full_field.b_qn - b_qn_pred,
                                 config)
            append_response_pair(grid,
                                 ampere_basis,
                                 full_field.apar - apar_pred,
                                 full_field.b_amp - b_amp_pred,
                                 config)
            return full_field

        if config.ohm_response_mode == "local":
            ohm_alpha = local_feedback_alpha(grid,
                                             delta_ohm,
                                             b_ohm_pred,
                                             config)
            epar_correction = ohm_alpha * (
                delta_ohm / reaction_pred
                - b_ohm_pred * (reaction_stage - reaction_pred)
                / (reaction_pred * reaction_pred)
            )
        elif config.ohm_response_mode == "subspace":
            epar_correction = recycled_response_apply(
                grid, ohm_basis, delta_ohm, b_ohm_pred, config)
        elif config.ohm_response_mode == "galerkin":
            ohm_residual = (
                b_ohm_stage
                - elliptic_apply(grid,
                                 params.eps_e * params.eps_e * chi_e,
                                 reaction_stage,
                                 epar_pred)
            )
            epar_correction = elliptic_galerkin_response(
                grid,
                params.eps_e * params.eps_e * chi_e,
                reaction_stage,
                ohm_residual,
                spatial_basis,
                config.subspace_ridge)
        elif config.ohm_response_mode == "recycled-galerkin":
            ohm_residual = (
                b_ohm_stage
                - elliptic_apply(grid,
                                 params.eps_e * params.eps_e * chi_e,
                                 reaction_stage,
                                 epar_pred)
            )
            epar_correction = recycled_galerkin_response(
                grid,
                params.eps_e * params.eps_e * chi_e,
                reaction_stage,
                ohm_residual,
                ohm_basis,
                config)
        elif config.ohm_response_mode == "attention-galerkin":
            ohm_residual = (
                b_ohm_stage
                - elliptic_apply(grid,
                                 params.eps_e * params.eps_e * chi_e,
                                 reaction_stage,
                                 epar_pred)
            )
            epar_correction = attention_galerkin_response(
                grid,
                params.eps_e * params.eps_e * chi_e,
                reaction_stage,
                ohm_residual,
                b_ohm_pred,
                ohm_basis,
                config)
        elif config.ohm_response_mode == "attention-prior-galerkin":
            ohm_residual = (
                b_ohm_stage
                - elliptic_apply(grid,
                                 params.eps_e * params.eps_e * chi_e,
                                 reaction_stage,
                                 epar_pred)
            )
            epar_correction = attention_prior_galerkin_response(
                grid,
                params.eps_e * params.eps_e * chi_e,
                reaction_stage,
                ohm_residual,
                ohm_basis,
                config)
        elif config.ohm_response_mode == "crossfield-attention-galerkin":
            ohm_residual = (
                b_ohm_stage
                - elliptic_apply(grid,
                                 params.eps_e * params.eps_e * chi_e,
                                 reaction_stage,
                                 epar_pred)
            )
            epar_correction = crossfield_attention_galerkin_response(
                grid,
                params.eps_e * params.eps_e * chi_e,
                reaction_stage,
                ohm_residual,
                b_ohm_pred,
                (qn_basis, ampere_basis, ohm_basis),
                config)
        else:
            raise ValueError(
                f"unknown Ohm response mode: {config.ohm_response_mode}")
        epar_recovery = recovery_apply(grid,
                                       ohm_recovery,
                                       stage_time,
                                       delta_ohm,
                                       b_ohm_pred,
                                       epar_correction,
                                       epar_pred,
                                       config)
        epar = epar_pred + epar_correction + epar_recovery
        force = total_force(grid, params, phi, apar, epar)
        if config.recovery_mode == "force":
            source_delta, source_pred = combined_force_recovery_source(
                grid,
                (delta_qn, delta_amp, delta_ohm),
                (b_qn_pred, b_amp_pred, b_ohm_pred),
                config,
            )
            force_pred = total_force(grid, params, phi_pred, apar_pred, epar_pred)
            force_repair = subspace_recovery_apply(grid,
                                                   force_recovery,
                                                   source_delta,
                                                   source_pred,
                                                   force - force_pred,
                                                   force_pred,
                                                   config)
            force = force + force_repair
        return ThreeFieldState(phi, apar, epar, chi_phi, chi_a, chi_e,
                               mu_phi, mu_a, density, current, energy2,
                               b_qn_stage, b_amp_stage, b_ohm_stage,
                               reaction_stage, force)

    def projected_rhs_correction(stage_time: float,
                                 _stage_f: Array,
                                 field: ThreeFieldState,
                                 base_rhs: Array) -> Array:
        if config.recovery_mode != "projected-rhs":
            return np.zeros_like(base_rhs)

        local_order = order
        if config.startup == "bootstrap":
            local_order = min(order, len(histories["phi"]) - 1)
        b_qn_pred = lagrange_predict(histories["b_qn"], stage_time, local_order)
        b_amp_pred = lagrange_predict(histories["b_amp"], stage_time, local_order)
        b_ohm_pred = lagrange_predict(histories["b_ohm"], stage_time, local_order)
        source_delta, source_pred = combined_force_recovery_source(
            grid,
            (field.b_qn - b_qn_pred,
             field.b_amp - b_amp_pred,
             field.b_ohm - b_ohm_pred),
            (b_qn_pred, b_amp_pred, b_ohm_pred),
            config,
        )
        return projected_rhs_recovery_apply(grid,
                                            projected_rhs_recovery,
                                            source_delta,
                                            source_pred,
                                            base_rhs,
                                            velocity_basis,
                                            config)

    time = 0.0
    fallback_hold = 0
    for _ in range(steps):
        def coupled_field(_stage_time: float,
                          stage_f: Array) -> ThreeFieldState:
            nonlocal field_solves
            field_solves += 3
            return field_solve(grid, params, stage_f)

        f_start = f
        if config.fallback_action == "step" and fallback_hold > 0:
            f_pred = rk4_step_with_field_function(grid,
                                                  params,
                                                  time,
                                                  f_start,
                                                  config.dt,
                                                  coupled_field)
            fallback_hold -= 1
            time += config.dt
            cheap_endpoint = corrected_field(time, f_pred)
            endpoint = field_solve(grid, params, f_pred)
            field_solves += 3
        else:
            try:
                f_pred = rk4_step_with_field_function(grid,
                                                      params,
                                                      time,
                                                      f_start,
                                                      config.dt,
                                                      corrected_field,
                                                      projected_rhs_correction)
            except StageFallbackSignal:
                fallback_hold = max(config.fallback_hold_steps, 0)
                f_pred = rk4_step_with_field_function(grid,
                                                      params,
                                                      time,
                                                      f_start,
                                                      config.dt,
                                                      coupled_field)
            time += config.dt
            cheap_endpoint = corrected_field(time, f_pred)
            endpoint = field_solve(grid, params, f_pred)
            field_solves += 3
        if config.stage_corrector == "none":
            f = f_pred
        elif config.stage_corrector == "endpoint-rhs-defect":
            force_defect = endpoint.force - cheap_endpoint.force
            f = (
                f_pred
                - (config.dt / 6.0)
                * force_defect[:, None]
                * derivative_v(grid, f_pred)
            )
        elif config.stage_corrector == "endpoint-anchored":
            step_start = time - config.dt
            phi_defect = endpoint.phi - cheap_endpoint.phi
            apar_defect = endpoint.apar - cheap_endpoint.apar
            epar_defect = endpoint.epar - cheap_endpoint.epar

            def anchored_field(stage_time: float,
                               stage_f: Array) -> ThreeFieldState:
                alpha = min(max((stage_time - step_start) / config.dt,
                                0.0),
                            1.0)
                weight = smooth_endpoint_weight(alpha)
                base_field = corrected_field(stage_time, stage_f)
                phi = base_field.phi + weight * phi_defect
                apar = base_field.apar + weight * apar_defect
                epar = base_field.epar + weight * epar_defect
                return state_from_predicted_fields(grid,
                                                   params,
                                                   stage_f,
                                                   phi,
                                                   apar,
                                                   epar)

            f = rk4_step_with_field_function(grid,
                                             params,
                                             time - config.dt,
                                             f_start,
                                             config.dt,
                                             anchored_field)
        else:
            raise ValueError(
                f"unknown stage corrector: {config.stage_corrector}")
        if config.recovery_mode != "off":
            local_order = order
            if config.startup == "bootstrap":
                local_order = min(order, len(histories["phi"]) - 1)
            b_qn_pred = lagrange_predict(histories["b_qn"], time, local_order)
            b_amp_pred = lagrange_predict(histories["b_amp"], time, local_order)
            b_ohm_pred = lagrange_predict(histories["b_ohm"], time, local_order)
            if config.recovery_mode == "force":
                source_delta, _source_pred = combined_force_recovery_source(
                    grid,
                    (endpoint.b_qn - b_qn_pred,
                     endpoint.b_amp - b_amp_pred,
                     cheap_endpoint.b_ohm - b_ohm_pred),
                    (b_qn_pred, b_amp_pred, b_ohm_pred),
                    config,
                )
                append_recovery_pair(grid,
                                     force_recovery,
                                     time,
                                     endpoint.force - cheap_endpoint.force,
                                     source_delta,
                                     config)
            elif config.recovery_mode == "projected-rhs":
                source_delta, _source_pred = combined_force_recovery_source(
                    grid,
                    (endpoint.b_qn - b_qn_pred,
                     endpoint.b_amp - b_amp_pred,
                     cheap_endpoint.b_ohm - b_ohm_pred),
                    (b_qn_pred, b_amp_pred, b_ohm_pred),
                    config,
                )
                full_rhs = rhs_with_field(grid, params, time, f, endpoint)
                cheap_rhs = rhs_with_field(grid, params, time, f, cheap_endpoint)
                append_projected_rhs_recovery_pair(grid,
                                                   projected_rhs_recovery,
                                                   time,
                                                   full_rhs - cheap_rhs,
                                                   source_delta,
                                                   velocity_basis,
                                                   config)
            else:
                append_recovery_pair(grid,
                                     qn_recovery,
                                     time,
                                     endpoint.phi - cheap_endpoint.phi,
                                     endpoint.b_qn - b_qn_pred,
                                     config)
                append_recovery_pair(grid,
                                     ampere_recovery,
                                     time,
                                     endpoint.apar - cheap_endpoint.apar,
                                     endpoint.b_amp - b_amp_pred,
                                     config)
                append_recovery_pair(grid,
                                     ohm_recovery,
                                     time,
                                     endpoint.epar - cheap_endpoint.epar,
                                     cheap_endpoint.b_ohm - b_ohm_pred,
                                     config)
        update_response_basis_from_endpoint(grid,
                                            histories,
                                            qn_basis,
                                            time,
                                            endpoint.phi,
                                            endpoint.b_qn,
                                            "phi",
                                            "b_qn",
                                            order,
                                            config)
        update_response_basis_from_endpoint(grid,
                                            histories,
                                            ampere_basis,
                                            time,
                                            endpoint.apar,
                                            endpoint.b_amp,
                                            "apar",
                                            "b_amp",
                                            order,
                                            config)
        update_response_basis_from_endpoint(grid,
                                            histories,
                                            ohm_basis,
                                            time,
                                            endpoint.epar,
                                            endpoint.b_ohm,
                                            "epar",
                                            "b_ohm",
                                            order,
                                            config)
        append_histories(histories, time, endpoint)

    return summarize_run(grid, params, config, "feedback-aware", steps, f,
                         field_solves, stable_rel_max)


def run_galerkin_corrector(grid: Grid,
                           params: ModelParams,
                           config: RunConfig,
                           stable_rel_max: float) -> RunDiagnostics:
    diagnostics = run_feedback(grid, params, config, stable_rel_max)
    diagnostics.method = "galerkin-corrector"
    return diagnostics


def default_params(args: argparse.Namespace) -> ModelParams:
    return ModelParams(
        eps_phi=args.eps_phi,
        eps_a=args.eps_a,
        eps_e=args.eps_e,
        chi_phi_amp=args.chi_phi_amp,
        chi_a_amp=args.chi_a_amp,
        chi_e_amp=args.chi_e_amp,
        chi_moment_amp=args.chi_moment_amp,
        mu_phi=args.mu_phi,
        mu_a=args.mu_a,
        qn_coupling=args.qn_coupling,
        ampere_coupling=args.ampere_coupling,
        ohm_coupling=args.ohm_coupling,
        lambda_floor=args.lambda_floor,
        lambda_n=args.lambda_n,
        lambda_e=args.lambda_e,
        density_drive=args.density_drive,
        force_phi=args.force_phi,
        force_a=args.force_a,
        force_e=args.force_e,
    )


def run_case(args: argparse.Namespace) -> list[RunDiagnostics]:
    seterr(over="raise", invalid="raise")
    configure_synthetic_distribution(args.kmax,
                                     args.amplitude,
                                     args.tfinal,
                                     args.seed,
                                     args.burst_width_window,
                                     burst_amp_scale=args.burst_amp_scale)
    grid = make_grid(args.nx, args.nv, args.vmax)
    params = default_params(args)
    config = RunConfig(dt=args.dt,
                       tfinal=args.tfinal,
                       predictor=args.predictor,
                       startup=args.startup,
                       stage_corrector=args.stage_corrector,
                       local_ohm_alpha=args.local_ohm_alpha,
                       subspace_rank=args.subspace_rank,
                       attention_memory_rank=(
                           args.subspace_rank
                           if args.attention_memory_rank <= 0
                           else args.attention_memory_rank),
                       spatial_response_rank=args.spatial_response_rank,
                       subspace_ridge=args.subspace_ridge,
                       subspace_tolerance=args.subspace_tolerance,
                       subspace_theta=args.subspace_theta,
                       subspace_update=args.subspace_update,
                       response_mode=args.response_mode,
                       ohm_response_mode=args.ohm_response_mode,
                       attention_temperature=args.attention_temperature,
                       attention_recency=args.attention_recency,
                       attention_prior_lambda=args.attention_prior_lambda,
                       attention_select=args.attention_select,
                       theta_mode=args.theta_mode,
                       gate_eta_off=args.gate_eta_off,
                       gate_eta_on=args.gate_eta_on,
                       gate_ohm_eta_off=args.gate_ohm_eta_off,
                       gate_ohm_eta_on=args.gate_ohm_eta_on,
                       gate_residual_good=args.gate_residual_good,
                       gate_residual_bad=args.gate_residual_bad,
                       gate_source_floor=args.gate_source_floor,
                       fallback_mode=args.fallback_mode,
                       fallback_action=args.fallback_action,
                       fallback_eta=args.fallback_eta,
                       fallback_ohm_eta=args.fallback_ohm_eta,
                       fallback_residual=args.fallback_residual,
                       fallback_hold_steps=args.fallback_hold_steps,
                       recovery_mode=args.recovery_mode,
                       recovery_rank=args.recovery_rank,
                       rhs_projection_rank=args.rhs_projection_rank,
                       recovery_theta=args.recovery_theta,
                       recovery_temperature=args.recovery_temperature,
                       recovery_recency=args.recovery_recency,
                       recovery_eta_off=args.recovery_eta_off,
                       recovery_eta_on=args.recovery_eta_on,
                       recovery_limiter=args.recovery_limiter,
                       recovery_floor=args.recovery_floor)
    steps = round(config.tfinal / config.dt)
    if abs(steps * config.dt - config.tfinal) > 1.0e-12:
        raise ValueError("tfinal must be an integer multiple of dt")

    methods = {
        "galerkin": run_galerkin_corrector,
        "full": run_full_rk4,
        "cubic": run_cubic,
        "field-pece": run_field_pece,
        "ab4": run_ab4,
        "abm-pece": run_abm_pece,
        "feedback": run_feedback,
    }
    selected = args.methods.split(",")
    results: list[RunDiagnostics] = []
    for method in selected:
        method = method.strip()
        if not method:
            continue
        results.append(methods[method](grid,
                                       params,
                                       config,
                                       args.stable_rel_max))
    return results
