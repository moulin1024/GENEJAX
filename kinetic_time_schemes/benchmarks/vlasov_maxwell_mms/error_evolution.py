#!/usr/bin/env python3
"""Long-time error evolution for the variable-coefficient three-field MMS."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    TOOLS_DIR = Path(__file__).resolve().parents[3]
    if str(TOOLS_DIR) not in sys.path:
        sys.path.insert(0, str(TOOLS_DIR))
    from kinetic_time_schemes.integrators import smooth_endpoint_weight
    from kinetic_time_schemes.mms.integrators import (
        ab4_predict,
        am4_correct,
    )
    import kinetic_time_schemes.benchmarks.vlasov_maxwell_mms.model as model
    from kinetic_time_schemes.array_backend import np as array_np
    from kinetic_time_schemes.array_backend import set_backend, seterr
else:
    from ...array_backend import np as array_np
    from ...array_backend import set_backend, seterr
    from ...integrators import smooth_endpoint_weight
    from ...mms.integrators import ab4_predict, am4_correct
    from . import model


Array = Any


@dataclass
class ErrorHistory:
    method: str
    field_solves: int
    times: list[float]
    rel_f: list[float]
    rel_density: list[float]
    rel_current: list[float]
    rel_phi: list[float]
    rel_apar: list[float]
    rel_epar: list[float]


def compute_errors(grid: model.Grid,
                   params: model.ModelParams,
                   f: Array,
                   time: float) -> dict[str, float]:
    f_exact, _f_t = model.exact_distribution_and_dt(grid, time)
    field_exact = model.exact_field(grid, params, time)
    field_num = model.field_solve(grid, params, f)
    return {
        "rel_f": model.relative_l2(f - f_exact, f_exact, (grid.dx, grid.dv)),
        "rel_density": model.relative_l2(
            field_num.density - field_exact.density,
            field_exact.density,
            grid.dx,
        ),
        "rel_current": model.relative_l2(
            field_num.current - field_exact.current,
            field_exact.current,
            grid.dx,
        ),
        "rel_phi": model.relative_l2(
            field_num.phi - field_exact.phi,
            field_exact.phi,
            grid.dx,
        ),
        "rel_apar": model.relative_l2(
            field_num.apar - field_exact.apar,
            field_exact.apar,
            grid.dx,
        ),
        "rel_epar": model.relative_l2(
            field_num.epar - field_exact.epar,
            field_exact.epar,
            grid.dx,
        ),
    }


def empty_history(method: str) -> ErrorHistory:
    return ErrorHistory(
        method=method,
        field_solves=0,
        times=[],
        rel_f=[],
        rel_density=[],
        rel_current=[],
        rel_phi=[],
        rel_apar=[],
        rel_epar=[],
    )


def append_error(history: ErrorHistory,
                 grid: model.Grid,
                 params: model.ModelParams,
                 f: Array,
                 time: float) -> None:
    errors = compute_errors(grid, params, f, time)
    history.times.append(float(time))
    for key, value in errors.items():
        getattr(history, key).append(float(value))


def run_full_history(grid: model.Grid,
                     params: model.ModelParams,
                     config: model.RunConfig,
                     record_every: int) -> ErrorHistory:
    f, _ = model.exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    history = empty_history("full-rk4")
    append_error(history, grid, params, f, 0.0)
    field_solves = 0

    def coupled_field(_stage_time: float,
                      stage_f: Array) -> model.ThreeFieldState:
        nonlocal field_solves
        field_solves += 3
        return model.field_solve(grid, params, stage_f)

    time = 0.0
    for step in range(1, steps + 1):
        f = model.rk4_step_with_field_function(
            grid, params, time, f, config.dt, coupled_field)
        time += config.dt
        if step % record_every == 0 or step == steps:
            append_error(history, grid, params, f, time)
    history.field_solves = field_solves
    return history


def run_cubic_history(grid: model.Grid,
                      params: model.ModelParams,
                      config: model.RunConfig,
                      record_every: int) -> ErrorHistory:
    f, _ = model.exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    order = model.PREDICTOR_ORDER[config.predictor]
    histories, field_solves = model.fill_startup_histories(
        grid, params, config, f)
    history = empty_history("pure-cubic")
    append_error(history, grid, params, f, 0.0)

    def predicted_field(stage_time: float,
                        stage_f: Array) -> model.ThreeFieldState:
        local_order = order
        if config.startup == "bootstrap":
            local_order = min(order, len(histories["phi"]) - 1)
        phi = model.lagrange_predict(histories["phi"],
                                     stage_time,
                                     local_order)
        apar = model.lagrange_predict(histories["apar"],
                                      stage_time,
                                      local_order)
        epar = model.lagrange_predict(histories["epar"],
                                      stage_time,
                                      local_order)
        return model.state_from_predicted_fields(
            grid, params, stage_f, phi, apar, epar)

    time = 0.0
    for step in range(1, steps + 1):
        f = model.rk4_step_with_field_function(
            grid, params, time, f, config.dt, predicted_field)
        time += config.dt
        endpoint = model.field_solve(grid, params, f)
        field_solves += 3
        model.append_histories(histories, time, endpoint)
        if step % record_every == 0 or step == steps:
            append_error(history, grid, params, f, time)
    history.field_solves = field_solves
    return history


def run_field_pece_history(grid: model.Grid,
                           params: model.ModelParams,
                           config: model.RunConfig,
                           record_every: int) -> ErrorHistory:
    f, _ = model.exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    order = model.PREDICTOR_ORDER[config.predictor]
    histories, field_solves = model.fill_startup_histories(
        grid, params, config, f)
    history = empty_history("field-pece")
    append_error(history, grid, params, f, 0.0)

    def predicted_field(stage_time: float,
                        stage_f: Array) -> model.ThreeFieldState:
        local_order = order
        if config.startup == "bootstrap":
            local_order = min(order, len(histories["phi"]) - 1)
        phi = model.lagrange_predict(histories["phi"],
                                     stage_time,
                                     local_order)
        apar = model.lagrange_predict(histories["apar"],
                                      stage_time,
                                      local_order)
        epar = model.lagrange_predict(histories["epar"],
                                      stage_time,
                                      local_order)
        return model.state_from_predicted_fields(grid, params, stage_f,
                                                 phi, apar, epar)

    time = 0.0
    for step in range(1, steps + 1):
        f_start = f
        step_start = time
        f_pred = model.rk4_step_with_field_function(
            grid, params, time, f_start, config.dt, predicted_field)
        time += config.dt

        predicted_endpoint = predicted_field(time, f_pred)
        solved_endpoint = model.field_solve(grid, params, f_pred)
        field_solves += 3
        phi_defect = solved_endpoint.phi - predicted_endpoint.phi
        apar_defect = solved_endpoint.apar - predicted_endpoint.apar
        epar_defect = solved_endpoint.epar - predicted_endpoint.epar

        def anchored_field(stage_time: float,
                           stage_f: Array) -> model.ThreeFieldState:
            alpha = min(max((stage_time - step_start) / config.dt, 0.0), 1.0)
            weight = smooth_endpoint_weight(alpha)
            base_field = predicted_field(stage_time, stage_f)
            phi = base_field.phi + weight * phi_defect
            apar = base_field.apar + weight * apar_defect
            epar = base_field.epar + weight * epar_defect
            return model.state_from_predicted_fields(grid, params, stage_f,
                                                     phi, apar, epar)

        f = model.rk4_step_with_field_function(grid,
                                               params,
                                               step_start,
                                               f_start,
                                               config.dt,
                                               anchored_field)
        corrected_endpoint = model.field_solve(grid, params, f)
        field_solves += 3
        model.append_histories(histories, time, corrected_endpoint)

        if step % record_every == 0 or step == steps:
            append_error(history, grid, params, f, time)

    history.field_solves = field_solves
    return history


def run_ab4_history(grid: model.Grid,
                    params: model.ModelParams,
                    config: model.RunConfig,
                    record_every: int) -> ErrorHistory:
    f, _ = model.exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    history = empty_history("ab4")
    append_error(history, grid, params, f, 0.0)
    field_solves = 0
    rhs_history: list[Array] = []
    time = 0.0

    def full_field(_stage_time: float,
                   stage_f: Array) -> model.ThreeFieldState:
        nonlocal field_solves
        field_solves += 3
        return model.field_solve(grid, params, stage_f)

    endpoint_field = model.field_solve(grid, params, f)
    field_solves += 3
    rhs_history.append(model.rhs_with_field(grid, params, time, f,
                                            endpoint_field))

    startup_steps = min(3, steps)
    for step in range(1, startup_steps + 1):
        f = model.rk4_step_with_field_function(
            grid, params, time, f, config.dt, full_field)
        time += config.dt
        endpoint_field = model.field_solve(grid, params, f)
        field_solves += 3
        rhs_history.append(model.rhs_with_field(grid, params, time, f,
                                                endpoint_field))
        if step % record_every == 0 or step == steps:
            append_error(history, grid, params, f, time)

    for step in range(startup_steps + 1, steps + 1):
        f = ab4_predict(f, config.dt, rhs_history)
        time += config.dt
        endpoint_field = model.field_solve(grid, params, f)
        field_solves += 3
        rhs_history.append(model.rhs_with_field(grid, params, time, f,
                                                endpoint_field))
        rhs_history = rhs_history[-4:]

        if step % record_every == 0 or step == steps:
            append_error(history, grid, params, f, time)

    history.field_solves = field_solves
    return history


def run_abm_pece_history(grid: model.Grid,
                         params: model.ModelParams,
                         config: model.RunConfig,
                         record_every: int) -> ErrorHistory:
    f, _ = model.exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    history = empty_history("abm4-pece")
    append_error(history, grid, params, f, 0.0)
    field_solves = 0
    rhs_history: list[Array] = []
    time = 0.0

    def full_field(_stage_time: float,
                   stage_f: Array) -> model.ThreeFieldState:
        nonlocal field_solves
        field_solves += 3
        return model.field_solve(grid, params, stage_f)

    endpoint_field = model.field_solve(grid, params, f)
    field_solves += 3
    rhs_history.append(model.rhs_with_field(grid, params, time, f,
                                            endpoint_field))

    startup_steps = min(3, steps)
    for step in range(1, startup_steps + 1):
        f = model.rk4_step_with_field_function(
            grid, params, time, f, config.dt, full_field)
        time += config.dt
        endpoint_field = model.field_solve(grid, params, f)
        field_solves += 3
        rhs_history.append(model.rhs_with_field(grid, params, time, f,
                                                endpoint_field))
        if step % record_every == 0 or step == steps:
            append_error(history, grid, params, f, time)

    for step in range(startup_steps + 1, steps + 1):
        t_next = time + config.dt

        f_pred = ab4_predict(f, config.dt, rhs_history)
        pred_field = model.field_solve(grid, params, f_pred)
        field_solves += 3
        g_pred = model.rhs_with_field(grid, params, t_next, f_pred,
                                      pred_field)

        f = am4_correct(f, config.dt, g_pred, rhs_history)
        corr_field = model.field_solve(grid, params, f)
        field_solves += 3
        g_corr = model.rhs_with_field(grid, params, t_next, f, corr_field)
        rhs_history.append(g_corr)
        rhs_history = rhs_history[-4:]
        time = t_next

        if step % record_every == 0 or step == steps:
            append_error(history, grid, params, f, time)

    history.field_solves = field_solves
    return history


def run_feedback_history(grid: model.Grid,
                         params: model.ModelParams,
                         config: model.RunConfig,
                         record_every: int) -> ErrorHistory:
    f, _ = model.exact_distribution_and_dt(grid, 0.0)
    steps = round(config.tfinal / config.dt)
    order = model.PREDICTOR_ORDER[config.predictor]
    histories, field_solves = model.fill_startup_histories(
        grid, params, config, f)
    qn_basis = model.initialize_response_basis_from_history(
        grid, histories, "phi", "b_qn", config)
    ampere_basis = model.initialize_response_basis_from_history(
        grid, histories, "apar", "b_amp", config)
    ohm_basis = model.initialize_response_basis_from_history(
        grid, histories, "epar", "b_ohm", config)
    qn_recovery = model.RecoveryMemory(times=[], fields=[], sources=[])
    ampere_recovery = model.RecoveryMemory(times=[], fields=[], sources=[])
    ohm_recovery = model.RecoveryMemory(times=[], fields=[], sources=[])
    force_recovery = model.RecoveryMemory(times=[], fields=[], sources=[])
    projected_rhs_recovery = model.ProjectedRhsMemory(times=[],
                                                      coeffs=[],
                                                      sources=[])
    velocity_basis = model.velocity_projection_basis(
        grid, config.rhs_projection_rank)
    spatial_basis = None
    if (config.response_mode == "galerkin"
            or config.ohm_response_mode == "galerkin"):
        spatial_basis = model.spatial_response_basis(
            grid, config.spatial_response_rank)
    history = empty_history("feedback-aware")
    append_error(history, grid, params, f, 0.0)

    def corrected_field(stage_time: float,
                        stage_f: Array) -> model.ThreeFieldState:
        nonlocal field_solves
        local_order = order
        if config.startup == "bootstrap":
            local_order = min(order, len(histories["phi"]) - 1)
        phi_pred = model.lagrange_predict(histories["phi"],
                                          stage_time,
                                          local_order)
        apar_pred = model.lagrange_predict(histories["apar"],
                                           stage_time,
                                           local_order)
        epar_pred = model.lagrange_predict(histories["epar"],
                                           stage_time,
                                           local_order)
        b_qn_pred = model.lagrange_predict(histories["b_qn"],
                                           stage_time,
                                           local_order)
        b_amp_pred = model.lagrange_predict(histories["b_amp"],
                                            stage_time,
                                            local_order)
        b_ohm_pred = model.lagrange_predict(histories["b_ohm"],
                                            stage_time,
                                            local_order)
        reaction_pred = model.lagrange_predict(histories["reaction"],
                                               stage_time,
                                               local_order)

        density, current, energy2 = model.moments(grid, stage_f)
        chi_phi, chi_a, chi_e, mu_phi, mu_a = model.coefficient_fields(
            grid, params, density, current, energy2)
        b_qn_stage = model.qn_rhs(density, params)
        b_amp_stage = model.ampere_rhs(current, params)
        delta_qn = b_qn_stage - b_qn_pred
        delta_amp = b_amp_stage - b_amp_pred

        if (model.stage_full_solve_signal(
                grid, qn_basis, delta_qn, b_qn_pred, config)
                or model.stage_full_solve_signal(
                    grid, ampere_basis, delta_amp, b_amp_pred, config)):
            if config.fallback_action == "step":
                raise model.StageFallbackSignal
            if config.fallback_action != "stage":
                raise ValueError(
                    f"unknown fallback action: {config.fallback_action}")
            field_solves += 3
            full_field = model.field_solve(grid, params, stage_f)
            model.append_response_pair(grid,
                                       qn_basis,
                                       full_field.phi - phi_pred,
                                       full_field.b_qn - b_qn_pred,
                                       config)
            model.append_response_pair(grid,
                                       ampere_basis,
                                       full_field.apar - apar_pred,
                                       full_field.b_amp - b_amp_pred,
                                       config)
            return full_field

        if config.response_mode == "diagonal":
            phi_correction = model.elliptic_diagonal_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                delta_qn)
            apar_correction = model.elliptic_diagonal_response(
                grid,
                params.eps_a * params.eps_a * chi_a,
                mu_a,
                delta_amp)
        elif config.response_mode == "galerkin":
            qn_residual = (
                b_qn_stage
                - model.elliptic_apply(grid,
                                       params.eps_phi * params.eps_phi * chi_phi,
                                       mu_phi,
                                       phi_pred)
            )
            ampere_residual = (
                b_amp_stage
                - model.elliptic_apply(grid,
                                       params.eps_a * params.eps_a * chi_a,
                                       mu_a,
                                       apar_pred)
            )
            phi_correction = model.elliptic_galerkin_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                qn_residual,
                spatial_basis,
                config.subspace_ridge)
            apar_correction = model.elliptic_galerkin_response(
                grid,
                params.eps_a * params.eps_a * chi_a,
                mu_a,
                ampere_residual,
                spatial_basis,
                config.subspace_ridge)
        elif config.response_mode == "recycled-galerkin":
            qn_residual = (
                b_qn_stage
                - model.elliptic_apply(
                    grid,
                    params.eps_phi * params.eps_phi * chi_phi,
                    mu_phi,
                    phi_pred)
            )
            ampere_residual = (
                b_amp_stage
                - model.elliptic_apply(
                    grid,
                    params.eps_a * params.eps_a * chi_a,
                    mu_a,
                    apar_pred)
            )
            phi_correction = model.recycled_galerkin_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                qn_residual,
                qn_basis,
                config)
            apar_correction = model.recycled_galerkin_response(
                grid,
                params.eps_a * params.eps_a * chi_a,
                mu_a,
                ampere_residual,
                ampere_basis,
                config)
        elif config.response_mode == "attention-galerkin":
            qn_residual = (
                b_qn_stage
                - model.elliptic_apply(
                    grid,
                    params.eps_phi * params.eps_phi * chi_phi,
                    mu_phi,
                    phi_pred)
            )
            ampere_residual = (
                b_amp_stage
                - model.elliptic_apply(
                    grid,
                    params.eps_a * params.eps_a * chi_a,
                    mu_a,
                    apar_pred)
            )
            phi_correction = model.attention_galerkin_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                qn_residual,
                b_qn_pred,
                qn_basis,
                config)
            apar_correction = model.attention_galerkin_response(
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
                - model.elliptic_apply(
                    grid,
                    params.eps_phi * params.eps_phi * chi_phi,
                    mu_phi,
                    phi_pred)
            )
            ampere_residual = (
                b_amp_stage
                - model.elliptic_apply(
                    grid,
                    params.eps_a * params.eps_a * chi_a,
                    mu_a,
                    apar_pred)
            )
            phi_correction = model.attention_prior_galerkin_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                qn_residual,
                qn_basis,
                config)
            apar_correction = model.attention_prior_galerkin_response(
                grid,
                params.eps_a * params.eps_a * chi_a,
                mu_a,
                ampere_residual,
                ampere_basis,
                config)
        elif config.response_mode == "crossfield-attention-galerkin":
            qn_residual = (
                b_qn_stage
                - model.elliptic_apply(
                    grid,
                    params.eps_phi * params.eps_phi * chi_phi,
                    mu_phi,
                    phi_pred)
            )
            ampere_residual = (
                b_amp_stage
                - model.elliptic_apply(
                    grid,
                    params.eps_a * params.eps_a * chi_a,
                    mu_a,
                    apar_pred)
            )
            all_bases = (qn_basis, ampere_basis, ohm_basis)
            phi_correction = model.crossfield_attention_galerkin_response(
                grid,
                params.eps_phi * params.eps_phi * chi_phi,
                mu_phi,
                qn_residual,
                b_qn_pred,
                all_bases,
                config)
            apar_correction = model.crossfield_attention_galerkin_response(
                grid,
                params.eps_a * params.eps_a * chi_a,
                mu_a,
                ampere_residual,
                b_amp_pred,
                all_bases,
                config)
        else:
            phi_correction = model.recycled_response_apply(
                grid, qn_basis, delta_qn, b_qn_pred, config)
            apar_correction = model.recycled_response_apply(
                grid, ampere_basis, delta_amp, b_amp_pred, config)
        phi_recovery = model.recovery_apply(grid,
                                            qn_recovery,
                                            stage_time,
                                            delta_qn,
                                            b_qn_pred,
                                            phi_correction,
                                            phi_pred,
                                            config)
        apar_recovery = model.recovery_apply(grid,
                                             ampere_recovery,
                                             stage_time,
                                             delta_amp,
                                             b_amp_pred,
                                             apar_correction,
                                             apar_pred,
                                             config)
        phi = phi_pred + phi_correction + phi_recovery
        apar = apar_pred + apar_correction + apar_recovery

        reaction_stage = model.reaction_from_moments(
            density, energy2, params)
        static_rhs = model.static_vlasov_rhs_without_ohm(
            grid, params, stage_f, phi, apar)
        b_ohm_stage = model.ohm_rhs_from_static_rhs(
            grid, params, density, static_rhs)
        delta_ohm = b_ohm_stage - b_ohm_pred
        if model.local_full_solve_signal(grid, delta_ohm, b_ohm_pred, config):
            if config.fallback_action == "step":
                raise model.StageFallbackSignal
            if config.fallback_action != "stage":
                raise ValueError(
                    f"unknown fallback action: {config.fallback_action}")
            field_solves += 3
            full_field = model.field_solve(grid, params, stage_f)
            model.append_response_pair(grid,
                                       qn_basis,
                                       full_field.phi - phi_pred,
                                       full_field.b_qn - b_qn_pred,
                                       config)
            model.append_response_pair(grid,
                                       ampere_basis,
                                       full_field.apar - apar_pred,
                                       full_field.b_amp - b_amp_pred,
                                       config)
            return full_field

        if config.ohm_response_mode == "local":
            ohm_alpha = model.local_feedback_alpha(grid,
                                                   delta_ohm,
                                                   b_ohm_pred,
                                                   config)
            epar_correction = ohm_alpha * (
                delta_ohm / reaction_pred
                - b_ohm_pred * (reaction_stage - reaction_pred)
                / (reaction_pred * reaction_pred)
            )
        elif config.ohm_response_mode == "subspace":
            epar_correction = model.recycled_response_apply(
                grid, ohm_basis, delta_ohm, b_ohm_pred, config)
        elif config.ohm_response_mode == "galerkin":
            ohm_residual = (
                b_ohm_stage
                - model.elliptic_apply(grid,
                                       params.eps_e * params.eps_e * chi_e,
                                       reaction_stage,
                                       epar_pred)
            )
            epar_correction = model.elliptic_galerkin_response(
                grid,
                params.eps_e * params.eps_e * chi_e,
                reaction_stage,
                ohm_residual,
                spatial_basis,
                config.subspace_ridge)
        elif config.ohm_response_mode == "recycled-galerkin":
            ohm_residual = (
                b_ohm_stage
                - model.elliptic_apply(
                    grid,
                    params.eps_e * params.eps_e * chi_e,
                    reaction_stage,
                    epar_pred)
            )
            epar_correction = model.recycled_galerkin_response(
                grid,
                params.eps_e * params.eps_e * chi_e,
                reaction_stage,
                ohm_residual,
                ohm_basis,
                config)
        elif config.ohm_response_mode == "attention-galerkin":
            ohm_residual = (
                b_ohm_stage
                - model.elliptic_apply(
                    grid,
                    params.eps_e * params.eps_e * chi_e,
                    reaction_stage,
                    epar_pred)
            )
            epar_correction = model.attention_galerkin_response(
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
                - model.elliptic_apply(
                    grid,
                    params.eps_e * params.eps_e * chi_e,
                    reaction_stage,
                    epar_pred)
            )
            epar_correction = model.attention_prior_galerkin_response(
                grid,
                params.eps_e * params.eps_e * chi_e,
                reaction_stage,
                ohm_residual,
                ohm_basis,
                config)
        elif config.ohm_response_mode == "crossfield-attention-galerkin":
            ohm_residual = (
                b_ohm_stage
                - model.elliptic_apply(
                    grid,
                    params.eps_e * params.eps_e * chi_e,
                    reaction_stage,
                    epar_pred)
            )
            epar_correction = model.crossfield_attention_galerkin_response(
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
        epar_recovery = model.recovery_apply(grid,
                                             ohm_recovery,
                                             stage_time,
                                             delta_ohm,
                                             b_ohm_pred,
                                             epar_correction,
                                             epar_pred,
                                             config)
        epar = epar_pred + epar_correction + epar_recovery
        force = model.total_force(grid, params, phi, apar, epar)
        if config.recovery_mode == "force":
            source_delta, source_pred = model.combined_force_recovery_source(
                grid,
                (delta_qn, delta_amp, delta_ohm),
                (b_qn_pred, b_amp_pred, b_ohm_pred),
                config,
            )
            force_pred = model.total_force(grid,
                                           params,
                                           phi_pred,
                                           apar_pred,
                                           epar_pred)
            force_repair = model.subspace_recovery_apply(grid,
                                                         force_recovery,
                                                         source_delta,
                                                         source_pred,
                                                         force - force_pred,
                                                         force_pred,
                                                         config)
            force = force + force_repair
        return model.ThreeFieldState(phi, apar, epar,
                                     chi_phi, chi_a, chi_e,
                                     mu_phi, mu_a,
                                     density, current, energy2,
                                     b_qn_stage, b_amp_stage, b_ohm_stage,
                                     reaction_stage, force)

    def projected_rhs_correction(stage_time: float,
                                 _stage_f: Array,
                                 field: model.ThreeFieldState,
                                 base_rhs: Array) -> Array:
        if config.recovery_mode != "projected-rhs":
            return array_np.zeros_like(base_rhs)

        local_order = order
        if config.startup == "bootstrap":
            local_order = min(order, len(histories["phi"]) - 1)
        b_qn_pred = model.lagrange_predict(histories["b_qn"],
                                           stage_time,
                                           local_order)
        b_amp_pred = model.lagrange_predict(histories["b_amp"],
                                            stage_time,
                                            local_order)
        b_ohm_pred = model.lagrange_predict(histories["b_ohm"],
                                            stage_time,
                                            local_order)
        source_delta, source_pred = model.combined_force_recovery_source(
            grid,
            (field.b_qn - b_qn_pred,
             field.b_amp - b_amp_pred,
             field.b_ohm - b_ohm_pred),
            (b_qn_pred, b_amp_pred, b_ohm_pred),
            config,
        )
        return model.projected_rhs_recovery_apply(grid,
                                                  projected_rhs_recovery,
                                                  source_delta,
                                                  source_pred,
                                                  base_rhs,
                                                  velocity_basis,
                                                  config)

    time = 0.0
    fallback_hold = 0
    for step in range(1, steps + 1):
        def coupled_field(_stage_time: float,
                          stage_f: Array) -> model.ThreeFieldState:
            nonlocal field_solves
            field_solves += 3
            return model.field_solve(grid, params, stage_f)

        f_start = f
        if config.fallback_action == "step" and fallback_hold > 0:
            f_pred = model.rk4_step_with_field_function(
                grid, params, time, f_start, config.dt, coupled_field)
            fallback_hold -= 1
            time += config.dt
            cheap_endpoint = corrected_field(time, f_pred)
            endpoint = model.field_solve(grid, params, f_pred)
            field_solves += 3
        else:
            try:
                f_pred = model.rk4_step_with_field_function(
                    grid,
                    params,
                    time,
                    f_start,
                    config.dt,
                    corrected_field,
                    projected_rhs_correction)
            except model.StageFallbackSignal:
                fallback_hold = max(config.fallback_hold_steps, 0)
                f_pred = model.rk4_step_with_field_function(
                    grid, params, time, f_start, config.dt, coupled_field)
            time += config.dt
            cheap_endpoint = corrected_field(time, f_pred)
            endpoint = model.field_solve(grid, params, f_pred)
            field_solves += 3
        if config.stage_corrector == "none":
            f = f_pred
        elif config.stage_corrector == "endpoint-rhs-defect":
            force_defect = endpoint.force - cheap_endpoint.force
            f = (
                f_pred
                - (config.dt / 6.0)
                * force_defect[:, None]
                * model.derivative_v(grid, f_pred)
            )
        elif config.stage_corrector == "endpoint-anchored":
            step_start = time - config.dt
            phi_defect = endpoint.phi - cheap_endpoint.phi
            apar_defect = endpoint.apar - cheap_endpoint.apar
            epar_defect = endpoint.epar - cheap_endpoint.epar

            def anchored_field(stage_time: float,
                               stage_f: Array) -> model.ThreeFieldState:
                alpha = min(max((stage_time - step_start) / config.dt,
                                0.0),
                            1.0)
                weight = smooth_endpoint_weight(alpha)
                base_field = corrected_field(stage_time, stage_f)
                phi = base_field.phi + weight * phi_defect
                apar = base_field.apar + weight * apar_defect
                epar = base_field.epar + weight * epar_defect
                return model.state_from_predicted_fields(grid,
                                                         params,
                                                         stage_f,
                                                         phi,
                                                         apar,
                                                         epar)

            f = model.rk4_step_with_field_function(grid,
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
            b_qn_pred = model.lagrange_predict(histories["b_qn"],
                                               time,
                                               local_order)
            b_amp_pred = model.lagrange_predict(histories["b_amp"],
                                                time,
                                                local_order)
            b_ohm_pred = model.lagrange_predict(histories["b_ohm"],
                                                time,
                                                local_order)
            if config.recovery_mode == "force":
                source_delta, _source_pred = model.combined_force_recovery_source(
                    grid,
                    (endpoint.b_qn - b_qn_pred,
                     endpoint.b_amp - b_amp_pred,
                     cheap_endpoint.b_ohm - b_ohm_pred),
                    (b_qn_pred, b_amp_pred, b_ohm_pred),
                    config,
                )
                model.append_recovery_pair(grid,
                                           force_recovery,
                                           time,
                                           endpoint.force - cheap_endpoint.force,
                                           source_delta,
                                           config)
            elif config.recovery_mode == "projected-rhs":
                source_delta, _source_pred = model.combined_force_recovery_source(
                    grid,
                    (endpoint.b_qn - b_qn_pred,
                     endpoint.b_amp - b_amp_pred,
                     cheap_endpoint.b_ohm - b_ohm_pred),
                    (b_qn_pred, b_amp_pred, b_ohm_pred),
                    config,
                )
                full_rhs = model.rhs_with_field(grid, params, time, f, endpoint)
                cheap_rhs = model.rhs_with_field(grid,
                                                 params,
                                                 time,
                                                 f,
                                                 cheap_endpoint)
                model.append_projected_rhs_recovery_pair(
                    grid,
                    projected_rhs_recovery,
                    time,
                    full_rhs - cheap_rhs,
                    source_delta,
                    velocity_basis,
                    config)
            else:
                model.append_recovery_pair(grid,
                                           qn_recovery,
                                           time,
                                           endpoint.phi - cheap_endpoint.phi,
                                           endpoint.b_qn - b_qn_pred,
                                           config)
                model.append_recovery_pair(grid,
                                           ampere_recovery,
                                           time,
                                           endpoint.apar - cheap_endpoint.apar,
                                           endpoint.b_amp - b_amp_pred,
                                           config)
                model.append_recovery_pair(grid,
                                           ohm_recovery,
                                           time,
                                           endpoint.epar - cheap_endpoint.epar,
                                           cheap_endpoint.b_ohm - b_ohm_pred,
                                           config)
        model.update_response_basis_from_endpoint(grid,
                                                  histories,
                                                  qn_basis,
                                                  time,
                                                  endpoint.phi,
                                                  endpoint.b_qn,
                                                  "phi",
                                                  "b_qn",
                                                  order,
                                                  config)
        model.update_response_basis_from_endpoint(grid,
                                                  histories,
                                                  ampere_basis,
                                                  time,
                                                  endpoint.apar,
                                                  endpoint.b_amp,
                                                  "apar",
                                                  "b_amp",
                                                  order,
                                                  config)
        model.update_response_basis_from_endpoint(grid,
                                                  histories,
                                                  ohm_basis,
                                                  time,
                                                  endpoint.epar,
                                                  endpoint.b_ohm,
                                                  "epar",
                                                  "b_ohm",
                                                  order,
                                                  config)
        model.append_histories(histories, time, endpoint)
        if step % record_every == 0 or step == steps:
            append_error(history, grid, params, f, time)
    history.field_solves = field_solves
    return history


def run_galerkin_history(grid: model.Grid,
                         params: model.ModelParams,
                         config: model.RunConfig,
                         record_every: int) -> ErrorHistory:
    history = run_feedback_history(grid, params, config, record_every)
    history.method = "galerkin-corrector"
    return history


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib
    matplotlib.use("Agg")


def auto_log_ylim(values: list[Array]) -> tuple[float, float]:
    positive = np.concatenate([
        np.asarray(value, dtype=float)[np.isfinite(value) & (value > 0.0)]
        for value in values
    ])
    if positive.size == 0:
        return (1.0e-7, 1.0e-4)
    log_min = float(np.min(np.log10(positive)))
    log_max = float(np.max(np.log10(positive)))
    if abs(log_max - log_min) < 1.0e-12:
        log_min -= 0.5
        log_max += 0.5
    pad = max(0.10, 0.12 * (log_max - log_min))
    return (10.0 ** (log_min - pad), 10.0 ** (log_max + pad))


def write_plot(path: str,
               histories: list[ErrorHistory],
               plot_tmin: float,
               ylim_mode: str) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    metrics = [
        ("rel_f", r"$\|f-f_*\|/\|f_*\|$"),
        ("rel_phi", r"$\|\phi-\phi_*\|/\|\phi_*\|$"),
        ("rel_apar", r"$\|A_\parallel-A_{\parallel,*}\|/\|A_{\parallel,*}\|$"),
        ("rel_epar", r"$\|E_\parallel-E_{\parallel,*}\|/\|E_{\parallel,*}\|$"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.0, 7.2),
                             constrained_layout=True)
    for axis, (metric, ylabel) in zip(axes.ravel(), metrics):
        displayed_values: list[Array] = []
        displayed_times: list[Array] = []
        for history in histories:
            label = f"{history.method} ({history.field_solves} solves)"
            times = np.asarray(history.times, dtype=float)
            values = np.asarray(getattr(history, metric), dtype=float)
            mask = times >= plot_tmin
            if not np.any(mask):
                mask = np.ones_like(times, dtype=bool)
            times = times[mask]
            values = values[mask]
            displayed_times.append(times)
            displayed_values.append(values)
            axis.semilogy(times,
                          np.maximum(values, 1.0e-16),
                          label=label)
        axis.set_xlabel("time")
        axis.set_ylabel(ylabel)
        if displayed_times:
            axis.set_xlim(left=min(float(np.min(t)) for t in displayed_times),
                          right=max(float(np.max(t)) for t in displayed_times))
        if ylim_mode == "auto":
            axis.set_ylim(*auto_log_ylim(displayed_values))
        else:
            axis.set_ylim(1.0e-7, 1.0e-4)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize="small")
    fig.suptitle("Variable-coefficient nonlinear MMS: long-time error evolution",
                 fontsize=14)
    fig.savefig(path, dpi=180)


def print_summary(histories: list[ErrorHistory]) -> None:
    header = "method             solves    final rel_f final rel_phi final rel_A final rel_E"
    print(header)
    print("-" * len(header))
    for history in histories:
        print(f"{history.method:16s} "
              f"{history.field_solves:8d} "
              f"{history.rel_f[-1]:12.3e} "
              f"{history.rel_phi[-1]:13.3e} "
              f"{history.rel_apar[-1]:11.3e} "
              f"{history.rel_epar[-1]:11.3e}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--nv", type=int, default=48)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.012)
    parser.add_argument("--tfinal", type=float, default=1.2)
    parser.add_argument("--mms-window", type=float, default=None,
                        help=("Time scale used to place/size synthetic MMS "
                              "bursts. Defaults to tfinal for backward "
                              "compatibility."))
    parser.add_argument("--burst-width-window", type=float, default=None,
                        help=("Optional smaller time scale used only for "
                              "synthetic burst widths. Burst centers still "
                              "use --mms-window."))
    parser.add_argument("--burst-center-mode",
                        choices=("extended", "inside"),
                        default="extended",
                        help=("Use 'inside' to sample all burst centers inside "
                              "the MMS time window."))
    parser.add_argument("--burst-width-min", type=float, default=None,
                        help="Optional absolute minimum synthetic burst width.")
    parser.add_argument("--burst-width-max", type=float, default=None,
                        help="Optional absolute maximum synthetic burst width.")
    parser.add_argument("--burst-amp-scale", type=float, default=1.0,
                        help="Multiplier for synthetic burst amplitudes.")
    parser.add_argument("--distribution-model",
                        choices=("legacy", "local-maxwellian"),
                        default="legacy",
                        help=("Manufactured distribution family used by the "
                              "three-field MMS."))
    parser.add_argument("--record-every", type=int, default=1)
    parser.add_argument("--predictor", choices=list(model.PREDICTOR_ORDER),
                        default="cubic")
    parser.add_argument("--startup", choices=("exact", "bootstrap"),
                        default="exact")
    parser.add_argument("--stage-corrector",
                        choices=("none",
                                 "endpoint-anchored",
                                 "endpoint-rhs-defect"),
                        default="none",
                        help=("Redo each RK step once using the single endpoint "
                              "field solve as a time-interpolation anchor."))
    parser.add_argument("--methods", type=str, default="galerkin,full,cubic")
    parser.add_argument("--amplitude", type=float, default=1.8)
    parser.add_argument("--kmax", type=int, default=18)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eps-phi", type=float, default=0.45)
    parser.add_argument("--eps-a", type=float, default=0.40)
    parser.add_argument("--eps-e", type=float, default=0.35)
    parser.add_argument("--chi-phi-amp", type=float, default=0.35)
    parser.add_argument("--chi-a-amp", type=float, default=0.30)
    parser.add_argument("--chi-e-amp", type=float, default=0.40)
    parser.add_argument("--chi-moment-amp", type=float, default=0.20)
    parser.add_argument("--mu-phi", type=float, default=0.0)
    parser.add_argument("--mu-a", type=float, default=0.0)
    parser.add_argument("--qn-coupling", type=float, default=1.0)
    parser.add_argument("--ampere-coupling", type=float, default=1.2)
    parser.add_argument("--ohm-coupling", type=float, default=0.9)
    parser.add_argument("--lambda-floor", type=float, default=1.0)
    parser.add_argument("--lambda-n", type=float, default=0.10)
    parser.add_argument("--lambda-e", type=float, default=0.15)
    parser.add_argument("--density-drive", type=float, default=0.20)
    parser.add_argument("--force-phi", type=float, default=1.2)
    parser.add_argument("--force-a", type=float, default=0.95)
    parser.add_argument("--force-e", type=float, default=0.9)
    parser.add_argument("--local-ohm-alpha", type=float, default=0.6)
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--attention-memory-rank", type=int, default=0,
                        help=("Number of endpoint defect candidates kept for "
                              "attention selection. 0 means subspace-rank."))
    parser.add_argument("--spatial-response-rank", type=int, default=12)
    parser.add_argument("--subspace-ridge", type=float, default=1.0e-12)
    parser.add_argument("--subspace-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--subspace-theta", type=float, default=1.0)
    parser.add_argument("--subspace-update",
                        choices=("increment", "prediction-defect"),
                        default="increment")
    parser.add_argument("--response-mode",
                        choices=("least-squares",
                                 "attention",
                                 "diagonal",
                                 "galerkin",
                                 "recycled-galerkin",
                                 "attention-galerkin",
                                 "attention-prior-galerkin",
                                 "crossfield-attention-galerkin"),
                        default="least-squares")
    parser.add_argument("--ohm-response-mode",
                        choices=("local",
                                 "subspace",
                                 "galerkin",
                                 "recycled-galerkin",
                                 "attention-galerkin",
                                 "attention-prior-galerkin",
                                 "crossfield-attention-galerkin"),
                        default="local")
    parser.add_argument("--attention-temperature", type=float, default=0.01)
    parser.add_argument("--attention-recency", type=float, default=0.20)
    parser.add_argument("--attention-prior-lambda", type=float, default=0.0)
    parser.add_argument("--attention-select",
                        choices=("topk",
                                 "diverse",
                                 "anchor-diverse",
                                 "operator-greedy",
                                 "multihead",
                                 "multihead-pod",
                                 "pod"),
                        default="topk")
    parser.add_argument("--theta-mode",
                        choices=("fixed", "gated"),
                        default="fixed")
    parser.add_argument("--gate-eta-off", type=float, default=2.0e-3)
    parser.add_argument("--gate-eta-on", type=float, default=6.0e-3)
    parser.add_argument("--gate-ohm-eta-off", type=float, default=2.0e-3)
    parser.add_argument("--gate-ohm-eta-on", type=float, default=6.0e-3)
    parser.add_argument("--gate-residual-good", type=float, default=0.50)
    parser.add_argument("--gate-residual-bad", type=float, default=0.95)
    parser.add_argument("--gate-source-floor", type=float, default=1.0e-12)
    parser.add_argument("--fallback-mode",
                        choices=("off", "defect"),
                        default="off",
                        help=("Use stage full field solves when the predictor "
                              "defect indicates unreliable recycled feedback."))
    parser.add_argument("--fallback-action",
                        choices=("stage", "step"),
                        default="stage",
                        help=("Use a full solve only for the flagged stage, "
                              "or restart the whole step with full-RK4."))
    parser.add_argument("--fallback-eta", type=float, default=2.0e-2)
    parser.add_argument("--fallback-ohm-eta", type=float, default=2.0e-2)
    parser.add_argument("--fallback-residual", type=float, default=0.95)
    parser.add_argument("--fallback-hold-steps", type=int, default=0,
                        help=("After a step-level fallback, keep using "
                              "full-RK4 for this many additional steps."))
    parser.add_argument("--recovery-mode",
                        choices=("off",
                                 "temporal",
                                 "defect-attention",
                                 "subspace",
                                 "force",
                                 "projected-rhs"),
                        default="off",
                        help=("Apply a cheap endpoint residual correction at "
                              "later RK substages."))
    parser.add_argument("--recovery-rank", type=int, default=4)
    parser.add_argument("--rhs-projection-rank", type=int, default=4)
    parser.add_argument("--recovery-theta", type=float, default=0.5)
    parser.add_argument("--recovery-temperature", type=float, default=0.02)
    parser.add_argument("--recovery-recency", type=float, default=0.20)
    parser.add_argument("--recovery-eta-off", type=float, default=1.0e-3)
    parser.add_argument("--recovery-eta-on", type=float, default=4.0e-3)
    parser.add_argument("--recovery-limiter", type=float, default=1.0)
    parser.add_argument("--recovery-floor", type=float, default=1.0e-8)
    parser.add_argument("--plot-tmin", type=float, default=0.0,
                        help="Left time limit used only for plotting.")
    parser.add_argument("--ylim-mode",
                        choices=("fixed", "auto"),
                        default="fixed",
                        help=("Use fixed 1e-7..1e-4 axes or automatic "
                              "per-subplot log ranges."))
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--plot", type=str,
                        default=os.path.join(
                            tempfile.gettempdir(),
                            "genex_three_field_mms_error_evolution.png"))
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None,
                        help=("Array backend for numerical kernels. Defaults "
                              "to KINETIC_TIME_SCHEMES_ARRAY_BACKEND or numpy."))
    return parser


def run_case(args: argparse.Namespace) -> list[ErrorHistory]:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    seterr(over="raise", invalid="raise")
    mms_window = args.tfinal if args.mms_window is None else args.mms_window
    model.configure_synthetic_distribution(args.kmax,
                                           args.amplitude,
                                           mms_window,
                                           args.seed,
                                           args.burst_width_window,
                                           args.burst_center_mode,
                                           args.burst_width_min,
                                           args.burst_width_max,
                                           args.burst_amp_scale,
                                           args.distribution_model)
    grid = model.make_grid(args.nx, args.nv, args.vmax)
    params = model.default_params(args)
    config = model.RunConfig(dt=args.dt,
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
    record_every = max(1, args.record_every)
    method_map = {
        "galerkin": run_galerkin_history,
        "full": run_full_history,
        "cubic": run_cubic_history,
        "field-pece": run_field_pece_history,
        "ab4": run_ab4_history,
        "abm-pece": run_abm_pece_history,
        "feedback": run_feedback_history,
    }
    histories: list[ErrorHistory] = []
    for method in args.methods.split(","):
        method = method.strip()
        if not method:
            continue
        histories.append(method_map[method](grid, params, config, record_every))
    return histories


def main() -> None:
    args = build_parser().parse_args()
    histories = run_case(args)
    print_summary(histories)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump([asdict(history) for history in histories],
                      handle,
                      indent=2)
            handle.write("\n")
    if args.plot:
        write_plot(args.plot, histories, args.plot_tmin, args.ylim_mode)


if __name__ == "__main__":
    main()
