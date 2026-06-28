"""Frozen-basis shifted-operator stability for actual RK-Galerkin stages."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass

import numpy as np

from ...mms.vlasov_poisson.problem import (
    Array,
    FieldState,
    ModelParams,
    density,
    derivative_v,
    derivative_x,
    exact_distribution,
    exact_field,
    field_solve,
    make_grid,
)
from .responses import (
    orthonormal_field_basis,
    residual_minimizing_poisson_correction,
)
from .stability_probe import build_response_basis
from .types import ResponseBasis, RunConfig


@dataclass(frozen=True)
class Config:
    nx: int
    nv: int
    vmax: float
    dt: float
    snapshot_time: float
    real_min: float
    real_max: float
    imag_min: float
    imag_max: float
    grid: int
    force_coupling: float
    density_amp: float
    flow_amp: float
    temp_amp: float
    ripple_amp: float
    subspace_rank: int
    subspace_ridge: float
    subspace_tolerance: float
    subspace_theta: float
    fast: bool
    workers: int
    spectrum_method: str
    eigs_k: int
    eigs_tol: float
    eigs_maxiter: int
    methods: tuple[str, ...]
    scan_mode: str
    boundary_angles: int
    boundary_samples: int
    boundary_bisections: int
    boundary_rmax: float
    boundary_rho_tol: float
    power_iterations: int


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def rk38_weights(stage: float) -> np.ndarray:
    nodes = np.asarray([0.0, -1.0, -2.0, -3.0])
    weights = np.ones(4, dtype=float)
    for i, node_i in enumerate(nodes):
        for j, node_j in enumerate(nodes):
            if i != j:
                weights[i] *= (stage - node_j) / (node_i - node_j)
    return weights


def poisson_delta(grid, h: Array) -> tuple[Array, Array]:
    charge = density(grid, h)
    charge = charge - np.mean(charge)
    phi = np.linalg.solve(
        np.block([
            [np.asarray(-grid.d2_x), np.ones((grid.nx, 1))],
            [np.ones((1, grid.nx)), np.zeros((1, 1))],
        ]),
        np.concatenate([charge, np.zeros(1)]),
    )[:grid.nx]
    return phi, charge


def poisson_inverse_matrix(grid) -> Array:
    augmented = np.zeros((grid.nx + 1, grid.nx + 1), dtype=float)
    augmented[:grid.nx, :grid.nx] = np.asarray(-grid.d2_x)
    augmented[:grid.nx, grid.nx] = 1.0
    augmented[grid.nx, :grid.nx] = 1.0
    rhs = np.zeros((grid.nx + 1, grid.nx), dtype=float)
    rhs[:grid.nx, :] = np.eye(grid.nx)
    return np.linalg.solve(augmented, rhs)[:grid.nx, :]


@dataclass(frozen=True)
class FastOperators:
    grid: object
    params: ModelParams
    config: RunConfig
    response_basis: ResponseBasis
    identity: Array
    selectors: tuple[Array, Array, Array, Array]
    charge: Array
    poisson: Array
    efield_from_phi: Array
    dx_phase: Array
    dv_phase: Array
    galerkin_residual_to_phi: Array
    stream_cache: dict[float, Array]
    feedback_cache: dict[float, Array]


def build_fast_operators(grid,
                         params: ModelParams,
                         config: RunConfig,
                         response_basis: ResponseBasis) -> FastOperators:
    n = grid.nx * grid.nv
    history_n = 4 * n
    identity = np.eye(n, dtype=complex)
    selectors = tuple(
        np.eye(history_n, dtype=complex)[i * n:(i + 1) * n, :]
        for i in range(4)
    )
    dx_phase = np.kron(np.asarray(grid.d1_x), np.eye(grid.nv))
    dv_phase = np.kron(np.eye(grid.nx), np.asarray(grid.d1_v))

    moment = np.zeros((grid.nx, n), dtype=complex)
    for ix in range(grid.nx):
        moment[ix, ix * grid.nv:(ix + 1) * grid.nv] = grid.dv
    center = np.eye(grid.nx) - np.ones((grid.nx, grid.nx)) / grid.nx
    charge = center @ moment
    poisson = poisson_inverse_matrix(grid).astype(complex)
    efield_from_phi = -np.asarray(grid.d1_x, dtype=complex)
    basis = orthonormal_field_basis(grid,
                                    response_basis,
                                    config.subspace_tolerance)
    if basis is None:
        residual_to_phi = np.zeros((grid.nx, grid.nx), dtype=complex)
    else:
        basis = np.asarray(basis, dtype=complex)
        applied = np.asarray(-grid.d2_x, dtype=complex) @ basis
        lhs = np.sqrt(grid.dx) * applied
        rhs_top = np.sqrt(grid.dx) * np.eye(grid.nx, dtype=complex)
        if config.subspace_ridge > 0.0:
            scale = max(float(np.linalg.norm(lhs, ord=2)), 1.0)
            regularization = (np.sqrt(config.subspace_ridge)
                              * scale
                              * np.eye(basis.shape[1], dtype=complex))
            lhs = np.vstack([lhs, regularization])
            rhs_top = np.vstack([
                rhs_top,
                np.zeros((basis.shape[1], grid.nx), dtype=complex),
            ])
        coeffs, *_ = np.linalg.lstsq(lhs, rhs_top, rcond=None)
        residual_to_phi = config.subspace_theta * (basis @ coeffs)

    return FastOperators(
        grid=grid,
        params=params,
        config=config,
        response_basis=response_basis,
        identity=identity,
        selectors=selectors,
        charge=charge,
        poisson=poisson,
        efield_from_phi=efield_from_phi,
        dx_phase=dx_phase,
        dv_phase=dv_phase,
        galerkin_residual_to_phi=residual_to_phi,
        stream_cache={},
        feedback_cache={},
    )


def base_stream_operator(ops: FastOperators, time: float) -> Array:
    key = round(float(time), 15)
    if key in ops.stream_cache:
        return ops.stream_cache[key]
    grid = ops.grid
    params = ops.params
    base_field = exact_field(grid, params, time)
    velocity = np.tile(np.asarray(grid.v), grid.nx)
    field = np.repeat(np.asarray(base_field.efield), grid.nv)
    operator = (
        -np.diag(velocity) @ ops.dx_phase
        -params.force_coupling * np.diag(field) @ ops.dv_phase
    )
    ops.stream_cache[key] = operator
    return operator


def field_feedback_operator(ops: FastOperators, time: float) -> Array:
    key = round(float(time), 15)
    if key in ops.feedback_cache:
        return ops.feedback_cache[key]
    grid = ops.grid
    params = ops.params
    base_f = exact_distribution(grid, params, time)
    dv_base = derivative_v(grid, base_f).reshape(-1)
    map_matrix = np.zeros((grid.nx * grid.nv, grid.nx), dtype=complex)
    for ix in range(grid.nx):
        rows = slice(ix * grid.nv, (ix + 1) * grid.nv)
        map_matrix[rows, ix] = dv_base[rows]
    operator = -params.force_coupling * map_matrix
    ops.feedback_cache[key] = operator
    return operator


def state_to_phi_map(ops: FastOperators, state_map: Array) -> Array:
    return ops.poisson @ ops.charge @ state_map


def state_to_efield_map(ops: FastOperators, state_map: Array) -> Array:
    return ops.efield_from_phi @ state_to_phi_map(ops, state_map)


def predicted_phi_map(ops: FastOperators, stage: float) -> Array:
    weights = rk38_weights(stage)
    result = np.zeros((ops.grid.nx, 4 * ops.grid.nx * ops.grid.nv),
                      dtype=complex)
    for weight, selector in zip(weights, ops.selectors):
        result = result + weight * state_to_phi_map(ops, selector)
    return result


def stage_efield_map(ops: FastOperators,
                     method: str,
                     stage_state_map: Array,
                     stage: float) -> Array:
    if method == "full":
        phi_map = state_to_phi_map(ops, stage_state_map)
    else:
        phi_pred = predicted_phi_map(ops, stage)
        if method == "cubic":
            phi_map = phi_pred
        elif method == "galerkin":
            residual_map = (
                ops.charge @ stage_state_map
                - np.asarray(-ops.grid.d2_x, dtype=complex) @ phi_pred
            )
            phi_map = phi_pred + ops.galerkin_residual_to_phi @ residual_map
        else:
            raise ValueError(f"unknown field method: {method}")
    return ops.efield_from_phi @ phi_map


def rhs_map(ops: FastOperators,
            time: float,
            state_map: Array,
            efield_map: Array,
            sigma: complex) -> Array:
    return (
        (base_stream_operator(ops, time) + sigma * ops.identity) @ state_map
        + field_feedback_operator(ops, time) @ efield_map
    )


def fast_rk38_history_matrix(ops: FastOperators,
                             method: str,
                             time: float,
                             sigma: complex) -> Array:
    dt = ops.config.dt
    s0, s1, s2, _s3 = ops.selectors

    k1 = rhs_map(ops,
                 time,
                 s0,
                 stage_efield_map(ops, method, s0, 0.0),
                 sigma)
    h2 = s0 + (dt / 3.0) * k1
    k2 = rhs_map(ops,
                 time + dt / 3.0,
                 h2,
                 stage_efield_map(ops, method, h2, 1.0 / 3.0),
                 sigma)
    h3 = s0 + dt * ((-1.0 / 3.0) * k1 + k2)
    k3 = rhs_map(ops,
                 time + 2.0 * dt / 3.0,
                 h3,
                 stage_efield_map(ops, method, h3, 2.0 / 3.0),
                 sigma)
    h4 = s0 + dt * (k1 - k2 + k3)
    k4 = rhs_map(ops,
                 time + dt,
                 h4,
                 stage_efield_map(ops, method, h4, 1.0),
                 sigma)
    h_next = s0 + (dt / 8.0) * (k1 + 3.0 * k2 + 3.0 * k3 + k4)
    return np.vstack([h_next, s0, s1, s2])


def fast_am4_history_matrix(ops: FastOperators,
                            time: float,
                            sigma: complex) -> Array:
    dt = ops.config.dt
    s0, s1, s2, s3 = ops.selectors
    g0 = rhs_map(ops, time, s0, state_to_efield_map(ops, s0), sigma)
    g1 = rhs_map(ops, time - dt, s1, state_to_efield_map(ops, s1), sigma)
    g2 = rhs_map(ops, time - 2.0 * dt, s2, state_to_efield_map(ops, s2),
                 sigma)
    g3 = rhs_map(ops, time - 3.0 * dt, s3, state_to_efield_map(ops, s3),
                 sigma)
    h_pred = s0 + (dt / 24.0) * (
        55.0 * g0 - 59.0 * g1 + 37.0 * g2 - 9.0 * g3)
    g_pred = rhs_map(ops,
                     time + dt,
                     h_pred,
                     state_to_efield_map(ops, h_pred),
                     sigma)
    h_next = s0 + (dt / 24.0) * (
        9.0 * g_pred + 19.0 * g0 - 5.0 * g1 + g2)
    return np.vstack([h_next, s0, s1, s2])


def fast_history_matrix(ops: FastOperators,
                        method: str,
                        time: float,
                        sigma: complex) -> Array:
    if method == "am4":
        return fast_am4_history_matrix(ops, time, sigma)
    return fast_rk38_history_matrix(ops, method, time, sigma)


def prewarm_fast_operator_caches(ops: FastOperators, time: float) -> None:
    dt = ops.config.dt
    stage_times = {
        time - 3.0 * dt,
        time - 2.0 * dt,
        time - dt,
        time,
        time + dt / 3.0,
        time + 2.0 * dt / 3.0,
        time + dt,
    }
    for stage_time in stage_times:
        base_stream_operator(ops, stage_time)
        field_feedback_operator(ops, stage_time)


@dataclass(frozen=True)
class MatrixFreeOperators:
    grid: object
    params: ModelParams
    config: RunConfig
    response_basis: ResponseBasis
    poisson: Array
    galerkin_residual_to_phi: Array
    base_efield_cache: dict[float, Array]
    base_dv_cache: dict[float, Array]


def build_matrix_free_operators(grid,
                                params: ModelParams,
                                config: RunConfig,
                                response_basis: ResponseBasis
                                ) -> MatrixFreeOperators:
    basis = orthonormal_field_basis(grid,
                                    response_basis,
                                    config.subspace_tolerance)
    if basis is None:
        residual_to_phi = np.zeros((grid.nx, grid.nx), dtype=complex)
    else:
        basis = np.asarray(basis, dtype=complex)
        applied = np.asarray(-grid.d2_x, dtype=complex) @ basis
        lhs = np.sqrt(grid.dx) * applied
        rhs_top = np.sqrt(grid.dx) * np.eye(grid.nx, dtype=complex)
        if config.subspace_ridge > 0.0:
            scale = max(float(np.linalg.norm(lhs, ord=2)), 1.0)
            regularization = (np.sqrt(config.subspace_ridge)
                              * scale
                              * np.eye(basis.shape[1], dtype=complex))
            lhs = np.vstack([lhs, regularization])
            rhs_top = np.vstack([
                rhs_top,
                np.zeros((basis.shape[1], grid.nx), dtype=complex),
            ])
        coeffs, *_ = np.linalg.lstsq(lhs, rhs_top, rcond=None)
        residual_to_phi = config.subspace_theta * (basis @ coeffs)
    return MatrixFreeOperators(grid=grid,
                               params=params,
                               config=config,
                               response_basis=response_basis,
                               poisson=poisson_inverse_matrix(grid).astype(
                                   complex),
                               galerkin_residual_to_phi=residual_to_phi,
                               base_efield_cache={},
                               base_dv_cache={})


def matrix_free_base_efield(ops: MatrixFreeOperators, time: float) -> Array:
    key = round(float(time), 15)
    if key not in ops.base_efield_cache:
        ops.base_efield_cache[key] = np.asarray(
            exact_field(ops.grid, ops.params, time).efield,
            dtype=complex,
        )
    return ops.base_efield_cache[key]


def matrix_free_base_dv(ops: MatrixFreeOperators, time: float) -> Array:
    key = round(float(time), 15)
    if key not in ops.base_dv_cache:
        base_f = exact_distribution(ops.grid, ops.params, time)
        ops.base_dv_cache[key] = np.asarray(derivative_v(ops.grid, base_f),
                                            dtype=complex)
    return ops.base_dv_cache[key]


def matrix_free_charge(ops: MatrixFreeOperators, h: Array) -> Array:
    charge = density(ops.grid, h)
    return np.asarray(charge - np.mean(charge), dtype=complex)


def matrix_free_phi(ops: MatrixFreeOperators, h: Array) -> Array:
    return ops.poisson @ matrix_free_charge(ops, h)


def matrix_free_efield_from_phi(ops: MatrixFreeOperators, phi: Array) -> Array:
    return -derivative_x(ops.grid, phi)


def matrix_free_field_delta(ops: MatrixFreeOperators,
                            method: str,
                            stage_h: Array,
                            phi_history: list[Array],
                            stage: float) -> Array:
    if method == "full":
        phi = matrix_free_phi(ops, stage_h)
    else:
        phi_pred = predicted_phi_from_history(phi_history, stage)
        if method == "cubic":
            phi = phi_pred
        elif method == "galerkin":
            residual = (
                matrix_free_charge(ops, stage_h)
                - np.asarray(-ops.grid.d2_x, dtype=complex) @ phi_pred
            )
            phi = phi_pred + ops.galerkin_residual_to_phi @ residual
        else:
            raise ValueError(f"unknown field method: {method}")
    return matrix_free_efield_from_phi(ops, phi)


def matrix_free_shifted_rhs(ops: MatrixFreeOperators,
                            stage_time: float,
                            h: Array,
                            efield_delta: Array,
                            sigma: complex) -> Array:
    grid = ops.grid
    params = ops.params
    base_efield = matrix_free_base_efield(ops, stage_time)
    base_dv = matrix_free_base_dv(ops, stage_time)
    return (
        -grid.v[None, :] * derivative_x(grid, h)
        -params.force_coupling
        * (
            base_efield[:, None] * derivative_v(grid, h)
            + efield_delta[:, None] * base_dv
        )
        + sigma * h
    )


def matrix_free_rk38_step_delta(ops: MatrixFreeOperators,
                                method: str,
                                time: float,
                                h_history: list[Array],
                                sigma: complex) -> Array:
    dt = ops.config.dt
    h0 = h_history[0]
    phi_history = [matrix_free_phi(ops, h) for h in h_history]

    f1 = matrix_free_field_delta(ops, method, h0, phi_history, 0.0)
    k1 = matrix_free_shifted_rhs(ops, time, h0, f1, sigma)

    h2 = h0 + (dt / 3.0) * k1
    f2 = matrix_free_field_delta(ops, method, h2, phi_history, 1.0 / 3.0)
    k2 = matrix_free_shifted_rhs(ops, time + dt / 3.0, h2, f2, sigma)

    h3 = h0 + dt * ((-1.0 / 3.0) * k1 + k2)
    f3 = matrix_free_field_delta(ops, method, h3, phi_history, 2.0 / 3.0)
    k3 = matrix_free_shifted_rhs(ops, time + 2.0 * dt / 3.0, h3, f3, sigma)

    h4 = h0 + dt * (k1 - k2 + k3)
    f4 = matrix_free_field_delta(ops, method, h4, phi_history, 1.0)
    k4 = matrix_free_shifted_rhs(ops, time + dt, h4, f4, sigma)

    return h0 + (dt / 8.0) * (k1 + 3.0 * k2 + 3.0 * k3 + k4)


def matrix_free_am4_step_delta(ops: MatrixFreeOperators,
                               time: float,
                               h_history: list[Array],
                               sigma: complex) -> Array:
    dt = ops.config.dt
    rhs_history = []
    for offset, h in zip((0, -1, -2, -3), h_history):
        history_time = time + offset * dt
        phi = matrix_free_phi(ops, h)
        efield = matrix_free_efield_from_phi(ops, phi)
        rhs_history.append(
            matrix_free_shifted_rhs(ops, history_time, h, efield, sigma))
    g_n, g_nm1, g_nm2, g_nm3 = rhs_history
    h_pred = h_history[0] + (dt / 24.0) * (
        55.0 * g_n - 59.0 * g_nm1 + 37.0 * g_nm2 - 9.0 * g_nm3)
    phi_pred = matrix_free_phi(ops, h_pred)
    rhs_pred = matrix_free_shifted_rhs(
        ops,
        time + dt,
        h_pred,
        matrix_free_efield_from_phi(ops, phi_pred),
        sigma,
    )
    return h_history[0] + (dt / 24.0) * (
        9.0 * rhs_pred + 19.0 * g_n - 5.0 * g_nm1 + g_nm2)


def matrix_free_history_image(ops: MatrixFreeOperators,
                              method: str,
                              time: float,
                              vector: Array,
                              sigma: complex) -> Array:
    shape = (ops.grid.nx, ops.grid.nv)
    histories = unpack_history(vector, shape)
    if method == "am4":
        h_next = matrix_free_am4_step_delta(ops, time, histories, sigma)
    else:
        h_next = matrix_free_rk38_step_delta(ops,
                                             method,
                                             time,
                                             histories,
                                             sigma)
    return np.concatenate([
        h_next.ravel(),
        histories[0].ravel(),
        histories[1].ravel(),
        histories[2].ravel(),
    ])


def prewarm_matrix_free_operator_caches(ops: MatrixFreeOperators,
                                        time: float) -> None:
    dt = ops.config.dt
    stage_times = {
        time - 3.0 * dt,
        time - 2.0 * dt,
        time - dt,
        time,
        time + dt / 3.0,
        time + 2.0 * dt / 3.0,
        time + dt,
    }
    for stage_time in stage_times:
        matrix_free_base_efield(ops, stage_time)
        matrix_free_base_dv(ops, stage_time)


def shifted_linear_rhs(grid,
                       params: ModelParams,
                       stage_time: float,
                       h: Array,
                       efield_delta: Array,
                       sigma: complex) -> Array:
    base_f = exact_distribution(grid, params, stage_time)
    base_field = exact_field(grid, params, stage_time)
    return (
        -grid.v[None, :] * derivative_x(grid, h)
        -params.force_coupling
        * (
            base_field.efield[:, None] * derivative_v(grid, h)
            + efield_delta[:, None] * derivative_v(grid, base_f)
        )
        + sigma * h
    )


def predicted_phi_from_history(phi_history: list[Array], stage: float) -> Array:
    weights = rk38_weights(stage)
    result = np.zeros_like(phi_history[0], dtype=complex)
    for weight, phi in zip(weights, phi_history):
        result = result + weight * phi
    return result


def field_delta(grid,
                method: str,
                config: RunConfig,
                response_basis: ResponseBasis,
                stage_h: Array,
                phi_history: list[Array],
                stage: float) -> FieldState:
    if method == "full":
        phi, charge = poisson_delta(grid, stage_h)
    else:
        phi_pred = predicted_phi_from_history(phi_history, stage)
        charge = density(grid, stage_h)
        charge = charge - np.mean(charge)
        if method == "cubic":
            phi = phi_pred
        elif method == "galerkin":
            phi_delta = residual_minimizing_poisson_correction(
                grid,
                phi_pred,
                charge,
                response_basis,
                config,
            )
            phi = phi_pred + phi_delta
        else:
            raise ValueError(f"unknown field method: {method}")
    return FieldState(phi=phi,
                      efield=-derivative_x(grid, phi),
                      density=density(grid, stage_h),
                      charge=charge)


def rk38_step_delta(grid,
                    params: ModelParams,
                    config: RunConfig,
                    response_basis: ResponseBasis,
                    method: str,
                    time: float,
                    h_history: list[Array],
                    sigma: complex) -> Array:
    h0 = h_history[0]
    phi_history = [poisson_delta(grid, h)[0] for h in h_history]

    f1 = field_delta(grid, method, config, response_basis, h0, phi_history, 0.0)
    k1 = shifted_linear_rhs(grid, params, time, h0, f1.efield, sigma)

    t2 = time + config.dt / 3.0
    h2 = h0 + (config.dt / 3.0) * k1
    f2 = field_delta(grid, method, config, response_basis, h2, phi_history,
                     1.0 / 3.0)
    k2 = shifted_linear_rhs(grid, params, t2, h2, f2.efield, sigma)

    t3 = time + 2.0 * config.dt / 3.0
    h3 = h0 + config.dt * ((-1.0 / 3.0) * k1 + k2)
    f3 = field_delta(grid, method, config, response_basis, h3, phi_history,
                     2.0 / 3.0)
    k3 = shifted_linear_rhs(grid, params, t3, h3, f3.efield, sigma)

    t4 = time + config.dt
    h4 = h0 + config.dt * (k1 - k2 + k3)
    f4 = field_delta(grid, method, config, response_basis, h4, phi_history, 1.0)
    k4 = shifted_linear_rhs(grid, params, t4, h4, f4.efield, sigma)

    return h0 + (config.dt / 8.0) * (k1 + 3.0 * k2 + 3.0 * k3 + k4)


def am4_step_delta(grid,
                   params: ModelParams,
                   config: RunConfig,
                   time: float,
                   h_history: list[Array],
                   sigma: complex) -> Array:
    rhs_history = []
    for offset, h in zip((0, -1, -2, -3), h_history):
        history_time = time + offset * config.dt
        phi, _charge = poisson_delta(grid, h)
        efield = -derivative_x(grid, phi)
        rhs_history.append(
            shifted_linear_rhs(grid, params, history_time, h, efield, sigma))
    g_n, g_nm1, g_nm2, g_nm3 = rhs_history
    h_pred = h_history[0] + (config.dt / 24.0) * (
        55.0 * g_n - 59.0 * g_nm1 + 37.0 * g_nm2 - 9.0 * g_nm3)
    phi_pred, _charge_pred = poisson_delta(grid, h_pred)
    rhs_pred = shifted_linear_rhs(grid,
                                  params,
                                  time + config.dt,
                                  h_pred,
                                  -derivative_x(grid, phi_pred),
                                  sigma)
    return h_history[0] + (config.dt / 24.0) * (
        9.0 * rhs_pred + 19.0 * g_n - 5.0 * g_nm1 + g_nm2)


def unpack_history(vector: Array, shape: tuple[int, int]) -> list[Array]:
    size = shape[0] * shape[1]
    return [
        vector[i * size:(i + 1) * size].reshape(shape)
        for i in range(4)
    ]


def one_step_history_image(grid,
                           params: ModelParams,
                           config: RunConfig,
                           response_basis: ResponseBasis,
                           method: str,
                           time: float,
                           vector: Array,
                           sigma: complex) -> Array:
    shape = (grid.nx, grid.nv)
    histories = unpack_history(vector, shape)
    if method == "am4":
        h_next = am4_step_delta(grid, params, config, time, histories, sigma)
    else:
        h_next = rk38_step_delta(grid,
                                 params,
                                 config,
                                 response_basis,
                                 method,
                                 time,
                                 histories,
                                 sigma)
    return np.concatenate([
        h_next.ravel(),
        histories[0].ravel(),
        histories[1].ravel(),
        histories[2].ravel(),
    ])


def dense_history_matrix(grid,
                         params: ModelParams,
                         config: RunConfig,
                         response_basis: ResponseBasis,
                         method: str,
                         time: float,
                         sigma: complex) -> Array:
    dimension = 4 * grid.nx * grid.nv
    matrix = np.empty((dimension, dimension), dtype=complex)
    basis = np.zeros(dimension, dtype=complex)
    for column in range(dimension):
        basis[column] = 1.0
        matrix[:, column] = one_step_history_image(
            grid, params, config, response_basis, method, time, basis, sigma)
        basis[column] = 0.0
    return matrix


def spectral_radius(grid,
                    params: ModelParams,
                    config: RunConfig,
                    response_basis: ResponseBasis,
                    method: str,
                    time: float,
                    z: complex) -> float:
    sigma = z / config.dt
    matrix = dense_history_matrix(grid,
                                  params,
                                  config,
                                  response_basis,
                                  method,
                                  time,
                                  sigma)
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def fast_spectral_radius(ops: FastOperators,
                         method: str,
                         time: float,
                         z: complex) -> float:
    sigma = z / ops.config.dt
    matrix = fast_history_matrix(ops, method, time, sigma)
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def matrix_free_spectral_radius(ops: MatrixFreeOperators,
                                method: str,
                                time: float,
                                z: complex,
                                eigs_k: int,
                                eigs_tol: float,
                                eigs_maxiter: int,
                                power_iterations: int) -> float:
    from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigs

    sigma = z / ops.config.dt
    dimension = 4 * ops.grid.nx * ops.grid.nv

    def matvec(vector: Array) -> Array:
        return matrix_free_history_image(ops, method, time, vector, sigma)

    operator = LinearOperator((dimension, dimension),
                              matvec=matvec,
                              dtype=np.dtype(complex))
    k = min(max(eigs_k, 1), max(dimension - 2, 1))
    try:
        values = eigs(operator,
                      k=k,
                      which="LM",
                      return_eigenvectors=False,
                      tol=eigs_tol,
                      maxiter=eigs_maxiter)
    except ArpackNoConvergence as exc:
        if exc.eigenvalues is None or len(exc.eigenvalues) == 0:
            return power_iteration_radius(operator,
                                          dimension,
                                          max(power_iterations, 1))
        values = exc.eigenvalues
    return float(np.max(np.abs(values)))


def power_iteration_radius(operator: object,
                           dimension: int,
                           iterations: int) -> float:
    rng = np.random.default_rng(12345)
    vector = (
        rng.standard_normal(dimension)
        + 1j * rng.standard_normal(dimension)
    )
    vector = vector / np.linalg.norm(vector)
    radius = 0.0
    for _ in range(iterations):
        image = operator.matvec(vector)
        norm = np.linalg.norm(image)
        if not np.isfinite(norm) or norm == 0.0:
            return float(norm)
        vector = image / norm
        radius = norm
    return float(radius)


def matrix_free_power_radius(ops: MatrixFreeOperators,
                             method: str,
                             time: float,
                             z: complex,
                             iterations: int) -> float:
    sigma = z / ops.config.dt
    dimension = 4 * ops.grid.nx * ops.grid.nv
    rng = np.random.default_rng(12345)
    vector = (
        rng.standard_normal(dimension)
        + 1j * rng.standard_normal(dimension)
    )
    vector = vector / np.linalg.norm(vector)
    radius = 0.0
    for _ in range(max(iterations, 1)):
        image = matrix_free_history_image(ops, method, time, vector, sigma)
        norm = np.linalg.norm(image)
        if not np.isfinite(norm) or norm == 0.0:
            return float(norm)
        vector = image / norm
        radius = norm
    return float(radius)


@dataclass(frozen=True)
class SpectrumContext:
    grid: object
    params: ModelParams
    run_config: RunConfig
    response_basis: ResponseBasis
    fast_ops: FastOperators | None
    matrix_free_ops: MatrixFreeOperators | None


def build_spectrum_context(config: Config) -> SpectrumContext:
    grid = make_grid(config.nx, config.nv, config.vmax)
    params = ModelParams(force_coupling=config.force_coupling,
                         density_amp=config.density_amp,
                         flow_amp=config.flow_amp,
                         temp_amp=config.temp_amp,
                         ripple_amp=config.ripple_amp)
    run_config = RunConfig(dt=config.dt,
                           tfinal=config.dt,
                           predictor="cubic",
                           startup="exact",
                           subspace_rank=config.subspace_rank,
                           subspace_ridge=config.subspace_ridge,
                           subspace_tolerance=config.subspace_tolerance,
                           subspace_theta=config.subspace_theta)
    response_basis = build_response_basis(grid, params, run_config,
                                          config.snapshot_time)
    print(f"frozen response basis rank={len(response_basis.fields)}", flush=True)
    fast_ops = None
    matrix_free_ops = None
    if config.spectrum_method in ("eigs", "power"):
        matrix_free_ops = build_matrix_free_operators(grid,
                                                      params,
                                                      run_config,
                                                      response_basis)
        prewarm_matrix_free_operator_caches(matrix_free_ops,
                                            config.snapshot_time)
        if config.spectrum_method == "eigs":
            print("using matrix-free Arnoldi spectral radius", flush=True)
            print(f"eigs k={config.eigs_k}, tol={config.eigs_tol:g}, "
                  f"maxiter={config.eigs_maxiter}", flush=True)
        else:
            print("using matrix-free power spectral-radius estimate",
                  flush=True)
            print(f"power iterations={config.power_iterations}", flush=True)
        if config.workers > 1:
            print(f"using {config.workers} worker threads", flush=True)
    elif config.fast:
        fast_ops = build_fast_operators(grid, params, run_config,
                                        response_basis)
        prewarm_fast_operator_caches(fast_ops, config.snapshot_time)
        print("using fast dense operator assembly", flush=True)
        if config.workers > 1:
            print(f"using {config.workers} worker threads", flush=True)

    return SpectrumContext(grid=grid,
                           params=params,
                           run_config=run_config,
                           response_basis=response_basis,
                           fast_ops=fast_ops,
                           matrix_free_ops=matrix_free_ops)


def context_spectral_radius(context: SpectrumContext,
                            config: Config,
                            method: str,
                            z: complex) -> float:
    if context.matrix_free_ops is not None:
        if config.spectrum_method == "power":
            return matrix_free_power_radius(context.matrix_free_ops,
                                            method,
                                            config.snapshot_time,
                                            z,
                                            config.power_iterations)
        return matrix_free_spectral_radius(
            context.matrix_free_ops,
            method,
            config.snapshot_time,
            z,
            config.eigs_k,
            config.eigs_tol,
            config.eigs_maxiter,
            config.power_iterations,
        )
    if context.fast_ops is not None:
        return fast_spectral_radius(context.fast_ops,
                                    method,
                                    config.snapshot_time,
                                    z)
    return spectral_radius(context.grid,
                           context.params,
                           context.run_config,
                           context.response_basis,
                           method,
                           config.snapshot_time,
                           z)


def ray_box_radius(config: Config, theta: float) -> float:
    direction_x = np.cos(theta)
    direction_y = np.sin(theta)
    candidates = []
    if direction_x > 1.0e-14:
        candidates.append(config.real_max / direction_x)
    elif direction_x < -1.0e-14:
        candidates.append(config.real_min / direction_x)
    if direction_y > 1.0e-14:
        candidates.append(config.imag_max / direction_y)
    elif direction_y < -1.0e-14:
        candidates.append(config.imag_min / direction_y)
    positive = [value for value in candidates if value > 0.0]
    if not positive:
        return 0.0
    return float(min(positive))


def boundary_radius_for_ray(context: SpectrumContext,
                            config: Config,
                            method: str,
                            theta: float,
                            rho_cache: dict[tuple[str, float, float], float]
                            ) -> tuple[float, float, bool]:
    direction = np.cos(theta) + 1j * np.sin(theta)
    r_limit = (
        config.boundary_rmax
        if config.boundary_rmax > 0.0
        else ray_box_radius(config, theta)
    )
    if r_limit <= 0.0:
        return 0.0, np.nan, True

    def rho_at(radius: float) -> float:
        z = radius * direction
        key = (method, round(float(np.real(z)), 12),
               round(float(np.imag(z)), 12))
        if key not in rho_cache:
            rho_cache[key] = context_spectral_radius(context,
                                                     config,
                                                     method,
                                                     z)
        return rho_cache[key]

    rho_zero = rho_at(0.0)
    if rho_zero > 1.0 + config.boundary_rho_tol:
        return 0.0, rho_zero, False

    samples = max(config.boundary_samples, 2)
    radii = np.linspace(0.0, r_limit, samples)
    left = 0.0
    right = r_limit
    right_rho = np.nan
    clipped = True
    for radius in radii[1:]:
        rho = rho_at(float(radius))
        if rho > 1.0 + config.boundary_rho_tol:
            right = float(radius)
            right_rho = rho
            clipped = False
            break
        left = float(radius)
        right_rho = rho

    if clipped:
        return r_limit, right_rho, True

    left_rho = rho_at(left)
    for _ in range(max(config.boundary_bisections, 0)):
        mid = 0.5 * (left + right)
        rho = rho_at(mid)
        if rho <= 1.0 + config.boundary_rho_tol:
            left = mid
            left_rho = rho
        else:
            right = mid
            right_rho = rho
    return left, left_rho, False


def scan_boundary(config: Config, context: SpectrumContext) -> dict[str, Array]:
    angles = np.linspace(-np.pi, np.pi, config.boundary_angles,
                         endpoint=False)
    data: dict[str, Array] = {
        "boundary_mode": np.asarray([1.0]),
        "theta": angles,
    }
    rho_cache: dict[tuple[str, float, float], float] = {}
    for method_index, method in enumerate(config.methods, start=1):
        print(f"[{method_index}/{len(config.methods)}] {method} boundary",
              flush=True)

        def compute_angle(index: int) -> tuple[int, float, float, bool]:
            radius, rho, clipped = boundary_radius_for_ray(
                context,
                config,
                method,
                float(angles[index]),
                rho_cache,
            )
            return index, radius, rho, clipped

        radius_values = np.empty_like(angles, dtype=float)
        rho_values = np.empty_like(angles, dtype=float)
        clipped_values = np.zeros_like(angles, dtype=bool)
        if config.workers > 1:
            with ThreadPoolExecutor(max_workers=config.workers) as executor:
                futures = [
                    executor.submit(compute_angle, index)
                    for index in range(len(angles))
                ]
                completed = 0
                for future in as_completed(futures):
                    index, radius, rho, clipped = future.result()
                    radius_values[index] = radius
                    rho_values[index] = rho
                    clipped_values[index] = clipped
                    completed += 1
                    if completed == 1 or completed % max(len(angles) // 8, 1) == 0:
                        print(f"    angles done {completed}/{len(angles)}",
                              flush=True)
        else:
            for index in range(len(angles)):
                if index % max(len(angles) // 8, 1) == 0:
                    print(f"    angle {index + 1}/{len(angles)}", flush=True)
                _, radius, rho, clipped = compute_angle(index)
                radius_values[index] = radius
                rho_values[index] = rho
                clipped_values[index] = clipped

        data[f"{method}_radius"] = radius_values
        data[f"{method}_rho"] = rho_values
        data[f"{method}_clipped"] = clipped_values
        data[f"{method}_x"] = radius_values * np.cos(angles)
        data[f"{method}_y"] = radius_values * np.sin(angles)
    return data


def scan(config: Config) -> dict[str, Array]:
    context = build_spectrum_context(config)
    if config.scan_mode == "boundary":
        return scan_boundary(config, context)

    real = np.linspace(config.real_min, config.real_max, config.grid)
    imag = np.linspace(config.imag_min, config.imag_max, config.grid)
    x, y = np.meshgrid(real, imag)
    z_grid = x + 1j * y
    methods = config.methods
    radii = {method: np.empty(z_grid.shape, dtype=float) for method in methods}
    for method_index, method in enumerate(methods, start=1):
        print(f"[{method_index}/{len(methods)}] {method}", flush=True)
        def compute_row(row: int) -> tuple[int, Array]:
            values = np.empty(config.grid, dtype=float)
            for col in range(config.grid):
                values[col] = context_spectral_radius(context,
                                                      config,
                                                      method,
                                                      z_grid[row, col])
            return row, values

        if ((context.fast_ops is not None or context.matrix_free_ops is not None)
                and config.workers > 1):
            with ThreadPoolExecutor(max_workers=config.workers) as executor:
                futures = [
                    executor.submit(compute_row, row)
                    for row in range(config.grid)
                ]
                completed = 0
                for future in as_completed(futures):
                    row, values = future.result()
                    radii[method][row, :] = values
                    completed += 1
                    if completed == 1 or completed % max(config.grid // 8, 1) == 0:
                        print(f"    rows done {completed}/{config.grid}",
                              flush=True)
        else:
            for row in range(config.grid):
                if row % max(config.grid // 8, 1) == 0:
                    print(f"    row {row + 1}/{config.grid}", flush=True)
                row_index, values = compute_row(row)
                radii[method][row_index, :] = values
    return {"x": x, "y": y, **radii}


def stable_area(radius: Array, config: Config) -> float:
    dx = (config.real_max - config.real_min) / max(config.grid - 1, 1)
    dy = (config.imag_max - config.imag_min) / max(config.grid - 1, 1)
    return float(np.count_nonzero(radius <= 1.0) * dx * dy)


def boundary_area(data: dict[str, Array], method: str) -> float:
    x = np.asarray(data[f"{method}_x"], dtype=float)
    y = np.asarray(data[f"{method}_y"], dtype=float)
    if len(x) < 3:
        return 0.0
    return float(0.5 * abs(np.dot(x, np.roll(y, -1))
                           - np.dot(y, np.roll(x, -1))))


def write_json(path: str, config: Config, data: dict[str, Array]) -> None:
    if config.scan_mode == "boundary":
        summary = {
            method: {
                "boundary_area": boundary_area(data, method),
                "max_boundary_radius": float(np.max(data[f"{method}_radius"])),
                "max_boundary_rho": float(np.nanmax(data[f"{method}_rho"])),
                "clipped_rays": int(np.count_nonzero(
                    data[f"{method}_clipped"])),
            }
            for method in config.methods
        }
    else:
        summary = {
            method: {
                "stable_area": stable_area(data[method], config),
                "max_radius": float(np.max(data[method])),
            }
            for method in config.methods
        }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"config": asdict(config), "summary": summary},
                  handle,
                  indent=2)


def plot(path: str, config: Config, data: dict[str, Array]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    method_titles = {
        "full": "full RK4",
        "am4": "AB4 + AM4 PECE",
        "cubic": "cubic field predictor",
        "galerkin": f"actual frozen-basis Galerkin r={config.subspace_rank}",
    }
    methods = [(method, method_titles[method]) for method in config.methods]
    n_methods = len(methods)
    if n_methods == 1:
        nrows, ncols = 1, 1
    elif n_methods == 2:
        nrows, ncols = 1, 2
    else:
        nrows, ncols = 2, int(np.ceil(n_methods / 2))
    fig, axes = plt.subplots(nrows,
                             ncols,
                             figsize=(5.7 * ncols, 4.5 * nrows),
                             constrained_layout=True)
    axes_flat = np.atleast_1d(axes).ravel()
    if config.scan_mode == "boundary":
        for axis, (key, title) in zip(axes_flat, methods):
            x = data[f"{key}_x"]
            y = data[f"{key}_y"]
            clipped = data[f"{key}_clipped"]
            closed_x = np.concatenate([x, x[:1]])
            closed_y = np.concatenate([y, y[:1]])
            axis.fill(closed_x, closed_y, color="#b7e4b0", alpha=0.65)
            axis.plot(closed_x, closed_y, color="#d62728", linewidth=1.4)
            if np.any(clipped):
                axis.scatter(x[clipped],
                             y[clipped],
                             s=12,
                             color="#444444",
                             label="box clipped")
                axis.legend(loc="best", fontsize=8)
            axis.axhline(0.0, color="#777777", linewidth=0.8)
            axis.axvline(0.0, color="#777777", linewidth=0.8)
            axis.set_xlim(config.real_min, config.real_max)
            axis.set_ylim(config.imag_min, config.imag_max)
            axis.set_aspect("equal", adjustable="box")
            axis.set_title(
                f"{title}\narea~{boundary_area(data, key):.2f}, "
                f"max r={np.max(data[f'{key}_radius']):.2f}"
            )
            axis.set_xlabel(r"$\mathrm{Re}(z)$")
            axis.set_ylabel(r"$\mathrm{Im}(z)$")
            axis.grid(True, alpha=0.25)
        for axis in axes_flat[n_methods:]:
            axis.axis("off")
        fig.suptitle(
            "Frozen-basis shifted-operator stability boundary "
            r"($\rho=1$ ray tracing)"
            "\n"
            + rf"$A_z=A_{{MMS}}+z/\Delta t\,I$, "
            + rf"$N_x={config.nx}$, $N_v={config.nv}$, "
            + rf"$\Delta t={config.dt}$",
            fontsize=13,
        )
        fig.savefig(path, dpi=180)
        plt.close(fig)
        return

    stable_cmap = ListedColormap(["#ffffff", "#b7e4b0"])
    for axis, (key, title) in zip(axes_flat, methods):
        radius = data[key]
        stable = radius <= 1.0
        image = axis.imshow(stable.astype(float),
                            origin="lower",
                            extent=[
                                config.real_min,
                                config.real_max,
                                config.imag_min,
                                config.imag_max,
                            ],
                            aspect="auto",
                            cmap=stable_cmap,
                            vmin=0.0,
                            vmax=1.0,
                            alpha=0.92)
        axis.contour(data["x"], data["y"], radius, levels=[1.0],
                     colors="#d62728", linewidths=1.1)
        axis.axhline(0.0, color="#777777", linewidth=0.8)
        axis.axvline(0.0, color="#777777", linewidth=0.8)
        axis.set_title(
            f"{title}\narea={stable_area(radius, config):.2f}, "
            f"max rho={np.max(radius):.2e}"
        )
        axis.set_xlabel(r"$\mathrm{Re}(z)$")
        axis.set_ylabel(r"$\mathrm{Im}(z)$")
        axis.grid(True, alpha=0.25)
        colorbar = fig.colorbar(image, ax=axis, ticks=[0, 1],
                                label="stable mask")
        colorbar.ax.set_yticklabels(["unstable", "stable"])
    for axis in axes_flat[n_methods:]:
        axis.axis("off")
    fig.suptitle(
        "Frozen-basis shifted-operator stability using actual RK-Galerkin "
        "stage correction\n"
        + rf"$A_z=A_{{MMS}}+z/\Delta t\,I$, "
        + rf"$N_x={config.nx}$, $N_v={config.nv}$, "
        + rf"$\Delta t={config.dt}$",
        fontsize=13,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=4)
    parser.add_argument("--nv", type=int, default=6)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.025)
    parser.add_argument("--snapshot-time", type=float, default=1.0)
    parser.add_argument("--real-min", type=float, default=-4.0)
    parser.add_argument("--real-max", type=float, default=1.0)
    parser.add_argument("--imag-min", type=float, default=-4.0)
    parser.add_argument("--imag-max", type=float, default=4.0)
    parser.add_argument("--grid", type=int, default=24)
    parser.add_argument("--force-coupling", type=float, default=1.0)
    parser.add_argument("--density-amp", type=float, default=0.32)
    parser.add_argument("--flow-amp", type=float, default=0.42)
    parser.add_argument("--temp-amp", type=float, default=0.28)
    parser.add_argument("--ripple-amp", type=float, default=0.18)
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--subspace-ridge", type=float, default=1.0e-10)
    parser.add_argument("--subspace-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--subspace-theta", type=float, default=1.0)
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--spectrum-method",
                        choices=("dense", "eigs", "power"),
                        default="dense")
    parser.add_argument("--eigs-k", type=int, default=4)
    parser.add_argument("--eigs-tol", type=float, default=1.0e-6)
    parser.add_argument("--eigs-maxiter", type=int, default=400)
    parser.add_argument("--methods",
                        default="full,am4,cubic,galerkin",
                        help="Comma-separated subset of full,am4,cubic,galerkin")
    parser.add_argument("--scan-mode",
                        choices=("grid", "boundary"),
                        default="grid")
    parser.add_argument("--boundary-angles", type=int, default=96)
    parser.add_argument("--boundary-samples", type=int, default=10)
    parser.add_argument("--boundary-bisections", type=int, default=12)
    parser.add_argument(
        "--boundary-rmax",
        type=float,
        default=0.0,
        help="Ray length cap. Use 0 to clip rays at the plot box.",
    )
    parser.add_argument("--boundary-rho-tol", type=float, default=1.0e-3)
    parser.add_argument("--power-iterations", type=int, default=80)
    parser.add_argument(
        "--output",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "vlasov_poisson_frozen_basis_shifted_stability.json",
    )
    parser.add_argument(
        "--plot",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "vlasov_poisson_frozen_basis_shifted_stability.png",
    )
    return parser


def parse_methods(value: str) -> tuple[str, ...]:
    allowed = ("full", "am4", "cubic", "galerkin")
    methods = tuple(part.strip() for part in value.split(",") if part.strip())
    if not methods:
        raise ValueError("--methods must contain at least one method")
    unknown = [method for method in methods if method not in allowed]
    if unknown:
        raise ValueError(f"unknown methods: {', '.join(unknown)}")
    return methods


def main() -> None:
    args = build_parser().parse_args()
    methods = parse_methods(args.methods)
    config = Config(nx=args.nx,
                    nv=args.nv,
                    vmax=args.vmax,
                    dt=args.dt,
                    snapshot_time=args.snapshot_time,
                    real_min=args.real_min,
                    real_max=args.real_max,
                    imag_min=args.imag_min,
                    imag_max=args.imag_max,
                    grid=args.grid,
                    force_coupling=args.force_coupling,
                    density_amp=args.density_amp,
                    flow_amp=args.flow_amp,
                    temp_amp=args.temp_amp,
                    ripple_amp=args.ripple_amp,
                    subspace_rank=args.subspace_rank,
                    subspace_ridge=args.subspace_ridge,
                    subspace_tolerance=args.subspace_tolerance,
                    subspace_theta=args.subspace_theta,
                    fast=args.fast,
                    workers=max(args.workers, 1),
                    spectrum_method=args.spectrum_method,
                    eigs_k=max(args.eigs_k, 1),
                    eigs_tol=args.eigs_tol,
                    eigs_maxiter=args.eigs_maxiter,
                    methods=methods,
                    scan_mode=args.scan_mode,
                    boundary_angles=max(args.boundary_angles, 4),
                    boundary_samples=max(args.boundary_samples, 2),
                    boundary_bisections=max(args.boundary_bisections, 0),
                    boundary_rmax=args.boundary_rmax,
                    boundary_rho_tol=args.boundary_rho_tol,
                    power_iterations=max(args.power_iterations, 1))
    data = scan(config)
    write_json(args.output, config, data)
    plot(args.plot, config, data)
    print(args.output)
    print(args.plot)
    for method in config.methods:
        if config.scan_mode == "boundary":
            print(f"{method:8s} boundary_area={boundary_area(data, method):.6g} "
                  f"max_r={np.max(data[f'{method}_radius']):.6g} "
                  f"clipped={np.count_nonzero(data[f'{method}_clipped'])}")
        else:
            print(f"{method:8s} stable_area={stable_area(data[method], config):.6g} "
                  f"max_rho={np.max(data[method]):.6e}")


if __name__ == "__main__":
    main()
