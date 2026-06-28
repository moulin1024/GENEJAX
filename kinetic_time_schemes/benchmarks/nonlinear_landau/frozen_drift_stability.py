"""Matrix-free FFT Krylov stability for nonlinear Landau damping."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as onp

from ...array_backend import asnumpy, get_backend_name, np, set_backend, to_scalar
from .frozen_spectrum import (
    PREDICTOR_ORDER,
    generate_snapshot,
    make_grid,
    project_dealiased_2d,
    project_dealiased_x,
)


@dataclass(frozen=True)
class Config:
    nx: int
    nv: int
    k_wave: float
    vmax: float
    alpha: float
    dt: float
    snapshot_time: float
    predictor: str
    subspace_rank: int
    basis_tolerance: float
    response_theta: float
    response_ridge: float
    real_min: float
    real_max: float
    imag_min: float
    imag_max: float
    grid: int
    methods: tuple[str, ...]
    spectrum_method: str
    power_iterations: int
    arnoldi_dim: int
    arnoldi_tol: float
    scan_mode: str
    adaptive_base: int
    adaptive_rounds: int
    boundary_tolerance: float
    refine_band: float
    origin_fallback_cells: int


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def derivative_x(grid, value):
    value = project_dealiased_2d(grid, value)
    value_hat = np.fft.fft(value, axis=0)
    return project_dealiased_2d(
        grid,
        np.fft.ifft(1j * grid.kx[:, None] * value_hat, axis=0),
    )


def derivative_v(grid, value):
    value = project_dealiased_2d(grid, value)
    value_hat = np.fft.fft(value, axis=1)
    return project_dealiased_2d(
        grid,
        np.fft.ifft(1j * grid.kv[None, :] * value_hat, axis=1),
    )


def derivative_x_vector(grid, value):
    value = project_dealiased_x(grid, value)
    value_hat = np.fft.fft(value)
    return project_dealiased_x(grid, np.fft.ifft(1j * grid.kx * value_hat))


def charge_delta(grid, h):
    h = project_dealiased_2d(grid, h)
    charge = -grid.dv * np.sum(h, axis=1)
    return project_dealiased_x(grid, charge - np.mean(charge))


def efield_delta(grid, h):
    charge = charge_delta(grid, h)
    charge_hat = np.fft.fft(charge)
    e_hat = np.zeros_like(charge_hat, dtype=complex)
    nonzero = np.abs(grid.kx) > 1.0e-14
    e_hat[nonzero] = charge_hat[nonzero] / (1j * grid.kx[nonzero])
    return project_dealiased_x(grid, np.fft.ifft(e_hat))


def predictor_weights(stage: float):
    nodes = np.asarray([0.0, -1.0, -2.0, -3.0])
    weights = np.ones(4, dtype=float)
    for i, node_i in enumerate(nodes):
        for j, node_j in enumerate(nodes):
            if i != j:
                weights[i] *= (stage - node_j) / (node_i - node_j)
    return weights


def predicted_efield(efield_history: list[object], stage: float):
    result = np.zeros_like(efield_history[0], dtype=complex)
    for weight, value in zip(predictor_weights(stage), efield_history):
        result = result + weight * value
    return value


def weighted_orthonormal_basis(vectors: list[object],
                               weight: float,
                               tolerance: float):
    basis = []
    for vector_in in vectors:
        vector = np.asarray(vector_in, dtype=complex)
        vector = vector - np.mean(vector)
        for previous in basis:
            vector = vector - weight * np.vdot(previous, vector) * previous
        norm = math.sqrt(max(to_scalar((weight * np.vdot(vector, vector)).real),
                             0.0))
        if norm > tolerance:
            basis.append(vector / norm)
    if not basis:
        return None
    return np.column_stack(basis)


def residual_minimizing_field_correction(grid,
                                         field_basis: list[object],
                                         e_pred,
                                         stage_charge,
                                         ridge: float,
                                         tolerance: float):
    basis = weighted_orthonormal_basis(field_basis, grid.dx, tolerance)
    if basis is None:
        return np.zeros_like(e_pred, dtype=complex)
    applied = np.column_stack([
        derivative_x_vector(grid, basis[:, j])
        for j in range(basis.shape[1])
    ])
    e_pred = project_dealiased_x(grid, e_pred)
    stage_charge = project_dealiased_x(grid, stage_charge)
    residual = stage_charge - derivative_x_vector(grid, e_pred)
    lhs = math.sqrt(grid.dx) * applied
    rhs = math.sqrt(grid.dx) * residual
    if ridge > 0.0:
        scale = max(to_scalar(np.linalg.norm(lhs, ord=2)), 1.0)
        lhs = np.vstack([
            lhs,
            math.sqrt(ridge) * scale * np.eye(basis.shape[1], dtype=complex),
        ])
        rhs = np.concatenate([rhs, np.zeros(basis.shape[1], dtype=complex)])
    coeffs, *_ = np.linalg.lstsq(lhs, rhs, rcond=None)
    return basis @ coeffs


def shifted_linear_rhs(grid,
                       base_f,
                       base_efield,
                       h,
                       e_delta,
                       sigma: complex):
    base_f = project_dealiased_2d(grid, base_f)
    base_efield = project_dealiased_x(grid, base_efield)
    h = project_dealiased_2d(grid, h)
    e_delta = project_dealiased_x(grid, e_delta)
    rhs = (
        -grid.v[None, :] * derivative_x(grid, h)
        + base_efield[:, None] * derivative_v(grid, h)
        + e_delta[:, None] * derivative_v(grid, base_f)
        + sigma * h
    )
    return project_dealiased_2d(grid, rhs)


def stage_efield(grid,
                 snapshot,
                 method: str,
                 h_stage,
                 e_history: list[object],
                 stage: float,
                 config: Config):
    if method == "full":
        return efield_delta(grid, h_stage)
    e_pred = predicted_efield(e_history, stage)
    if method == "cubic":
        return e_pred
    if method == "galerkin":
        correction = residual_minimizing_field_correction(
            grid,
            snapshot.memory.fields,
            e_pred,
            charge_delta(grid, h_stage),
            config.response_ridge,
            config.basis_tolerance,
        )
        return e_pred + config.response_theta * correction
    raise ValueError(f"unknown method: {method}")


def rk4_shifted_step(grid,
                     snapshot,
                     config: Config,
                     method: str,
                     h_history: list[object],
                     sigma: complex):
    dt = config.dt
    h0 = project_dealiased_2d(grid, h_history[0])
    e_history = [efield_delta(grid, h) for h in h_history]
    base_f = project_dealiased_2d(grid, np.asarray(snapshot.state, dtype=complex))
    base_efield = project_dealiased_x(grid, np.asarray(snapshot.efield, dtype=complex))

    e1 = stage_efield(grid, snapshot, method, h0, e_history, 0.0, config)
    k1 = shifted_linear_rhs(grid, base_f, base_efield, h0, e1, sigma)

    h2 = project_dealiased_2d(grid, h0 + 0.5 * dt * k1)
    e2 = stage_efield(grid, snapshot, method, h2, e_history, 0.5, config)
    k2 = shifted_linear_rhs(grid, base_f, base_efield, h2, e2, sigma)

    h3 = project_dealiased_2d(grid, h0 + 0.5 * dt * k2)
    e3 = stage_efield(grid, snapshot, method, h3, e_history, 0.5, config)
    k3 = shifted_linear_rhs(grid, base_f, base_efield, h3, e3, sigma)

    h4 = project_dealiased_2d(grid, h0 + dt * k3)
    e4 = stage_efield(grid, snapshot, method, h4, e_history, 1.0, config)
    k4 = shifted_linear_rhs(grid, base_f, base_efield, h4, e4, sigma)

    return project_dealiased_2d(
        grid,
        h0 + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4),
    )


def full_shifted_rhs(grid,
                     snapshot,
                     config: Config,
                     h,
                     sigma: complex):
    base_f = project_dealiased_2d(grid, np.asarray(snapshot.state, dtype=complex))
    base_efield = project_dealiased_x(grid, np.asarray(snapshot.efield, dtype=complex))
    return shifted_linear_rhs(grid,
                              base_f,
                              base_efield,
                              h,
                              efield_delta(grid, h),
                              sigma)


def am4_pece_shifted_step(grid,
                          snapshot,
                          config: Config,
                          h_history: list[object],
                          sigma: complex):
    dt = config.dt
    h_history = [project_dealiased_2d(grid, value) for value in h_history]
    g0 = full_shifted_rhs(grid, snapshot, config, h_history[0], sigma)
    g1 = full_shifted_rhs(grid, snapshot, config, h_history[1], sigma)
    g2 = full_shifted_rhs(grid, snapshot, config, h_history[2], sigma)
    g3 = full_shifted_rhs(grid, snapshot, config, h_history[3], sigma)
    h_pred = project_dealiased_2d(
        grid,
        h_history[0] + (dt / 24.0) * (
            55.0 * g0 - 59.0 * g1 + 37.0 * g2 - 9.0 * g3),
    )
    g_pred = full_shifted_rhs(grid, snapshot, config, h_pred, sigma)
    return project_dealiased_2d(
        grid,
        h_history[0] + (dt / 24.0) * (
            9.0 * g_pred + 19.0 * g0 - 5.0 * g1 + g2),
    )


def unpack_history(vector, shape: tuple[int, int]) -> list[object]:
    size = shape[0] * shape[1]
    return [
        vector[i * size:(i + 1) * size].reshape(shape)
        for i in range(4)
    ]


def one_step_history_image(grid,
                           snapshot,
                           config: Config,
                           method: str,
                           vector,
                           z: complex):
    sigma = z / config.dt
    histories = [
        project_dealiased_2d(grid, value)
        for value in unpack_history(vector, (grid.nx, grid.nv))
    ]
    if method == "am4":
        h_next = am4_pece_shifted_step(grid, snapshot, config, histories,
                                       sigma)
    else:
        h_next = rk4_shifted_step(grid, snapshot, config, method, histories,
                                  sigma)
    return np.concatenate([
        h_next.ravel(),
        histories[0].ravel(),
        histories[1].ravel(),
        histories[2].ravel(),
    ])


def vector_norm(vector) -> float:
    return math.sqrt(max(to_scalar(np.vdot(vector, vector).real), 0.0))


def complex_scalar(value) -> complex:
    return complex(onp.asarray(asnumpy(value)))


def initial_krylov_vector(dimension: int):
    indices = np.arange(dimension, dtype=float)
    vector = np.sin(0.173 * (indices + 1.0)) + 1j * np.cos(
        0.317 * (indices + 1.0))
    return vector / vector_norm(vector)


def power_spectral_radius(grid,
                          snapshot,
                          config: Config,
                          method: str,
                          z: complex) -> float:
    dimension = 4 * grid.nx * grid.nv
    vector = initial_krylov_vector(dimension)
    radius = 0.0
    for _ in range(config.power_iterations):
        image = one_step_history_image(grid, snapshot, config, method, vector,
                                       z)
        radius = vector_norm(image)
        if not math.isfinite(radius) or radius == 0.0:
            return radius
        vector = image / radius
    return radius


def arnoldi_spectral_radius(grid,
                            snapshot,
                            config: Config,
                            method: str,
                            z: complex) -> float:
    dimension = 4 * grid.nx * grid.nv
    max_dim = min(config.arnoldi_dim, dimension - 1)
    q_vectors = [initial_krylov_vector(dimension)]
    hessenberg = onp.zeros((max_dim + 1, max_dim), dtype=complex)
    actual_dim = 0
    for column in range(max_dim):
        work = one_step_history_image(grid, snapshot, config, method,
                                      q_vectors[column], z)
        for row, q_vector in enumerate(q_vectors):
            coefficient = np.vdot(q_vector, work)
            hessenberg[row, column] = complex_scalar(coefficient)
            work = work - coefficient * q_vector
        next_norm = vector_norm(work)
        hessenberg[column + 1, column] = next_norm
        actual_dim = column + 1
        if next_norm <= config.arnoldi_tol:
            break
        q_vectors.append(work / next_norm)
    if actual_dim == 0:
        return 0.0
    eigenvalues = onp.linalg.eigvals(hessenberg[:actual_dim, :actual_dim])
    return float(onp.max(onp.abs(eigenvalues)))


def spectral_radius(grid,
                    snapshot,
                    config: Config,
                    method: str,
                    z: complex) -> float:
    if config.spectrum_method == "power":
        return power_spectral_radius(grid, snapshot, config, method, z)
    if config.spectrum_method == "arnoldi":
        return arnoldi_spectral_radius(grid, snapshot, config, method, z)
    raise ValueError(f"unknown spectrum method: {config.spectrum_method}")


def parse_methods(value: str) -> tuple[str, ...]:
    allowed = ("full", "cubic", "galerkin", "am4")
    methods = tuple(item.strip() for item in value.split(",") if item.strip())
    if not methods:
        raise ValueError("--methods must contain at least one method")
    unknown = [method for method in methods if method not in allowed]
    if unknown:
        raise ValueError(f"unknown methods: {', '.join(unknown)}")
    return methods


def build_problem(config: Config):
    grid = make_grid(config.nx, config.nv, config.k_wave, config.vmax)
    snapshot = generate_snapshot(grid,
                                 config.alpha,
                                 config.dt,
                                 config.snapshot_time,
                                 config.predictor,
                                 config.subspace_rank,
                                 config.basis_tolerance)
    print(f"snapshot_time={snapshot.time:.6g} "
          f"memory_rank={len(snapshot.memory.fields)} "
          f"backend={get_backend_name()} "
          f"spectrum={config.spectrum_method}", flush=True)
    return grid, snapshot


def scan_grid(config: Config, grid, snapshot) -> dict[str, onp.ndarray]:
    real = onp.linspace(config.real_min, config.real_max, config.grid)
    imag = onp.linspace(config.imag_min, config.imag_max, config.grid)
    x, y = onp.meshgrid(real, imag)
    z_grid = x + 1j * y
    data = {"x": x, "y": y}
    for method_index, method in enumerate(config.methods, start=1):
        print(f"[{method_index}/{len(config.methods)}] {method}", flush=True)
        radii = onp.empty_like(x, dtype=float)
        for row in range(config.grid):
            if row % max(config.grid // 8, 1) == 0:
                print(f"    row {row + 1}/{config.grid}", flush=True)
            for col in range(config.grid):
                radii[row, col] = spectral_radius(
                    grid, snapshot, config, method, z_grid[row, col])
        data[method] = radii
    return data


def cell_corner_values(cache: dict[tuple[float, float], float],
                       cell: tuple[float, float, float, float]):
    x0, x1, y0, y1 = cell
    return [
        cache[(x0, y0)],
        cache[(x1, y0)],
        cache[(x0, y1)],
        cache[(x1, y1)],
    ]


def is_boundary_cell(values: list[float], tolerance: float) -> bool:
    threshold = 1.0 + tolerance
    return min(values) <= threshold and max(values) > threshold


def is_refinement_cell(values: list[float],
                       tolerance: float,
                       refine_band: float) -> bool:
    if is_boundary_cell(values, tolerance):
        return True
    lower = 1.0 - refine_band
    upper = 1.0 + refine_band
    return min(values) <= upper and max(values) >= lower


def adaptive_key(value: float) -> float:
    return round(float(value), 14)


def adaptive_cell(x0: float,
                  x1: float,
                  y0: float,
                  y1: float) -> tuple[float, float, float, float]:
    return (adaptive_key(x0), adaptive_key(x1),
            adaptive_key(y0), adaptive_key(y1))


def adaptive_area(cells: list[tuple[float, float, float, float]],
                  cache: dict[tuple[float, float], float],
                  tolerance: float) -> float:
    threshold = 1.0 + tolerance
    area = 0.0
    for cell in cells:
        x0, x1, y0, y1 = cell
        values = cell_corner_values(cache, cell)
        stable_count = sum(value <= threshold for value in values)
        area += (x1 - x0) * (y1 - y0) * stable_count / 4.0
    return float(area)


def cell_distance_to_origin(cell: tuple[float, float, float, float]) -> float:
    x0, x1, y0, y1 = cell
    nearest_x = 0.0 if x0 <= 0.0 <= x1 else min(abs(x0), abs(x1))
    nearest_y = 0.0 if y0 <= 0.0 <= y1 else min(abs(y0), abs(y1))
    return nearest_x * nearest_x + nearest_y * nearest_y


def scan_adaptive_method(config: Config,
                         grid,
                         snapshot,
                         method: str) -> dict[str, object]:
    cache: dict[tuple[float, float], float] = {}

    def evaluate(x: float, y: float) -> float:
        key = (adaptive_key(x), adaptive_key(y))
        if key not in cache:
            cache[key] = spectral_radius(grid, snapshot, config, method,
                                         key[0] + 1j * key[1])
        return cache[key]

    real = onp.linspace(config.real_min, config.real_max,
                        config.adaptive_base)
    imag = onp.linspace(config.imag_min, config.imag_max,
                        config.adaptive_base)
    for x in real:
        for y in imag:
            evaluate(float(x), float(y))

    cells = []
    for i in range(len(real) - 1):
        for j in range(len(imag) - 1):
            cells.append(adaptive_cell(real[i], real[i + 1],
                                       imag[j], imag[j + 1]))

    round_stats = []
    for refinement_round in range(config.adaptive_rounds):
        next_cells = []
        refined = 0
        forced_cells: set[tuple[float, float, float, float]] = set()
        if config.origin_fallback_cells > 0:
            candidate_cells = []
            for cell in cells:
                values = cell_corner_values(cache, cell)
                if is_refinement_cell(values,
                                      config.boundary_tolerance,
                                      config.refine_band):
                    candidate_cells.append(cell)
            if not candidate_cells:
                forced_cells = set(sorted(
                    cells,
                    key=cell_distance_to_origin,
                )[:config.origin_fallback_cells])
        for cell in cells:
            values = cell_corner_values(cache, cell)
            if (cell in forced_cells
                    or is_refinement_cell(values,
                                          config.boundary_tolerance,
                                          config.refine_band)):
                x0, x1, y0, y1 = cell
                xm = 0.5 * (x0 + x1)
                ym = 0.5 * (y0 + y1)
                for x in (x0, xm, x1):
                    for y in (y0, ym, y1):
                        evaluate(x, y)
                next_cells.extend([
                    adaptive_cell(x0, xm, y0, ym),
                    adaptive_cell(xm, x1, y0, ym),
                    adaptive_cell(x0, xm, ym, y1),
                    adaptive_cell(xm, x1, ym, y1),
                ])
                refined += 1
            else:
                next_cells.append(cell)
        cells = next_cells
        round_stats.append({
            "round": refinement_round + 1,
            "refined_cells": refined,
            "forced_origin_cells": len(forced_cells),
            "leaf_cells": len(cells),
            "sampled_points": len(cache),
        })
        print(f"    adaptive round {refinement_round + 1}/"
              f"{config.adaptive_rounds}: refined={refined} "
              f"forced_origin={len(forced_cells)} "
              f"leaf_cells={len(cells)} points={len(cache)}", flush=True)

    points = sorted(cache.items())
    x_values = onp.asarray([key[0] for key, _value in points], dtype=float)
    y_values = onp.asarray([key[1] for key, _value in points], dtype=float)
    rho_values = onp.asarray([value for _key, value in points], dtype=float)
    return {
        "x": x_values,
        "y": y_values,
        "rho": rho_values,
        "cells": cells,
        "stable_area": adaptive_area(cells, cache, config.boundary_tolerance),
        "round_stats": round_stats,
    }


def scan_adaptive(config: Config, grid, snapshot) -> dict[str, object]:
    data: dict[str, object] = {
        "adaptive": True,
    }
    for method_index, method in enumerate(config.methods, start=1):
        print(f"[{method_index}/{len(config.methods)}] {method}", flush=True)
        result = scan_adaptive_method(config, grid, snapshot, method)
        data[f"{method}_x"] = result["x"]
        data[f"{method}_y"] = result["y"]
        data[f"{method}_rho"] = result["rho"]
        data[f"{method}_stable_area"] = result["stable_area"]
        data[f"{method}_round_stats"] = result["round_stats"]
    return data


def scan(config: Config) -> dict[str, object]:
    grid, snapshot = build_problem(config)
    if config.scan_mode == "adaptive":
        return scan_adaptive(config, grid, snapshot)
    return scan_grid(config, grid, snapshot)


def stable_area(radius, config: Config) -> float:
    dx = (config.real_max - config.real_min) / max(config.grid - 1, 1)
    dy = (config.imag_max - config.imag_min) / max(config.grid - 1, 1)
    return float(onp.count_nonzero(radius <= 1.0) * dx * dy)


def write_json(path: str, config: Config, data: dict[str, onp.ndarray]) -> None:
    if config.scan_mode == "adaptive":
        summary = {
            method: {
                "stable_area": float(data[f"{method}_stable_area"]),
                "max_radius": float(onp.max(data[f"{method}_rho"])),
                "sampled_points": int(len(data[f"{method}_rho"])),
                "round_stats": data[f"{method}_round_stats"],
            }
            for method in config.methods
        }
    else:
        summary = {
            method: {
                "stable_area": stable_area(data[method], config),
                "max_radius": float(onp.max(data[method])),
            }
            for method in config.methods
        }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({"config": asdict(config), "summary": summary},
                  handle,
                  indent=2)


def plot(path: str, config: Config, data: dict[str, onp.ndarray]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    from matplotlib.colors import ListedColormap

    titles = {
        "full": "full RK4",
        "cubic": "pure cubic prediction",
        "galerkin": f"RK4-Galerkin r={config.subspace_rank}",
        "am4": "AM4 PECE",
    }
    n_methods = len(config.methods)
    if n_methods == 4:
        nrows, ncols = 2, 2
    else:
        ncols = min(n_methods, 3)
        nrows = int(math.ceil(n_methods / ncols))
    fig, axes = plt.subplots(nrows,
                             ncols,
                             figsize=(4.8 * ncols, 4.2 * nrows),
                             squeeze=False,
                             constrained_layout=True)
    stable_cmap = ListedColormap(["#ffffff", "#b7e4b0"])
    if config.scan_mode == "adaptive":
        for axis, method in zip(axes.ravel(), config.methods):
            x = data[f"{method}_x"]
            y = data[f"{method}_y"]
            rho = data[f"{method}_rho"]
            stable = rho <= 1.0 + config.boundary_tolerance
            axis.scatter(x[~stable], y[~stable], s=6, color="#dddddd",
                         alpha=0.9)
            axis.scatter(x[stable], y[stable], s=7, color="#7fc97f",
                         alpha=0.95)
            if len(rho) >= 3 and onp.min(rho) <= 1.0 <= onp.max(rho):
                triangulation = mtri.Triangulation(x, y)
                axis.tricontour(triangulation,
                                rho,
                                levels=[1.0],
                                colors="#d62728",
                                linewidths=1.25)
            axis.axhline(0.0, color="#777777", linewidth=0.8)
            axis.axvline(0.0, color="#777777", linewidth=0.8)
            axis.set_xlim(config.real_min, config.real_max)
            axis.set_ylim(config.imag_min, config.imag_max)
            axis.set_title(
                f"{titles[method]}\n"
                f"area~{float(data[f'{method}_stable_area']):.2f}, "
                f"points={len(rho)}"
            )
            axis.set_xlabel(r"$\mathrm{Re}(z)$")
            axis.set_ylabel(r"$\mathrm{Im}(z)$")
            axis.grid(True, alpha=0.25)
        for axis in axes.ravel()[n_methods:]:
            axis.axis("off")
        fig.suptitle(
            "Strong nonlinear Landau adaptive frozen-drift stability\n"
            + rf"$A_z=A_{{frozen}}+z/\Delta t\,I$, "
            + rf"$\alpha={config.alpha}$, $k={config.k_wave}$, "
            + rf"$N_x={config.nx}$, $N_v={config.nv}$, "
            + rf"$t_*={config.snapshot_time}$",
            fontsize=13,
        )
        fig.savefig(path, dpi=180)
        plt.close(fig)
        return

    for axis, method in zip(axes.ravel(), config.methods):
        radius = data[method]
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
                            alpha=0.9)
        axis.contour(data["x"], data["y"], radius, levels=[1.0],
                     colors="#d62728", linewidths=1.1)
        axis.axhline(0.0, color="#777777", linewidth=0.8)
        axis.axvline(0.0, color="#777777", linewidth=0.8)
        axis.set_title(
            f"{titles[method]}\narea={stable_area(radius, config):.2f}, "
            f"max rho={onp.max(radius):.2e}"
        )
        axis.set_xlabel(r"$\mathrm{Re}(z)$")
        axis.set_ylabel(r"$\mathrm{Im}(z)$")
        axis.grid(True, alpha=0.25)
        colorbar = fig.colorbar(image, ax=axis, ticks=[0, 1])
        colorbar.ax.set_yticklabels(["unstable", "stable"])
    for axis in axes.ravel()[n_methods:]:
        axis.axis("off")
    fig.suptitle(
        "Strong nonlinear Landau frozen-drift shifted stability\n"
        + rf"$A_z=A_{{frozen}}+z/\Delta t\,I$, "
        + rf"$\alpha={config.alpha}$, $k={config.k_wave}$, "
        + rf"$N_x={config.nx}$, $N_v={config.nv}$, "
        + rf"$t_*={config.snapshot_time}$",
        fontsize=13,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--nv", type=int, default=128)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--snapshot-time", type=float, default=5.0)
    parser.add_argument("--predictor", choices=list(PREDICTOR_ORDER),
                        default="cubic")
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--basis-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--response-theta", type=float, default=1.0)
    parser.add_argument("--response-ridge", type=float, default=1.0e-10)
    parser.add_argument("--real-min", type=float, default=-2.0)
    parser.add_argument("--real-max", type=float, default=1.0)
    parser.add_argument("--imag-min", type=float, default=-1.5)
    parser.add_argument("--imag-max", type=float, default=1.5)
    parser.add_argument("--grid", type=int, default=15)
    parser.add_argument("--methods", default="full,cubic,galerkin,am4")
    parser.add_argument("--spectrum-method",
                        choices=("power", "arnoldi"),
                        default="arnoldi")
    parser.add_argument("--power-iterations", type=int, default=30)
    parser.add_argument("--arnoldi-dim", type=int, default=24)
    parser.add_argument("--arnoldi-tol", type=float, default=1.0e-10)
    parser.add_argument("--scan-mode",
                        choices=("grid", "adaptive"),
                        default="grid")
    parser.add_argument("--adaptive-base", type=int, default=8)
    parser.add_argument("--adaptive-rounds", type=int, default=4)
    parser.add_argument("--boundary-tolerance", type=float, default=0.0)
    parser.add_argument("--refine-band", type=float, default=0.12)
    parser.add_argument("--origin-fallback-cells", type=int, default=4)
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None)
    parser.add_argument(
        "--output",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "strong_landau_frozen_drift_stability.json",
    )
    parser.add_argument(
        "--plot",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "strong_landau_frozen_drift_stability.png",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.array_backend is not None:
        set_backend(args.array_backend)
    methods = parse_methods(args.methods)
    config = Config(nx=args.nx,
                    nv=args.nv,
                    k_wave=args.k_wave,
                    vmax=args.vmax,
                    alpha=args.alpha,
                    dt=args.dt,
                    snapshot_time=args.snapshot_time,
                    predictor=args.predictor,
                    subspace_rank=args.subspace_rank,
                    basis_tolerance=args.basis_tolerance,
                    response_theta=args.response_theta,
                    response_ridge=args.response_ridge,
                    real_min=args.real_min,
                    real_max=args.real_max,
                    imag_min=args.imag_min,
                    imag_max=args.imag_max,
                    grid=args.grid,
                    methods=methods,
                    spectrum_method=args.spectrum_method,
                    power_iterations=max(args.power_iterations, 1),
                    arnoldi_dim=max(args.arnoldi_dim, 2),
                    arnoldi_tol=args.arnoldi_tol,
                    scan_mode=args.scan_mode,
                    adaptive_base=max(args.adaptive_base, 2),
                    adaptive_rounds=max(args.adaptive_rounds, 0),
                    boundary_tolerance=args.boundary_tolerance,
                    refine_band=max(args.refine_band, 0.0),
                    origin_fallback_cells=max(args.origin_fallback_cells, 0))
    data = scan(config)
    write_json(args.output, config, data)
    plot(args.plot, config, data)
    print(args.output)
    print(args.plot)
    for method in config.methods:
        if config.scan_mode == "adaptive":
            rho = data[f"{method}_rho"]
            print(f"{method:8s} stable_area~"
                  f"{float(data[f'{method}_stable_area']):.6g} "
                  f"max_rho={onp.max(rho):.6e} points={len(rho)}")
        else:
            print(f"{method:8s} stable_area={stable_area(data[method], config):.6g} "
                  f"max_rho={onp.max(data[method]):.6e}")


if __name__ == "__main__":
    main()
