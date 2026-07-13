"""Axisymmetric disk BGK-vortex construction for 2D2V Vlasov-Poisson.

This prototype removes the periodic square-box obstruction for a single
rotating vortex.  The spatial coordinate is radial, while the velocity space
keeps both polar components:

    (r, v_r, v_theta).

For the electron-sign convention used in the other prototypes,

    xdot = v,  vdot = -E = grad(phi),
    H = |v|^2/2 - phi(r),  L = r v_theta

are invariants of an axisymmetric electrostatic equilibrium.  We choose a disk
potential template with phi(R)=0, compute

    n_target = 1 + (1/r) d_r(r d_r phi),

and fit a nonnegative distribution

    f(r,v_r,v_theta) = background + F_pass(H,L) + F_trap(H - Omega L, L)

against the target density.  The output reports density/field fit quality and
the radial Vlasov stationarity residual.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, lsq_linear, minimize, nnls


@dataclass(frozen=True)
class RadialGrid:
    nr: int
    nvr: int
    nvt: int
    radius: float
    vmax: float
    r: np.ndarray
    vr: np.ndarray
    vt: np.ndarray
    dr: float
    dvr: float
    dvt: float


@dataclass
class DiskDiagnostic:
    density_fit_relative_error: float
    field_fit_relative_error: float
    stationarity_residual_relative_l2: float
    target_density_min: float
    target_density_max: float
    constructed_density_min: float
    constructed_density_max: float
    central_density: float
    central_phi: float
    central_electric_field: float
    mass: float
    kinetic_energy: float
    electric_energy: float
    total_angular_momentum: float
    trapped_mass_fraction: float
    mean_rotation_peak: float
    min_f: float
    velocity_edge_fraction: float
    nonzero_basis_count: int
    background_scale: float
    trapped_to_passing_raw_mass: float
    deficit_scale: float
    fit_model: str
    deficit_optimizer: str
    positivity_constraint_count: int
    optimizer_success: bool
    optimizer_status: int
    optimizer_objective: float


def make_grid(nr: int,
              nvr: int,
              nvt: int,
              radius: float,
              vmax: float) -> RadialGrid:
    dr = radius / nr
    r = (np.arange(nr) + 0.5) * dr
    vr = np.linspace(-vmax, vmax, nvr, endpoint=False)
    vt = np.linspace(-vmax, vmax, nvt, endpoint=False)
    dvr = 2.0 * vmax / nvr
    dvt = 2.0 * vmax / nvt
    return RadialGrid(nr, nvr, nvt, radius, vmax, r, vr, vt, dr, dvr, dvt)


def disk_potential(grid: RadialGrid,
                   *,
                   depth: float,
                   width: float,
                   sign: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = grid.r
    width2 = max(width * width, 1.0e-14)
    envelope = np.exp(-0.5 * r * r / width2)
    boundary = math.exp(-0.5 * grid.radius * grid.radius / width2)
    phi = sign * depth * (envelope - boundary)
    phi_r = sign * depth * (-(r / width2) * envelope)
    lap_phi = sign * depth * ((r * r / (width2 * width2)) - 2.0 / width2) * envelope
    return phi, phi_r, lap_phi


def target_density_from_phi(grid: RadialGrid,
                            phi: np.ndarray,
                            phi_r: np.ndarray,
                            lap_phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    target_density = 1.0 + lap_phi
    e_template = -phi_r
    return target_density, e_template


def velocity_mesh(grid: RadialGrid) -> tuple[np.ndarray, np.ndarray]:
    vr = grid.vr.reshape(1, grid.nvr, 1)
    vt = grid.vt.reshape(1, 1, grid.nvt)
    return vr, vt


def integrate_velocity(grid: RadialGrid, value: np.ndarray) -> np.ndarray:
    return grid.dvr * grid.dvt * np.sum(value, axis=(1, 2))


def radial_field_from_density(grid: RadialGrid,
                              density: np.ndarray) -> np.ndarray:
    # div E = 1 - n, with regularity E(0)=0.
    source = 1.0 - density
    return radial_field_from_source(grid, source)


def radial_field_from_source(grid: RadialGrid,
                             source: np.ndarray) -> np.ndarray:
    shell_integral = np.cumsum(source * grid.r) * grid.dr
    return shell_integral / np.maximum(grid.r, 1.0e-14)


def select_positivity_constraints(deficit_bases: list[np.ndarray],
                                  base_f: np.ndarray,
                                  *,
                                  positivity_floor: float,
                                  constraint_floor: float,
                                  max_constraints: int,
                                  ) -> tuple[np.ndarray, np.ndarray, int, int]:
    flat_bases = np.stack(
        [basis.reshape(-1) for basis in deficit_bases],
        axis=1,
    )
    flat_base = base_f.reshape(-1)
    row_strength = np.max(flat_bases, axis=1)
    available = np.flatnonzero(row_strength > constraint_floor)
    total_available = int(available.size)
    if total_available == 0:
        return (
            np.zeros((0, len(deficit_bases))),
            np.zeros(0),
            0,
            0,
        )

    if max_constraints > 0 and total_available > max_constraints:
        margin = np.maximum(flat_base[available] - positivity_floor, 0.0)
        score = row_strength[available] / np.maximum(margin, 1.0e-14)
        chosen_local = np.argpartition(score, -max_constraints)[-max_constraints:]
        selected = available[chosen_local]
    else:
        selected = available

    c_matrix = flat_bases[selected]
    upper = flat_base[selected] - positivity_floor
    return c_matrix, upper, int(selected.size), total_available


def make_feasible_initial_guess(x0: np.ndarray,
                                c_matrix: np.ndarray,
                                upper: np.ndarray) -> np.ndarray:
    x = np.maximum(x0, 0.0)
    if c_matrix.size == 0 or x.size == 0:
        return x
    projected = c_matrix @ x
    violating = projected > upper
    if not np.any(violating):
        return x
    positive = projected > 0.0
    if not np.any(positive):
        return np.zeros_like(x)
    scale = float(np.min(np.maximum(upper[positive], 0.0) / projected[positive]))
    return max(0.0, min(1.0, 0.98 * scale)) * x


def solve_deficit_coefficients(lsq_matrix: np.ndarray,
                               lsq_rhs: np.ndarray,
                               deficit_bases: list[np.ndarray],
                               base_f: np.ndarray,
                               upper_bounds: np.ndarray,
                               args: argparse.Namespace,
                               ) -> tuple[np.ndarray, dict]:
    lower_bounds = np.zeros(len(deficit_bases))
    if args.deficit_optimizer == "lsq-linear":
        result = lsq_linear(
            lsq_matrix,
            lsq_rhs,
            bounds=(lower_bounds, upper_bounds),
            method="trf",
            lsmr_tol="auto",
            max_iter=args.lsq_max_iter,
        )
        return np.asarray(result.x), {
            "deficit_optimizer": "lsq-linear",
            "optimizer_success": bool(result.success),
            "optimizer_status": int(result.status),
            "optimizer_message": str(result.message),
            "optimizer_objective": float(result.cost),
            "optimizer_optimality": float(result.optimality),
            "positivity_constraint_count": 0,
            "positivity_constraint_available": 0,
        }

    c_matrix, upper, constraint_count, total_constraints = select_positivity_constraints(
        deficit_bases,
        base_f,
        positivity_floor=args.positivity_floor,
        constraint_floor=args.constraint_floor,
        max_constraints=args.max_positivity_constraints,
    )
    if constraint_count == 0:
        raise ValueError("no positivity constraints were selected")

    normal = lsq_matrix.T @ lsq_matrix
    linear = lsq_matrix.T @ lsq_rhs

    def objective(coefficients: np.ndarray) -> float:
        residual = lsq_matrix @ coefficients - lsq_rhs
        return 0.5 * float(np.dot(residual, residual))

    def gradient(coefficients: np.ndarray) -> np.ndarray:
        return normal @ coefficients - linear

    warm_start = lsq_linear(
        lsq_matrix,
        lsq_rhs,
        bounds=(lower_bounds, np.full(len(deficit_bases), np.inf)),
        method="trf",
        lsmr_tol="auto",
        max_iter=args.lsq_max_iter,
    )
    x0 = make_feasible_initial_guess(np.asarray(warm_start.x), c_matrix, upper)

    if args.deficit_optimizer == "slsqp":
        constraints = [{
            "type": "ineq",
            "fun": lambda x: upper - c_matrix @ x,
            "jac": lambda x: -c_matrix,
        }]
        bounds = [
            (0.0, None)
            for _ in range(len(deficit_bases))
        ]
        result = minimize(
            objective,
            x0,
            jac=gradient,
            bounds=bounds,
            constraints=constraints,
            method="SLSQP",
            options={
                "maxiter": args.minimize_max_iter,
                "ftol": args.minimize_ftol,
                "disp": False,
            },
        )
    elif args.deficit_optimizer == "trust-constr":
        linear_constraint = LinearConstraint(c_matrix, -np.inf, upper)
        result = minimize(
            objective,
            x0,
            jac=gradient,
            hess=lambda x: normal,
            bounds=Bounds(lower_bounds, np.full(len(deficit_bases), np.inf)),
            constraints=[linear_constraint],
            method="trust-constr",
            options={
                "maxiter": args.minimize_max_iter,
                "gtol": args.minimize_ftol,
                "xtol": args.minimize_ftol,
                "verbose": 0,
            },
        )
    else:
        raise ValueError(f"unknown deficit optimizer: {args.deficit_optimizer}")

    coefficients = np.maximum(np.asarray(result.x), 0.0)
    return coefficients, {
        "deficit_optimizer": args.deficit_optimizer,
        "optimizer_success": bool(result.success),
        "optimizer_status": int(result.status),
        "optimizer_message": str(result.message),
        "optimizer_objective": float(result.fun),
        "optimizer_optimality": float(np.linalg.norm(gradient(coefficients), ord=np.inf)),
        "positivity_constraint_count": constraint_count,
        "positivity_constraint_available": total_constraints,
    }


def build_basis_columns(grid: RadialGrid,
                        *,
                        phi: np.ndarray,
                        omega: float,
                        background_temperature: float,
                        fixed_background_scale: float,
                        pass_energy_count: int,
                        trapped_energy_count: int,
                        angular_count: int,
                        angular_max: float,
                        energy_width_factor: float,
                        angular_width_factor: float,
                        fixed_trapped_fraction: float,
                        target_density: np.ndarray,
                        ) -> tuple[np.ndarray, list[tuple[str, float, float]], dict]:
    vr, vt = velocity_mesh(grid)
    r = grid.r.reshape(grid.nr, 1, 1)
    kinetic = 0.5 * (vr * vr + vt * vt)
    hamiltonian = kinetic - phi.reshape(grid.nr, 1, 1)
    angular = np.broadcast_to(r * vt, hamiltonian.shape)
    rotating_invariant = hamiltonian - omega * angular
    passing_mask = hamiltonian >= 0.0
    trapped_mask = ~passing_mask

    background_temperature = max(background_temperature, 1.0e-12)
    background = np.exp(-0.5 * (vr * vr + vt * vt) / background_temperature) / (
        2.0 * math.pi * background_temperature
    )
    background_density_scalar = float(integrate_velocity(grid, background)[0])
    background_column = np.ones(grid.nr) * background_density_scalar

    h_pass_max = float(np.percentile(hamiltonian, 90.0))
    pass_centers = np.linspace(0.0, h_pass_max, pass_energy_count)
    pass_width = energy_width_factor * (
        pass_centers[1] - pass_centers[0]
        if pass_energy_count > 1 else max(h_pass_max, 1.0)
    )
    pass_width = max(float(pass_width), 1.0e-12)

    trapped_values = rotating_invariant[trapped_mask]
    if trapped_values.size == 0:
        raise ValueError("chosen potential has no H<0 trapped region")
    trap_min = float(np.percentile(trapped_values, 1.0))
    trap_max = float(np.percentile(trapped_values, 99.0))
    trap_centers = np.linspace(trap_min, trap_max, trapped_energy_count)
    trap_width = energy_width_factor * (
        trap_centers[1] - trap_centers[0]
        if trapped_energy_count > 1 else max(trap_max - trap_min, 1.0)
    )
    trap_width = max(float(trap_width), 1.0e-12)

    if angular_max <= 0.0:
        angular_extent = float(np.percentile(np.abs(angular[trapped_mask]), 95.0))
    else:
        angular_extent = angular_max
    angular_centers = np.linspace(0.0, angular_extent, angular_count)
    angular_width = angular_width_factor * (
        angular_centers[1] - angular_centers[0]
        if angular_count > 1 else max(angular_extent, 1.0)
    )
    angular_width = max(float(angular_width), 1.0e-12)

    fixed_trapped_basis = np.zeros_like(hamiltonian)
    fixed_trapped_density = np.zeros(grid.nr)
    fixed_trapped_coefficient = 0.0
    if fixed_trapped_fraction > 0.0:
        k_seed_parts = [
            np.exp(-0.5 * ((rotating_invariant - center) / trap_width) ** 2)
            for center in trap_centers
        ]
        k_seed = np.sum(np.stack(k_seed_parts, axis=0), axis=0)
        l_seed = angular_centers[-1]
        l_seed_part = np.exp(-0.5 * ((angular - l_seed) / angular_width) ** 2)
        fixed_trapped_basis = np.where(trapped_mask, k_seed * l_seed_part, 0.0)
        fixed_trapped_density = integrate_velocity(grid, fixed_trapped_basis)
        mean_fixed_density = float(np.mean(fixed_trapped_density))
        if mean_fixed_density <= 0.0:
            raise ValueError("fixed trapped seed has zero density")
        fixed_trapped_coefficient = fixed_trapped_fraction / mean_fixed_density
        fixed_trapped_density = fixed_trapped_coefficient * fixed_trapped_density

    residual_target = (
        target_density
        - fixed_background_scale * background_column
        - fixed_trapped_density
    )
    if float(np.min(residual_target)) < -1.0e-12:
        raise ValueError(
            "fixed background/trapped population exceeds target density"
        )

    columns: list[np.ndarray] = []
    specs: list[tuple[str, float, float]] = []
    for center in pass_centers:
        h_part = np.exp(-0.5 * ((hamiltonian - center) / pass_width) ** 2)
        basis = np.where(passing_mask, h_part, 0.0)
        columns.append(integrate_velocity(grid, basis))
        specs.append(("passing", float(center), 0.0))
    for center in trap_centers:
        k_part = np.exp(-0.5 * ((rotating_invariant - center) / trap_width) ** 2)
        for l_center in angular_centers:
            l_part = np.exp(-0.5 * ((angular - l_center) / angular_width) ** 2)
            basis = np.where(trapped_mask, k_part * l_part, 0.0)
            columns.append(integrate_velocity(grid, basis))
            specs.append(("trapped", float(center), float(l_center)))
    design = np.column_stack(columns)
    fit_weights = np.sqrt(np.maximum(grid.r, 1.0e-14))
    coefficients, residual_norm = nnls(
        fit_weights[:, None] * design,
        fit_weights * np.maximum(residual_target, 0.0),
    )
    diagnostics = {
        "coefficients": coefficients,
        "background": background,
        "background_column": background_column,
        "background_scale": fixed_background_scale,
        "fixed_trapped_basis": fixed_trapped_basis,
        "fixed_trapped_coefficient": fixed_trapped_coefficient,
        "fixed_trapped_density": fixed_trapped_density,
        "hamiltonian": hamiltonian,
        "angular": angular,
        "rotating_invariant": rotating_invariant,
        "passing_mask": passing_mask,
        "trapped_mask": trapped_mask,
        "pass_width": pass_width,
        "trap_width": trap_width,
        "angular_width": angular_width,
        "residual_norm": float(residual_norm),
    }
    return design, specs, diagnostics


def construct_distribution(grid: RadialGrid,
                           args: argparse.Namespace
                           ) -> tuple[np.ndarray, dict]:
    if args.fit_model == "deficit":
        return construct_deficit_distribution(grid, args)

    phi, phi_r, lap_phi = disk_potential(
        grid,
        depth=args.potential_depth,
        width=args.potential_width,
        sign=args.potential_sign,
    )
    target_density, e_template = target_density_from_phi(grid, phi, phi_r, lap_phi)
    if float(np.min(target_density)) <= args.density_floor:
        raise ValueError("target density is nonpositive; reduce potential depth")
    fixed_background_scale = (
        args.fixed_background_scale
        if args.fixed_background_scale is not None
        else 0.9 * float(np.min(target_density))
    )
    design, specs, basis = build_basis_columns(
        grid,
        phi=phi,
        omega=args.rotation_frequency,
        background_temperature=args.background_temperature,
        fixed_background_scale=fixed_background_scale,
        pass_energy_count=args.pass_energy_count,
        trapped_energy_count=args.trapped_energy_count,
        angular_count=args.angular_count,
        angular_max=args.angular_max,
        energy_width_factor=args.energy_width_factor,
        angular_width_factor=args.angular_width_factor,
        fixed_trapped_fraction=args.fixed_trapped_fraction,
        target_density=target_density,
    )
    coefficients = basis["coefficients"]
    vr, vt = velocity_mesh(grid)
    f = (
        fixed_background_scale * basis["background"]
        + basis["fixed_trapped_coefficient"] * basis["fixed_trapped_basis"]
    )
    passing_mass = 0.0
    trapped_mass = (
        basis["fixed_trapped_coefficient"]
        * grid.dvr * grid.dvt
        * float(np.sum(basis["fixed_trapped_basis"]))
    )
    for coefficient, (kind, h_center, l_center) in zip(coefficients, specs):
        if coefficient == 0.0:
            continue
        if kind == "passing":
            h_part = np.exp(
                -0.5 * ((basis["hamiltonian"] - h_center) / basis["pass_width"]) ** 2
            )
            column_basis = np.where(basis["passing_mask"], h_part, 0.0)
            passing_mass += coefficient * grid.dvr * grid.dvt * float(np.sum(column_basis))
        else:
            k_part = np.exp(
                -0.5 * (
                    (basis["rotating_invariant"] - h_center) / basis["trap_width"]
                ) ** 2
            )
            l_part = np.exp(
                -0.5 * ((basis["angular"] - l_center) / basis["angular_width"]) ** 2
            )
            column_basis = np.where(basis["trapped_mask"], k_part * l_part, 0.0)
            trapped_mass += coefficient * grid.dvr * grid.dvt * float(np.sum(column_basis))
        f += coefficient * column_basis

    density = integrate_velocity(grid, f)
    e_constructed = radial_field_from_density(grid, density)
    density_fit = (
        float(np.linalg.norm(density - target_density))
        / max(float(np.linalg.norm(target_density)), 1.0e-300)
    )
    field_fit = (
        float(np.linalg.norm(e_constructed - e_template))
        / max(float(np.linalg.norm(e_template)), 1.0e-300)
    )
    diagnostics = {
        "phi": phi,
        "target_density": target_density,
        "e_template": e_template,
        "constructed_density": density,
        "constructed_electric_field": e_constructed,
        "density_fit_relative_error": density_fit,
        "field_fit_relative_error": field_fit,
        "nonzero_basis_count": int(np.count_nonzero(coefficients > 1.0e-14)),
        "background_scale": float(fixed_background_scale),
        "fit_model": "additive",
        "deficit_scale": 0.0,
        "passing_raw_mass": float(passing_mass),
        "trapped_raw_mass": float(trapped_mass),
        "trapped_to_passing_raw_mass": float(
            trapped_mass / max(passing_mass, 1.0e-300)
        ),
        "residual_norm": basis["residual_norm"],
        "deficit_optimizer": "none",
        "positivity_constraint_count": 0,
        "optimizer_success": True,
        "optimizer_status": 0,
        "optimizer_objective": 0.0,
    }
    return f, diagnostics


def construct_deficit_distribution(grid: RadialGrid,
                                   args: argparse.Namespace
                                   ) -> tuple[np.ndarray, dict]:
    phi, phi_r, lap_phi = disk_potential(
        grid,
        depth=args.potential_depth,
        width=args.potential_width,
        sign=args.potential_sign,
    )
    target_density, e_template = target_density_from_phi(grid, phi, phi_r, lap_phi)
    if float(np.min(target_density)) <= args.density_floor:
        raise ValueError("target density is nonpositive; reduce potential depth")

    vr, vt = velocity_mesh(grid)
    r = grid.r.reshape(grid.nr, 1, 1)
    kinetic = 0.5 * (vr * vr + vt * vt)
    hamiltonian = kinetic - phi.reshape(grid.nr, 1, 1)
    angular = np.broadcast_to(r * vt, hamiltonian.shape)
    rotating_invariant = hamiltonian - args.rotation_frequency * angular
    passing_mask = hamiltonian >= 0.0
    trapped_mask = ~passing_mask

    background_temperature = max(args.background_temperature, 1.0e-12)
    background = np.exp(-0.5 * (vr * vr + vt * vt) / background_temperature) / (
        2.0 * math.pi * background_temperature
    )
    background_density_scalar = float(integrate_velocity(grid, background)[0])
    background_column = np.ones(grid.nr) * background_density_scalar
    background_scale = (
        args.fixed_background_scale
        if args.fixed_background_scale is not None
        else 1.02 * float(np.max(target_density))
    )

    h_pass_max = float(np.percentile(hamiltonian, 90.0))
    pass_centers = np.linspace(0.0, h_pass_max, args.pass_energy_count)
    pass_width = args.energy_width_factor * (
        pass_centers[1] - pass_centers[0]
        if args.pass_energy_count > 1 else max(h_pass_max, 1.0)
    )
    pass_width = max(float(pass_width), 1.0e-12)
    pass_columns: list[np.ndarray] = []
    pass_bases: list[np.ndarray] = []
    for center in pass_centers:
        h_part = np.exp(-0.5 * ((hamiltonian - center) / pass_width) ** 2)
        basis = np.where(passing_mask, h_part, 0.0)
        pass_bases.append(basis)
        pass_columns.append(integrate_velocity(grid, basis))

    residual_target = target_density - background_scale * background_column
    pass_design = np.column_stack(pass_columns)
    weights = np.sqrt(np.maximum(grid.r, 1.0e-14))
    pass_coefficients, pass_residual = nnls(
        weights[:, None] * pass_design,
        weights * np.maximum(residual_target, 0.0),
    )
    base_f = background_scale * np.broadcast_to(
        background,
        hamiltonian.shape,
    ).copy()
    passing_mass = 0.0
    for coefficient, basis in zip(pass_coefficients, pass_bases):
        if coefficient == 0.0:
            continue
        base_f += coefficient * basis
        passing_mass += coefficient * grid.dvr * grid.dvt * float(np.sum(basis))

    base_density = integrate_velocity(grid, base_f)
    trapped_values = rotating_invariant[trapped_mask]
    if trapped_values.size == 0:
        raise ValueError("chosen potential has no H<0 trapped region")
    trap_min = float(np.percentile(trapped_values, 1.0))
    trap_max = float(np.percentile(trapped_values, 99.0))
    trap_centers = np.linspace(trap_min, trap_max, args.trapped_energy_count)
    trap_width = args.energy_width_factor * (
        trap_centers[1] - trap_centers[0]
        if args.trapped_energy_count > 1 else max(trap_max - trap_min, 1.0)
    )
    trap_width = max(float(trap_width), 1.0e-12)
    if args.angular_max <= 0.0:
        angular_extent = float(np.percentile(np.abs(angular[trapped_mask]), 95.0))
    else:
        angular_extent = args.angular_max
    angular_centers = np.linspace(0.0, angular_extent, args.angular_count)
    angular_width = args.angular_width_factor * (
        angular_centers[1] - angular_centers[0]
        if args.angular_count > 1 else max(angular_extent, 1.0)
    )
    angular_width = max(float(angular_width), 1.0e-12)

    deficit_columns: list[np.ndarray] = []
    deficit_bases: list[np.ndarray] = []
    deficit_upper_bounds: list[float] = []
    for center in trap_centers:
        k_part = np.exp(-0.5 * ((rotating_invariant - center) / trap_width) ** 2)
        for l_center in angular_centers:
            l_part = np.exp(-0.5 * ((angular - l_center) / angular_width) ** 2)
            basis = np.where(trapped_mask, k_part * l_part, 0.0)
            if float(np.max(basis)) <= 1.0e-14:
                continue
            active = basis > args.positivity_floor
            if not np.any(active):
                continue
            deficit_bases.append(basis)
            deficit_columns.append(integrate_velocity(grid, basis))
            upper = args.positivity_safety * float(
                np.min(base_f[active] / np.maximum(basis[active], 1.0e-300))
            )
            deficit_upper_bounds.append(max(upper, 0.0))

    if not deficit_columns:
        raise ValueError("no trapped deficit basis functions were generated")
    deficit_design = np.column_stack(deficit_columns)
    base_density = integrate_velocity(grid, base_f)
    base_field = radial_field_from_density(grid, base_density)
    deficit_field_design = np.column_stack([
        radial_field_from_source(grid, column)
        for column in deficit_columns
    ])
    # The density model is base_density - deficit_design @ a.  Equivalently,
    # fit deficit_design @ a ~= base_density - target_density with a >= 0.
    deficit_rhs = base_density - target_density
    field_rhs = e_template - base_field
    field_weight = math.sqrt(max(args.field_fit_weight, 0.0))
    if field_weight > 0.0:
        lsq_matrix = np.vstack([
            weights[:, None] * deficit_design,
            field_weight * weights[:, None] * deficit_field_design,
        ])
        lsq_rhs = np.concatenate([
            weights * deficit_rhs,
            field_weight * weights * field_rhs,
        ])
    else:
        lsq_matrix = weights[:, None] * deficit_design
        lsq_rhs = weights * deficit_rhs
    deficit_coefficients, optimizer_info = solve_deficit_coefficients(
        lsq_matrix,
        lsq_rhs,
        deficit_bases,
        base_f,
        np.asarray(deficit_upper_bounds),
        args,
    )
    f = base_f.copy()
    trapped_mass = 0.0
    for coefficient, basis in zip(deficit_coefficients, deficit_bases):
        if coefficient == 0.0:
            continue
        f -= coefficient * basis
        trapped_mass += coefficient * grid.dvr * grid.dvt * float(np.sum(basis))

    deficit_scale = 1.0
    min_f = float(np.min(f))
    if args.deficit_optimizer == "lsq-linear" and min_f < -args.positivity_floor:
        deficit_only = base_f - f
        low = 0.0
        high = 1.0
        for _ in range(48):
            mid = 0.5 * (low + high)
            trial = base_f - mid * deficit_only
            if float(np.min(trial)) >= -args.positivity_floor:
                low = mid
            else:
                high = mid
        deficit_scale = low
        f = base_f - deficit_scale * deficit_only
        trapped_mass *= deficit_scale
        deficit_coefficients *= deficit_scale

    density = integrate_velocity(grid, f)
    e_constructed = radial_field_from_density(grid, density)
    density_fit = (
        float(np.linalg.norm(density - target_density))
        / max(float(np.linalg.norm(target_density)), 1.0e-300)
    )
    field_fit = (
        float(np.linalg.norm(e_constructed - e_template))
        / max(float(np.linalg.norm(e_template)), 1.0e-300)
    )
    diagnostics = {
        "phi": phi,
        "target_density": target_density,
        "e_template": e_template,
        "constructed_density": density,
        "constructed_electric_field": e_constructed,
        "density_fit_relative_error": density_fit,
        "field_fit_relative_error": field_fit,
        "nonzero_basis_count": int(
            np.count_nonzero(pass_coefficients > 1.0e-14)
            + np.count_nonzero(deficit_coefficients > 1.0e-14)
        ),
        "background_scale": float(background_scale),
        "fit_model": "deficit",
        "deficit_scale": float(deficit_scale),
        "passing_raw_mass": float(passing_mass),
        "trapped_raw_mass": float(trapped_mass),
        "trapped_to_passing_raw_mass": float(
            trapped_mass / max(passing_mass, 1.0e-300)
        ),
        "pass_residual_norm": float(pass_residual),
        "deficit_lsq_cost": float(optimizer_info["optimizer_objective"]),
        "deficit_lsq_status": int(optimizer_info["optimizer_status"]),
        "deficit_lsq_optimality": float(optimizer_info["optimizer_optimality"]),
        **optimizer_info,
    }
    return f, diagnostics


def stationarity_residual(grid: RadialGrid,
                          f: np.ndarray,
                          electric_field: np.ndarray) -> float:
    vr, vt = velocity_mesh(grid)
    r = grid.r.reshape(grid.nr, 1, 1)
    df_dr = np.gradient(f, grid.dr, axis=0, edge_order=2)
    df_dvr = np.gradient(f, grid.dvr, axis=1, edge_order=2)
    df_dvt = np.gradient(f, grid.dvt, axis=2, edge_order=2)
    residual = (
        vr * df_dr
        + (vt * vt / np.maximum(r, 1.0e-14) - electric_field.reshape(grid.nr, 1, 1))
        * df_dvr
        - (vr * vt / np.maximum(r, 1.0e-14)) * df_dvt
    )
    numerator = math.sqrt(
        2.0 * math.pi * grid.dr * grid.dvr * grid.dvt
        * float(np.sum(grid.r[:, None, None] * residual * residual))
    )
    denominator = math.sqrt(
        2.0 * math.pi * grid.dr * grid.dvr * grid.dvt
        * float(np.sum(grid.r[:, None, None] * f * f))
    )
    return numerator / max(denominator, 1.0e-300)


def diagnostic(grid: RadialGrid,
               f: np.ndarray,
               construction: dict) -> DiskDiagnostic:
    density = integrate_velocity(grid, f)
    efield = radial_field_from_density(grid, density)
    vr, vt = velocity_mesh(grid)
    cell_weight = 2.0 * math.pi * grid.r[:, None, None] * grid.dr * grid.dvr * grid.dvt
    mass = float(np.sum(cell_weight * f))
    kinetic = 0.5 * float(np.sum(cell_weight * (vr * vr + vt * vt) * f))
    electric = math.pi * grid.dr * float(np.sum(grid.r * efield * efield))
    angular = float(np.sum(cell_weight * (grid.r[:, None, None] * vt) * f))
    trapped = construction["phi"].reshape(grid.nr, 1, 1) > 0.5 * (vr * vr + vt * vt)
    trapped_mass = float(np.sum(np.where(trapped, cell_weight * f, 0.0)))
    moment_theta = integrate_velocity(grid, vt * f)
    mean_rotation = moment_theta / np.maximum(density, 1.0e-14)
    edge = (np.abs(vr) > 0.75 * grid.vmax) | (np.abs(vt) > 0.75 * grid.vmax)
    edge_fraction = (
        float(np.sum(np.where(edge, np.maximum(f, 0.0), 0.0)))
        / max(float(np.sum(np.maximum(f, 0.0))), 1.0e-300)
    )
    return DiskDiagnostic(
        density_fit_relative_error=float(construction["density_fit_relative_error"]),
        field_fit_relative_error=float(construction["field_fit_relative_error"]),
        stationarity_residual_relative_l2=float(
            stationarity_residual(grid, f, efield)
        ),
        target_density_min=float(np.min(construction["target_density"])),
        target_density_max=float(np.max(construction["target_density"])),
        constructed_density_min=float(np.min(density)),
        constructed_density_max=float(np.max(density)),
        central_density=float(density[0]),
        central_phi=float(construction["phi"][0]),
        central_electric_field=float(efield[0]),
        mass=mass,
        kinetic_energy=kinetic,
        electric_energy=electric,
        total_angular_momentum=angular,
        trapped_mass_fraction=float(trapped_mass / max(mass, 1.0e-300)),
        mean_rotation_peak=float(np.max(mean_rotation)),
        min_f=float(np.min(f)),
        velocity_edge_fraction=edge_fraction,
        nonzero_basis_count=int(construction["nonzero_basis_count"]),
        background_scale=float(construction["background_scale"]),
        trapped_to_passing_raw_mass=float(construction["trapped_to_passing_raw_mass"]),
        deficit_scale=float(construction["deficit_scale"]),
        fit_model=str(construction["fit_model"]),
        deficit_optimizer=str(construction.get("deficit_optimizer", "none")),
        positivity_constraint_count=int(
            construction.get("positivity_constraint_count", 0)
        ),
        optimizer_success=bool(construction.get("optimizer_success", True)),
        optimizer_status=int(construction.get("optimizer_status", 0)),
        optimizer_objective=float(construction.get("optimizer_objective", 0.0)),
    )


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib
    matplotlib.use("Agg")


def write_plot(path: str,
               grid: RadialGrid,
               f: np.ndarray,
               construction: dict,
               diag: DiskDiagnostic) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    density = integrate_velocity(grid, f)
    efield = radial_field_from_density(grid, density)
    vr, vt = velocity_mesh(grid)
    moment_theta = integrate_velocity(grid, vt * f)
    mean_rotation = moment_theta / np.maximum(density, 1.0e-14)
    center_slice = f[0, :, :].T
    mid_index = grid.nr // 2
    mid_slice = f[mid_index, :, :].T

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), constrained_layout=True)
    axes[0, 0].plot(grid.r, construction["target_density"], label="target n")
    axes[0, 0].plot(grid.r, density, "--", label="constructed n")
    axes[0, 0].set_title("Poisson density")
    axes[0, 0].grid(alpha=0.25)
    axes[0, 0].legend()

    axes[0, 1].plot(grid.r, construction["e_template"], label="target E_r")
    axes[0, 1].plot(grid.r, efield, "--", label="constructed E_r")
    axes[0, 1].plot(grid.r, mean_rotation, ":", label="<v_theta>")
    axes[0, 1].set_title("Field and rotation")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend()

    extent = [grid.vr[0], grid.vr[-1], grid.vt[0], grid.vt[-1]]
    image0 = axes[1, 0].imshow(center_slice, origin="lower", extent=extent, aspect="auto")
    axes[1, 0].set_title("f(vr,vtheta) near center")
    axes[1, 0].set_xlabel("v_r")
    axes[1, 0].set_ylabel("v_theta")
    fig.colorbar(image0, ax=axes[1, 0], fraction=0.046, pad=0.04)

    image1 = axes[1, 1].imshow(mid_slice, origin="lower", extent=extent, aspect="auto")
    axes[1, 1].set_title("f(vr,vtheta) mid-radius")
    axes[1, 1].set_xlabel("v_r")
    axes[1, 1].set_ylabel("v_theta")
    fig.colorbar(image1, ax=axes[1, 1], fraction=0.046, pad=0.04)

    fig.suptitle(
        "radial disk BGK vortex  "
        f"fit_n={diag.density_fit_relative_error:.2e}, "
        f"fit_E={diag.field_fit_relative_error:.2e}, "
        f"res={diag.stationarity_residual_relative_l2:.2e}, "
        f"L={diag.total_angular_momentum:.2e}"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run(args: argparse.Namespace) -> dict:
    grid = make_grid(args.nr, args.nvr, args.nvt, args.radius, args.vmax)
    f, construction = construct_distribution(grid, args)
    diag = diagnostic(grid, f, construction)
    payload = {
        "config": vars(args),
        "diagnostic": asdict(diag),
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
    if args.plot:
        write_plot(args.plot, grid, f, construction, diag)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nr", type=int, default=64)
    parser.add_argument("--nvr", type=int, default=64)
    parser.add_argument("--nvt", type=int, default=64)
    parser.add_argument("--radius", type=float, default=5.0)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--potential-depth", type=float, default=0.08)
    parser.add_argument("--potential-width", type=float, default=1.5)
    parser.add_argument("--potential-sign", type=float, default=1.0)
    parser.add_argument("--rotation-frequency", type=float, default=0.8)
    parser.add_argument("--background-temperature", type=float, default=0.75)
    parser.add_argument("--fixed-background-scale", type=float, default=None)
    parser.add_argument("--fixed-trapped-fraction", type=float, default=0.01)
    parser.add_argument("--fit-model",
                        choices=("additive", "deficit"),
                        default="deficit")
    parser.add_argument("--pass-energy-count", type=int, default=16)
    parser.add_argument("--trapped-energy-count", type=int, default=10)
    parser.add_argument("--angular-count", type=int, default=10)
    parser.add_argument("--angular-max", type=float, default=0.0)
    parser.add_argument("--energy-width-factor", type=float, default=1.8)
    parser.add_argument("--angular-width-factor", type=float, default=1.2)
    parser.add_argument("--density-floor", type=float, default=0.05)
    parser.add_argument("--positivity-safety", type=float, default=0.85)
    parser.add_argument("--positivity-floor", type=float, default=1.0e-12)
    parser.add_argument("--lsq-max-iter", type=int, default=200)
    parser.add_argument("--field-fit-weight", type=float, default=1.0)
    parser.add_argument("--deficit-optimizer",
                        choices=("lsq-linear", "slsqp", "trust-constr"),
                        default="slsqp")
    parser.add_argument("--constraint-floor", type=float, default=1.0e-12)
    parser.add_argument("--max-positivity-constraints", type=int, default=50000)
    parser.add_argument("--minimize-max-iter", type=int, default=300)
    parser.add_argument("--minimize-ftol", type=float, default=1.0e-9)
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run(args)
    diag = payload["diagnostic"]
    print(
        f"radial disk BGK vortex "
        f"model={diag['fit_model']} "
        f"opt={diag['deficit_optimizer']} "
        f"fit_n={diag['density_fit_relative_error']:.6e} "
        f"fit_E={diag['field_fit_relative_error']:.6e} "
        f"res={diag['stationarity_residual_relative_l2']:.6e} "
        f"n=[{diag['constructed_density_min']:.6g},{diag['constructed_density_max']:.6g}] "
        f"Lz={diag['total_angular_momentum']:.6e} "
        f"trap_frac={diag['trapped_mass_fraction']:.6e} "
        f"trap/pass={diag['trapped_to_passing_raw_mass']:.6e} "
        f"deficit_scale={diag['deficit_scale']:.6e} "
        f"constraints={diag['positivity_constraint_count']} "
        f"opt_success={diag['optimizer_success']} "
        f"max_u_theta={diag['mean_rotation_peak']:.6e} "
        f"min_f={diag['min_f']:.6e} "
        f"edge={diag['velocity_edge_fraction']:.6e}"
    )
    if args.output:
        print(f"Wrote {args.output}")
    if args.plot:
        print(f"Wrote {args.plot}")


if __name__ == "__main__":
    main()
