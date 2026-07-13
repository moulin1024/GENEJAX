"""Direct self-consistent rotating BGK-vortex construction for 2D2V VP.

The prototype chooses a centered periodic potential template ``phi(x,y)``,
computes the Poisson-consistent target density

    n_target = 1 + Laplacian(phi),

and fits a nonnegative distribution of the form

    f(x,y,vx,vy) = F(H, Lz),
    H  = |v|^2 / 2 - phi(x,y),
    Lz = (x-x0) vy - (y-y0) vx,

so that ``int f dv`` matches ``n_target`` as closely as possible.  The fit uses
nonnegative Gaussian radial-basis functions in ``(H, Lz)``.  Picking only
nonnegative angular-momentum centers biases the fitted BGK vortex into a
co-rotating state while preserving positivity.

This is an approximate periodic-box BGK construction: the Gaussian potential
is localized enough that the radial invariant picture is meaningful near the
center, but the square periodic domain is not globally axisymmetric.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from dataclasses import asdict

import numpy as onp
from scipy.optimize import nnls

from ...array_backend import asnumpy, np, set_backend, to_scalar
from .rotating_bgk_vortex import (
    Diagnostic,
    centered_coordinates,
    diagnostic,
    edge_fraction,
    gif_frame,
    integrate_velocity,
    local_moments,
    make_grid,
    poisson_field,
    rk4_step,
    velocity_mesh,
    write_gif,
    write_plot,
    write_snapshot,
)


def spectral_laplacian_2d(value: onp.ndarray,
                          kx: onp.ndarray,
                          ky: onp.ndarray) -> onp.ndarray:
    value_hat = onp.fft.fft2(value)
    k2 = kx[:, None] * kx[:, None] + ky[None, :] * ky[None, :]
    return onp.fft.ifft2(-k2 * value_hat).real


def spectral_gradient_2d(value: onp.ndarray,
                         kx: onp.ndarray,
                         ky: onp.ndarray) -> tuple[onp.ndarray, onp.ndarray]:
    value_hat = onp.fft.fft2(value)
    gx = onp.fft.ifft2(1j * kx[:, None] * value_hat).real
    gy = onp.fft.ifft2(1j * ky[None, :] * value_hat).real
    return gx, gy


def periodic_gaussian_potential(grid,
                                *,
                                depth: float,
                                radius: float,
                                sign: float) -> onp.ndarray:
    xc, yc, r, _theta = centered_coordinates(grid)
    r_cpu = onp.asarray(asnumpy(r))
    radius2 = max(radius * radius, 1.0e-14)
    phi = sign * depth * onp.exp(-0.5 * r_cpu * r_cpu / radius2)
    phi -= float(onp.mean(phi))
    return phi


def normalized_gaussian_basis(value: onp.ndarray,
                              centers: onp.ndarray,
                              width: float) -> onp.ndarray:
    width = max(float(width), 1.0e-12)
    z = (value[..., None] - centers.reshape((1,) * value.ndim + (-1,))) / width
    return onp.exp(-0.5 * z * z)


def construct_bgk_distribution(grid,
                               *,
                               potential_depth: float,
                               potential_radius: float,
                               potential_sign: float,
                               basis_family: str,
                               background_temperature: float,
                               fixed_background_scale: float | None,
                               fixed_trapped_fraction: float,
                               rotation_frequency: float,
                               angular_invariant: str,
                               energy_basis_count: int,
                               angular_basis_count: int,
                               angular_max: float,
                               energy_width_factor: float,
                               angular_width_factor: float,
                               density_floor: float) -> tuple[onp.ndarray, dict]:
    phi = periodic_gaussian_potential(
        grid,
        depth=potential_depth,
        radius=potential_radius,
        sign=potential_sign,
    )
    kx = onp.asarray(asnumpy(grid.kx))
    ky = onp.asarray(asnumpy(grid.ky))
    lap_phi = spectral_laplacian_2d(phi, kx, ky)
    target_density = 1.0 + lap_phi
    min_target = float(onp.min(target_density))
    if min_target <= density_floor:
        raise ValueError(
            "target density became nonpositive; reduce --potential-depth, "
            "increase --potential-radius, or change --potential-sign"
        )

    vx = onp.asarray(asnumpy(grid.vx)).reshape(1, 1, grid.nvx, 1)
    vy = onp.asarray(asnumpy(grid.vy)).reshape(1, 1, 1, grid.nvy)
    xc, yc, _r, _theta = centered_coordinates(grid)
    xc_cpu = onp.asarray(asnumpy(xc))
    yc_cpu = onp.asarray(asnumpy(yc))
    kinetic = 0.5 * (vx * vx + vy * vy)
    hamiltonian = kinetic - phi[:, :, None, None]
    local_angular = (
        xc_cpu[:, :, None, None] * vy
        - yc_cpu[:, :, None, None] * vx
    )
    if angular_invariant == "local-lz":
        angular = local_angular
    elif angular_invariant == "periodic-swirl":
        wave = 2.0 * math.pi / grid.length
        swirl_x = -onp.sin(wave * yc_cpu)
        swirl_y = onp.sin(wave * xc_cpu)
        angular = swirl_x[:, :, None, None] * vx + swirl_y[:, :, None, None] * vy
    else:
        raise ValueError(f"unknown angular invariant: {angular_invariant!r}")
    rotating_invariant = hamiltonian - rotation_frequency * angular

    h_min = float(onp.percentile(hamiltonian, 0.2))
    h_max = float(onp.percentile(hamiltonian, 92.0))
    if basis_family == "trapped-passing":
        trapped_count = max(3, energy_basis_count // 2)
        passing_count = max(3, energy_basis_count)
        trapped_values = rotating_invariant[hamiltonian < 0.0]
        if trapped_values.size == 0:
            raise ValueError("chosen potential has no trapped H<0 region")
        trapped_k_min = float(onp.percentile(trapped_values, 0.2))
        trapped_k_max = float(onp.percentile(trapped_values, 99.0))
        trapped_energy_centers = onp.linspace(trapped_k_min, trapped_k_max, trapped_count)
        passing_energy_centers = onp.linspace(0.0, h_max, passing_count)
        trapped_energy_width = energy_width_factor * (
            trapped_energy_centers[1] - trapped_energy_centers[0]
            if trapped_count > 1 else max(trapped_k_max - trapped_k_min, 1.0)
        )
        passing_energy_width = energy_width_factor * (
            passing_energy_centers[1] - passing_energy_centers[0]
            if passing_count > 1 else max(h_max, 1.0)
        )
        energy_centers = onp.concatenate([
            trapped_energy_centers,
            passing_energy_centers,
        ])
        energy_width = float(max(abs(trapped_energy_width), abs(passing_energy_width)))
    else:
        energy_centers = onp.linspace(h_min, h_max, energy_basis_count)
        if energy_basis_count > 1:
            energy_width = energy_width_factor * (energy_centers[1] - energy_centers[0])
        else:
            energy_width = energy_width_factor * max(h_max - h_min, 1.0)
        trapped_energy_centers = onp.asarray([], dtype=float)
        passing_energy_centers = onp.asarray([], dtype=float)
        trapped_energy_width = energy_width
        passing_energy_width = energy_width
    if angular_max <= 0.0:
        angular_extent = float(onp.percentile(onp.abs(angular), 80.0))
    else:
        angular_extent = angular_max
    angular_centers = onp.linspace(0.0, angular_extent, angular_basis_count)
    if angular_basis_count > 1:
        angular_width = angular_width_factor * (
            angular_centers[1] - angular_centers[0]
        )
    else:
        angular_width = angular_width_factor * max(angular_extent, 1.0)

    target = target_density.reshape(grid.nx * grid.ny)
    columns: list[onp.ndarray] = []
    basis_specs: list[tuple[str, float, float]] = []
    fixed_trapped_basis = onp.zeros_like(hamiltonian)
    fixed_trapped_density_column = onp.zeros(grid.nx * grid.ny)
    fixed_trapped_coefficient = 0.0
    if basis_family == "trapped-passing" and fixed_trapped_fraction > 0.0:
        trapped_mask_for_seed = hamiltonian < 0.0
        l_seed = angular_centers[-1] if angular_centers.size else 0.0
        h_seed_parts = [
            onp.exp(-0.5 * ((rotating_invariant - h_center) / trapped_energy_width) ** 2)
            for h_center in trapped_energy_centers
        ]
        if h_seed_parts:
            h_seed = onp.sum(onp.stack(h_seed_parts, axis=0), axis=0)
        else:
            h_seed = onp.ones_like(hamiltonian)
        l_seed_part = onp.exp(-0.5 * ((angular - l_seed) / angular_width) ** 2)
        fixed_trapped_basis = onp.where(trapped_mask_for_seed, h_seed * l_seed_part, 0.0)
        fixed_trapped_density = (
            grid.dvx * grid.dvy * onp.sum(fixed_trapped_basis, axis=(2, 3))
        )
        mean_seed_density = float(onp.mean(fixed_trapped_density))
        if mean_seed_density <= 0.0:
            raise ValueError("fixed trapped basis has zero velocity integral")
        fixed_trapped_coefficient = fixed_trapped_fraction / mean_seed_density
        fixed_trapped_density_column = (
            fixed_trapped_coefficient * fixed_trapped_density.reshape(grid.nx * grid.ny)
        )
    background_temperature = max(background_temperature, 1.0e-12)
    background = onp.exp(
        -0.5 * (vx * vx + vy * vy) / background_temperature
    ) / (2.0 * math.pi * background_temperature)
    background_density = grid.dvx * grid.dvy * onp.sum(background, axis=(2, 3))
    background_column = (
        onp.ones(grid.nx * grid.ny) * float(background_density.ravel()[0])
    )
    fixed_background = fixed_background_scale is not None
    if not fixed_background:
        columns.append(background_column)
        basis_specs.append(("background", math.nan, math.nan))
    if basis_family == "trapped-passing":
        passing_mask = hamiltonian >= 0.0
        trapped_mask = ~passing_mask
        for h_center in passing_energy_centers:
            h_part = onp.exp(
                -0.5 * ((hamiltonian - h_center) / passing_energy_width) ** 2
            )
            basis = onp.where(passing_mask, h_part, 0.0)
            density_column = grid.dvx * grid.dvy * onp.sum(basis, axis=(2, 3))
            columns.append(density_column.reshape(grid.nx * grid.ny))
            basis_specs.append(("passing", float(h_center), 0.0))
        for h_center in trapped_energy_centers:
            h_part = onp.exp(
                -0.5 * ((rotating_invariant - h_center) / trapped_energy_width) ** 2
            )
            for l_center in angular_centers:
                l_part = onp.exp(-0.5 * ((angular - l_center) / angular_width) ** 2)
                basis = onp.where(trapped_mask, h_part * l_part, 0.0)
                density_column = grid.dvx * grid.dvy * onp.sum(basis, axis=(2, 3))
                columns.append(density_column.reshape(grid.nx * grid.ny))
                basis_specs.append(("trapped", float(h_center), float(l_center)))
    elif basis_family == "gaussian":
        for h_center in energy_centers:
            h_part = onp.exp(-0.5 * ((hamiltonian - h_center) / energy_width) ** 2)
            for l_center in angular_centers:
                l_part = onp.exp(-0.5 * ((angular - l_center) / angular_width) ** 2)
                basis = h_part * l_part
                density_column = (
                    grid.dvx * grid.dvy * onp.sum(basis, axis=(2, 3))
                )
                columns.append(density_column.reshape(grid.nx * grid.ny))
                basis_specs.append(("gaussian", float(h_center), float(l_center)))
    else:
        raise ValueError(f"unknown basis family: {basis_family!r}")
    design = onp.column_stack(columns)
    if fixed_background:
        background_scale = float(fixed_background_scale)
        residual_target = (
            target
            - background_scale * background_column
            - fixed_trapped_density_column
        )
        if float(onp.min(residual_target)) < -1.0e-12:
            raise ValueError(
                "fixed background/trapped population is too large for the target density"
            )
        coefficients, residual_norm = nnls(design, onp.maximum(residual_target, 0.0))
        fitted_density = (
            background_scale * background_column
            + fixed_trapped_density_column
            + design @ coefficients
        )
        full_coefficients = onp.concatenate([[background_scale], coefficients])
        full_basis_specs = [("background", math.nan, math.nan), *basis_specs]
    else:
        coefficients, residual_norm = nnls(design, target)
        fitted_density = design @ coefficients
        full_coefficients = coefficients
        full_basis_specs = basis_specs
    relative_density_error = (
        float(onp.linalg.norm(fitted_density - target))
        / max(float(onp.linalg.norm(target)), 1.0e-300)
    )

    f = onp.zeros((grid.nx, grid.ny, grid.nvx, grid.nvy), dtype=float)
    f += fixed_trapped_coefficient * fixed_trapped_basis
    passing_mass = 0.0
    trapped_mass = (
        fixed_trapped_coefficient * grid.dvx * grid.dvy * float(onp.sum(fixed_trapped_basis))
    )
    gaussian_mass = 0.0
    for coefficient, (kind, h_center, l_center) in zip(full_coefficients, full_basis_specs):
        if coefficient == 0.0:
            continue
        if kind == "background":
            f += coefficient * background
        elif kind == "passing":
            h_part = onp.exp(
                -0.5 * ((hamiltonian - h_center) / passing_energy_width) ** 2
            )
            basis = onp.where(hamiltonian >= 0.0, h_part, 0.0)
            f += coefficient * basis
            passing_mass += coefficient * grid.dvx * grid.dvy * float(onp.sum(basis))
        elif kind == "trapped":
            h_part = onp.exp(
                -0.5 * ((rotating_invariant - h_center) / trapped_energy_width) ** 2
            )
            l_part = onp.exp(-0.5 * ((angular - l_center) / angular_width) ** 2)
            basis = onp.where(hamiltonian < 0.0, h_part * l_part, 0.0)
            f += coefficient * basis
            trapped_mass += coefficient * grid.dvx * grid.dvy * float(onp.sum(basis))
        else:
            h_part = onp.exp(-0.5 * ((hamiltonian - h_center) / energy_width) ** 2)
            l_part = onp.exp(-0.5 * ((angular - l_center) / angular_width) ** 2)
            basis = h_part * l_part
            f += coefficient * basis
            gaussian_mass += coefficient * grid.dvx * grid.dvy * float(onp.sum(basis))
    density = grid.dvx * grid.dvy * onp.sum(f, axis=(2, 3))
    mean_density = float(onp.mean(density))
    f /= max(mean_density, 1.0e-300)
    density /= max(mean_density, 1.0e-300)
    target_density_normalized = target_density / float(onp.mean(target_density))
    relative_density_error = (
        float(onp.linalg.norm(density - target_density_normalized))
        / max(float(onp.linalg.norm(target_density_normalized)), 1.0e-300)
    )

    ex_template, ey_template = spectral_gradient_2d(-phi, kx, ky)
    return f, {
        "potential_min": float(onp.min(phi)),
        "potential_max": float(onp.max(phi)),
        "target_density_min": float(onp.min(target_density_normalized)),
        "target_density_max": float(onp.max(target_density_normalized)),
        "constructed_density_min": float(onp.min(density)),
        "constructed_density_max": float(onp.max(density)),
        "density_fit_relative_error": float(relative_density_error),
        "nnls_residual_norm": float(residual_norm),
        "nonzero_basis_count": int(onp.count_nonzero(coefficients > 1.0e-14)),
        "background_coefficient": float(full_coefficients[0]),
        "fixed_trapped_fraction": float(fixed_trapped_fraction),
        "fixed_trapped_coefficient": float(fixed_trapped_coefficient),
        "basis_family": basis_family,
        "angular_invariant": angular_invariant,
        "passing_raw_mass": float(passing_mass),
        "trapped_raw_mass": float(trapped_mass),
        "gaussian_raw_mass": float(gaussian_mass),
        "trapped_to_passing_raw_mass": float(
            trapped_mass / max(passing_mass, 1.0e-300)
        ),
        "energy_centers": [float(item) for item in energy_centers],
        "trapped_energy_centers": [float(item) for item in trapped_energy_centers],
        "passing_energy_centers": [float(item) for item in passing_energy_centers],
        "angular_centers": [float(item) for item in angular_centers],
        "energy_width": float(energy_width),
        "trapped_energy_width": float(trapped_energy_width),
        "passing_energy_width": float(passing_energy_width),
        "angular_width": float(angular_width),
        "template_ex": ex_template,
        "template_ey": ey_template,
    }


def field_fit_error(grid, f, construction: dict) -> float:
    ex, ey, _density = poisson_field(grid, np.asarray(f))
    ex_cpu = onp.asarray(asnumpy(ex))
    ey_cpu = onp.asarray(asnumpy(ey))
    template_ex = construction["template_ex"]
    template_ey = construction["template_ey"]
    numerator = math.sqrt(
        grid.dx * grid.dy * float(
            onp.sum((ex_cpu - template_ex) ** 2 + (ey_cpu - template_ey) ** 2)
        )
    )
    denominator = math.sqrt(
        grid.dx * grid.dy * float(onp.sum(template_ex ** 2 + template_ey ** 2))
    )
    return numerator / max(denominator, 1.0e-300)


def run(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(args.nx, args.ny, args.nvx, args.nvy, args.length, args.vmax)
    f_cpu, construction = construct_bgk_distribution(
        grid,
        potential_depth=args.potential_depth,
        potential_radius=args.potential_radius,
        potential_sign=args.potential_sign,
        basis_family=args.basis_family,
        background_temperature=args.background_temperature,
        fixed_background_scale=args.fixed_background_scale,
        fixed_trapped_fraction=args.fixed_trapped_fraction,
        rotation_frequency=args.rotation_frequency,
        angular_invariant=args.angular_invariant,
        energy_basis_count=args.energy_basis_count,
        angular_basis_count=args.angular_basis_count,
        angular_max=args.angular_max,
        energy_width_factor=args.energy_width_factor,
        angular_width_factor=args.angular_width_factor,
        density_floor=args.density_floor,
    )
    fit_error = field_fit_error(grid, f_cpu, construction)
    f = np.asarray(f_cpu)
    ex0, ey0, density0 = poisson_field(grid, f)
    initial_mass = grid.dx * grid.dy * to_scalar(np.sum(density0))
    _density0, _ux0, _uy0, second0, _temperature0 = local_moments(grid, f)
    initial_energy = (
        0.5 * grid.dx * grid.dy * to_scalar(np.sum(second0))
        + 0.5 * grid.dx * grid.dy * to_scalar(np.sum(ex0 * ex0 + ey0 * ey0))
    )
    initial_max_density = to_scalar(np.max(density0))
    steps = math.ceil(args.tfinal / args.dt)
    time = 0.0
    records: list[Diagnostic] = []
    frames = []
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            records.append(
                diagnostic(
                    grid,
                    f,
                    step=step,
                    time=time,
                    initial_mass=initial_mass,
                    initial_energy=initial_energy,
                    initial_max_density=initial_max_density,
                )
            )
        if args.gif and (step % args.gif_every == 0 or step == steps):
            frames.append(gif_frame(grid, f, time))
        if step == steps:
            break
        f = rk4_step(grid, f, args.dt)
        time += args.dt

    serializable_construction = {
        key: value
        for key, value in construction.items()
        if key not in {"template_ex", "template_ey"}
    }
    serializable_construction["field_fit_relative_error"] = float(fit_error)
    payload = {
        "config": vars(args),
        "construction": serializable_construction,
        "diagnostics": [asdict(item) for item in records],
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
    if args.plot:
        write_plot(args.plot, payload)
    if args.snapshot:
        write_snapshot(args.snapshot, grid, f, time)
    if args.gif:
        write_gif(args.gif, frames, grid, args.gif_fps)
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--ny", type=int, default=32)
    parser.add_argument("--nvx", type=int, default=32)
    parser.add_argument("--nvy", type=int, default=32)
    parser.add_argument("--length", type=float, default=2.0 * math.pi)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.002)
    parser.add_argument("--tfinal", type=float, default=0.5)
    parser.add_argument("--record-every", type=int, default=25)
    parser.add_argument("--potential-depth", type=float, default=0.08)
    parser.add_argument("--potential-radius", type=float, default=1.35)
    parser.add_argument("--potential-sign", type=float, default=1.0)
    parser.add_argument("--basis-family",
                        choices=("gaussian", "trapped-passing"),
                        default="trapped-passing")
    parser.add_argument("--background-temperature", type=float, default=0.75)
    parser.add_argument("--fixed-background-scale", type=float, default=None)
    parser.add_argument("--fixed-trapped-fraction", type=float, default=0.0)
    parser.add_argument("--rotation-frequency", type=float, default=0.0)
    parser.add_argument("--angular-invariant",
                        choices=("local-lz", "periodic-swirl"),
                        default="periodic-swirl")
    parser.add_argument("--energy-basis-count", type=int, default=10)
    parser.add_argument("--angular-basis-count", type=int, default=9)
    parser.add_argument("--angular-max", type=float, default=5.0)
    parser.add_argument("--energy-width-factor", type=float, default=1.25)
    parser.add_argument("--angular-width-factor", type=float, default=1.4)
    parser.add_argument("--density-floor", type=float, default=0.05)
    parser.add_argument("--array-backend", choices=("numpy", "cupy"), default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    parser.add_argument("--snapshot", default=None)
    parser.add_argument("--gif", default=None)
    parser.add_argument("--gif-every", type=int, default=50)
    parser.add_argument("--gif-fps", type=int, default=10)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run(args)
    final = payload["diagnostics"][-1]
    construction = payload["construction"]
    print(
        f"finished t={final['time']:.6g} "
        f"basis={construction['basis_family']} "
        f"fit_n={construction['density_fit_relative_error']:.6e} "
        f"fit_E={construction['field_fit_relative_error']:.6e} "
        f"trap/pass={construction['trapped_to_passing_raw_mass']:.6e} "
        f"target_n=[{construction['target_density_min']:.6g},"
        f"{construction['target_density_max']:.6g}] "
        f"max_density={final['max_density']:.6e} "
        f"density_gain={final['density_gain_to_initial']:.6e} "
        f"central_density={final['central_density']:.6e} "
        f"Lz={final['total_angular_momentum']:.6e} "
        f"E={final['electric_energy']:.6e} "
        f"energy_drift={final['energy_drift']:.6e} "
        f"mass_drift={final['mass_drift']:.6e} "
        f"min_f={final['min_f']:.6e} "
        f"edge={final['high_velocity_edge_fraction']:.6e}"
    )
    for key in ("output", "plot", "snapshot", "gif"):
        value = payload["config"].get(key)
        if value:
            print(f"Wrote {value}")


if __name__ == "__main__":
    main()
