"""Approximate BGK initial states for 1D1V Vlasov-Poisson storage.

This benchmark constructs a positive physical distribution that depends on
the single-particle energy

    H(x, v) = v^2 / 2 - phi0 cos(k x),

projects it to the Hermite representation, and releases it under the
self-consistent Vlasov-Poisson dynamics.  It is an approximate BGK family, not
an exact nonlinear Poisson-BGK solve; the output reports self-consistency
residuals and positivity diagnostics.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as onp
from scipy.optimize import nnls

from ...array_backend import np, set_backend, to_scalar
from .controlled_storage_mvp import modal_electric_energy, port_power_into_plasma
from .frozen_spectrum import (
    Array,
    Grid,
    initial_distribution,
    make_grid,
    make_streaming_factor,
    poisson_field,
    project_dealiased_2d,
    time_step_rk4,
)
from .matched_load_storage import integrate_signed_work, matched_load_field
from .storage_mvp import (
    electric_energy,
    mass,
    min_distribution_value,
    parse_float_list,
    storage_tail_fractions,
    total_energy,
)


@dataclass
class BgkSample:
    time: float
    self_electric_energy: float
    storage_mode_energy: float
    total_energy: float
    load_power_in: float
    cumulative_load_work: float
    load_injected_work: float
    load_extracted_work: float
    mass: float
    min_f: float
    high_v_fraction: float


@dataclass
class BgkResult:
    construction: str
    phi0: float
    potential_sign: float
    trapped_beta: float
    hold_time: float
    load_gamma: float
    initial_excess_energy: float
    initial_storage_mode_energy: float
    hold_storage_mode_energy: float
    max_storage_mode_energy_before_load: float
    electric_retention_to_initial: float
    load_extracted_work: float
    load_ratio_to_initial_excess: float
    load_ratio_to_initial_electric: float
    template_field_l2: float
    self_field_l2: float
    template_self_field_relative_error: float
    density_fit_relative_error: float
    passing_scale: float
    max_energy_balance_error: float
    max_mass_drift: float
    min_f: float
    max_high_v_fraction: float
    samples: list[BgkSample]


def normalized_hermite_polynomials(modes: int, velocity: onp.ndarray) -> onp.ndarray:
    values = onp.zeros((modes, velocity.size), dtype=float)
    if modes == 0:
        return values
    values[0, :] = 1.0
    if modes == 1:
        return values
    values[1, :] = velocity
    for mode in range(1, modes - 1):
        values[mode + 1, :] = (
            velocity * values[mode, :] / math.sqrt(mode + 1)
            - math.sqrt(mode / (mode + 1)) * values[mode - 1, :]
        )
    return values


def trapezoid(value: onp.ndarray,
              coordinate: onp.ndarray,
              *,
              axis: int) -> onp.ndarray:
    return onp.trapezoid(value, coordinate, axis=axis)


def approximate_bgk_physical(x: onp.ndarray,
                             velocity: onp.ndarray,
                             *,
                             k_wave: float,
                             mode: int,
                             phi0: float,
                             potential_sign: float,
                             trapped_beta: float) -> onp.ndarray:
    theta = mode * k_wave * x[:, None]
    v = velocity[None, :]
    hamiltonian = 0.5 * v * v + potential_sign * phi0 * onp.cos(theta)
    separatrix = phi0
    f_sep = math.exp(-separatrix) / math.sqrt(2.0 * math.pi)
    passing = onp.exp(-hamiltonian) / math.sqrt(2.0 * math.pi)
    trapped = f_sep * onp.exp(-trapped_beta * (hamiltonian - separatrix))
    physical = onp.where(hamiltonian < separatrix, trapped, passing)
    density = trapezoid(physical, velocity, axis=1)
    mean_density = float(onp.mean(density))
    if mean_density <= 0.0:
        raise ValueError("constructed BGK distribution has nonpositive mean density")
    return physical / mean_density


def project_physical_to_hermite(grid: Grid,
                                physical: onp.ndarray,
                                velocity: onp.ndarray) -> Array:
    polynomials = normalized_hermite_polynomials(grid.nv, velocity)
    coeffs = trapezoid(
        physical[:, None, :] * polynomials[None, :, :],
        velocity,
        axis=2,
    )
    return project_dealiased_2d(grid, np.asarray(coeffs))


def approximate_bgk_initial_state(grid: Grid,
                                  *,
                                  phi0: float,
                                  potential_sign: float,
                                  trapped_beta: float,
                                  mode: int,
                                  projection_velocity_points: int) -> Array:
    velocity = onp.linspace(
        -grid.vmax,
        grid.vmax,
        max(projection_velocity_points, 4 * grid.nv),
    )
    x = onp.asarray(grid.x)
    physical = approximate_bgk_physical(
        x,
        velocity,
        k_wave=grid.k_wave,
        mode=mode,
        phi0=phi0,
        potential_sign=potential_sign,
        trapped_beta=trapped_beta,
    )
    return project_physical_to_hermite(grid, physical, velocity)


def self_consistent_potential(grid: Grid,
                              *,
                              potential_depth: float,
                              potential_sign: float,
                              mode: int) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    x = onp.asarray(grid.x)
    theta = mode * grid.k_wave * x
    wave = mode * grid.k_wave
    psi = 0.5 * potential_depth * (1.0 + potential_sign * onp.cos(theta))
    target_density = 1.0 - 0.5 * potential_depth * potential_sign * wave * wave * onp.cos(theta)
    target_efield = 0.5 * potential_depth * potential_sign * wave * onp.sin(theta)
    if onp.min(target_density) <= 0.0:
        raise ValueError(
            "target Poisson density is nonpositive; reduce phi0/potential depth"
        )
    return psi, target_density, target_efield


def trapped_hat_basis(hamiltonian: onp.ndarray,
                      *,
                      potential_depth: float,
                      basis_count: int) -> onp.ndarray:
    centers = onp.linspace(-potential_depth, 0.0, basis_count)
    if basis_count <= 1:
        width = max(potential_depth, 1.0e-12)
    else:
        width = centers[1] - centers[0]
    scaled = onp.abs(
        (hamiltonian[:, :, None] - centers[None, None, :]) / max(width, 1.0e-12)
    )
    return onp.maximum(1.0 - scaled, 0.0)


def self_consistent_bgk_physical(grid: Grid,
                                 velocity: onp.ndarray,
                                 *,
                                 potential_depth: float,
                                 potential_sign: float,
                                 mode: int,
                                 basis_count: int,
                                 passing_temperature: float,
                                 fixed_passing_scale: float | None = None,
                                 ) -> tuple[onp.ndarray, onp.ndarray, dict[str, float]]:
    psi, target_density, target_efield = self_consistent_potential(
        grid,
        potential_depth=potential_depth,
        potential_sign=potential_sign,
        mode=mode,
    )
    v = velocity[None, :]
    hamiltonian = 0.5 * v * v - psi[:, None]
    passing = hamiltonian >= 0.0
    trapped = ~passing
    temperature = max(passing_temperature, 1.0e-12)
    passing_distribution = (
        onp.exp(-hamiltonian / temperature)
        / math.sqrt(2.0 * math.pi * temperature)
    )
    passing_density = trapezoid(
        onp.where(passing, passing_distribution, 0.0),
        velocity,
        axis=1,
    )
    hats = trapped_hat_basis(
        hamiltonian,
        potential_depth=potential_depth,
        basis_count=basis_count,
    )
    hats = onp.where(trapped[:, :, None], hats, 0.0)
    trapped_density_columns = onp.stack([
        trapezoid(hats[:, :, column], velocity, axis=1)
        for column in range(basis_count)
    ], axis=1)
    if fixed_passing_scale is None:
        design = onp.column_stack([passing_density, trapped_density_columns])
        coefficients, residual_norm = nnls(design, target_density)
        passing_scale = float(coefficients[0])
        trapped_coefficients = coefficients[1:]
        fitted_density = design @ coefficients
    else:
        passing_scale = float(fixed_passing_scale)
        rhs = target_density - passing_scale * passing_density
        trapped_coefficients, residual_norm = nnls(trapped_density_columns, rhs)
        fitted_density = passing_scale * passing_density + (
            trapped_density_columns @ trapped_coefficients
        )
    relative_error = (
        float(onp.linalg.norm(fitted_density - target_density))
        / max(float(onp.linalg.norm(target_density)), 1.0e-300)
    )
    physical = onp.where(
        passing,
        passing_scale * passing_distribution,
        onp.sum(hats * trapped_coefficients[None, None, :], axis=2),
    )
    diagnostics = {
        "density_fit_relative_error": relative_error,
        "density_fit_residual_norm": float(residual_norm),
        "passing_scale": passing_scale,
        "min_target_density": float(onp.min(target_density)),
        "min_f_physical": float(onp.min(physical)),
    }
    return physical, target_efield, diagnostics


def self_consistent_bgk_initial_state(grid: Grid,
                                      *,
                                      potential_depth: float,
                                      potential_sign: float,
                                      mode: int,
                                      projection_velocity_points: int,
                                      basis_count: int,
                                      passing_temperature: float,
                                      fixed_passing_scale: float | None
                                      ) -> tuple[Array, Array, dict[str, float]]:
    velocity = onp.linspace(
        -grid.vmax,
        grid.vmax,
        max(projection_velocity_points, 4 * grid.nv),
    )
    physical, target_efield, diagnostics = self_consistent_bgk_physical(
        grid,
        velocity,
        potential_depth=potential_depth,
        potential_sign=potential_sign,
        mode=mode,
        basis_count=basis_count,
        passing_temperature=passing_temperature,
        fixed_passing_scale=fixed_passing_scale,
    )
    return (
        project_physical_to_hermite(grid, physical, velocity),
        np.asarray(target_efield),
        diagnostics,
    )


def template_field(grid: Grid,
                   *,
                   phi0: float,
                   potential_sign: float,
                   mode: int) -> Array:
    theta = mode * grid.k_wave * grid.x
    return -potential_sign * phi0 * mode * grid.k_wave * np.sin(theta)


def controlled_step(grid: Grid,
                    time: float,
                    f: Array,
                    dt: float,
                    *,
                    load_start: float,
                    load_duration: float,
                    load_gamma: float,
                    load_mode: int,
                    streaming: object | None) -> Array:
    def field_at(stage_time: float, stage_f: Array) -> Array:
        self_efield, _charge = poisson_field(grid, stage_f, assume_dealiased=True)
        load = matched_load_field(
            grid,
            stage_f,
            stage_time,
            load_modes=(load_mode,),
            load_start=load_start,
            load_duration=load_duration,
            load_gamma=load_gamma,
        )
        return self_efield + load

    return time_step_rk4(
        grid,
        time,
        f,
        dt,
        field_at,
        time_integrator="integrating-factor",
        streaming=streaming,
    )


def load_power(grid: Grid,
               f: Array,
               time: float,
               *,
               load_start: float,
               load_duration: float,
               load_gamma: float,
               load_mode: int) -> float:
    load = matched_load_field(
        grid,
        f,
        time,
        load_modes=(load_mode,),
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
    )
    return port_power_into_plasma(grid, f, load)


def sample_state(grid: Grid,
                 f: Array,
                 time: float,
                 *,
                 storage_mode: int,
                 load_start: float,
                 load_duration: float,
                 load_gamma: float,
                 load_mode: int,
                 cumulative_load_work: float,
                 load_injected_work: float,
                 load_extracted_work: float) -> BgkSample:
    self_efield, _charge = poisson_field(grid, f)
    _high_k, high_v = storage_tail_fractions(grid, f)
    return BgkSample(
        time=float(time),
        self_electric_energy=electric_energy(grid, self_efield),
        storage_mode_energy=modal_electric_energy(grid, self_efield, storage_mode),
        total_energy=total_energy(grid, f, self_efield),
        load_power_in=float(load_power(
            grid,
            f,
            time,
            load_start=load_start,
            load_duration=load_duration,
            load_gamma=load_gamma,
            load_mode=load_mode,
        )),
        cumulative_load_work=float(cumulative_load_work),
        load_injected_work=float(load_injected_work),
        load_extracted_work=float(load_extracted_work),
        mass=mass(grid, f),
        min_f=min_distribution_value(grid, f),
        high_v_fraction=float(high_v),
    )


def nearest_sample(samples: list[BgkSample], target_time: float) -> BgkSample:
    return min(samples, key=lambda item: abs(item.time - target_time))


def run_case(grid: Grid,
             streaming: object,
             *,
             phi0: float,
             potential_sign: float,
             trapped_beta: float,
             hold_time: float,
             load_gamma: float,
             args: argparse.Namespace) -> BgkResult:
    load_start = hold_time
    tfinal = load_start + args.load_duration + args.post_window
    steps = math.ceil(tfinal / args.dt)
    tfinal = steps * args.dt

    density_fit_relative_error = 0.0
    passing_scale = 1.0
    if args.construction == "self-consistent":
        f, template_e, fit_diagnostics = self_consistent_bgk_initial_state(
            grid,
            potential_depth=phi0,
            potential_sign=potential_sign,
            mode=args.storage_mode,
            projection_velocity_points=args.projection_velocity_points,
            basis_count=args.trapped_basis_count,
            passing_temperature=args.passing_temperature,
            fixed_passing_scale=args.fixed_passing_scale,
        )
        density_fit_relative_error = fit_diagnostics["density_fit_relative_error"]
        passing_scale = fit_diagnostics["passing_scale"]
    else:
        f = approximate_bgk_initial_state(
            grid,
            phi0=phi0,
            potential_sign=potential_sign,
            trapped_beta=trapped_beta,
            mode=args.storage_mode,
            projection_velocity_points=args.projection_velocity_points,
        )
        template_e = template_field(
            grid,
            phi0=phi0,
            potential_sign=potential_sign,
            mode=args.storage_mode,
        )
    baseline_f = initial_distribution(grid, 0.0)
    baseline_e, _ = poisson_field(grid, baseline_f)
    baseline_energy = total_energy(grid, baseline_f, baseline_e)
    initial_e, _ = poisson_field(grid, f)
    initial_energy = total_energy(grid, f, initial_e)
    initial_excess_energy = max(initial_energy - baseline_energy, 0.0)
    template_norm = math.sqrt(grid.dx * to_scalar(np.sum(template_e * template_e)))
    self_norm = math.sqrt(grid.dx * to_scalar(np.sum(initial_e * initial_e)))
    residual_norm = math.sqrt(
        grid.dx * to_scalar(np.sum((initial_e - template_e) ** 2))
    )
    relative_error = residual_norm / max(template_norm, 1.0e-300)
    initial_mass = mass(grid, f)

    cumulative_load_work = 0.0
    load_injected_work = 0.0
    load_extracted_work = 0.0
    samples: list[BgkSample] = []
    time = 0.0
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            samples.append(
                sample_state(
                    grid,
                    f,
                    time,
                    storage_mode=args.storage_mode,
                    load_start=load_start,
                    load_duration=args.load_duration,
                    load_gamma=load_gamma,
                    load_mode=args.load_mode,
                    cumulative_load_work=cumulative_load_work,
                    load_injected_work=load_injected_work,
                    load_extracted_work=load_extracted_work,
                )
            )
        if step == steps:
            break

        p_load0 = load_power(
            grid,
            f,
            time,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
            load_mode=args.load_mode,
        )
        next_f = controlled_step(
            grid,
            time,
            f,
            args.dt,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
            load_mode=args.load_mode,
            streaming=streaming,
        )
        next_time = time + args.dt
        p_load1 = load_power(
            grid,
            next_f,
            next_time,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
            load_mode=args.load_mode,
        )
        load_positive, load_negative = integrate_signed_work(
            args.dt, p_load0, p_load1)
        cumulative_load_work += 0.5 * args.dt * (p_load0 + p_load1)
        load_injected_work += load_positive
        load_extracted_work += load_negative
        f = next_f
        time = next_time

    hold = nearest_sample(samples, hold_time)
    before_load = [
        sample for sample in samples
        if sample.time <= hold_time + 1.0e-12
    ] or [samples[0]]
    max_balance_error = max(
        abs((sample.total_energy - initial_energy) - sample.cumulative_load_work)
        for sample in samples
    )
    max_mass_drift = max(abs(sample.mass - initial_mass) for sample in samples)
    if initial_excess_energy > 0.0:
        load_ratio_to_initial_excess = load_extracted_work / initial_excess_energy
    else:
        load_ratio_to_initial_excess = 0.0
    if samples[0].storage_mode_energy > 0.0:
        electric_retention = (
            hold.storage_mode_energy / samples[0].storage_mode_energy
        )
        load_ratio_to_initial_electric = (
            load_extracted_work / samples[0].storage_mode_energy
        )
    else:
        electric_retention = 0.0
        load_ratio_to_initial_electric = 0.0

    return BgkResult(
        construction=str(args.construction),
        phi0=float(phi0),
        potential_sign=float(potential_sign),
        trapped_beta=float(trapped_beta),
        hold_time=float(hold_time),
        load_gamma=float(load_gamma),
        initial_excess_energy=float(initial_excess_energy),
        initial_storage_mode_energy=float(samples[0].storage_mode_energy),
        hold_storage_mode_energy=float(hold.storage_mode_energy),
        max_storage_mode_energy_before_load=float(
            max(sample.storage_mode_energy for sample in before_load)
        ),
        electric_retention_to_initial=float(electric_retention),
        load_extracted_work=float(load_extracted_work),
        load_ratio_to_initial_excess=float(load_ratio_to_initial_excess),
        load_ratio_to_initial_electric=float(load_ratio_to_initial_electric),
        template_field_l2=float(template_norm),
        self_field_l2=float(self_norm),
        template_self_field_relative_error=float(relative_error),
        density_fit_relative_error=float(density_fit_relative_error),
        passing_scale=float(passing_scale),
        max_energy_balance_error=float(max_balance_error),
        max_mass_drift=float(max_mass_drift),
        min_f=float(min(sample.min_f for sample in samples)),
        max_high_v_fraction=float(max(sample.high_v_fraction for sample in samples)),
        samples=samples,
    )


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib
    matplotlib.use("Agg")


def result_metric(item: dict) -> float:
    return item["load_ratio_to_initial_excess"]


def write_plot(path: str, payload: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    results = payload["results"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), constrained_layout=True)
    x_values = list(range(1, len(results) + 1))
    labels = [
        f"phi={item['phi0']:g},s={item['potential_sign']:g},b={item['trapped_beta']:g}"
        for item in results
    ]
    axes[0].plot(
        x_values,
        [item["electric_retention_to_initial"] for item in results],
        "o-",
        label="W_E(hold) / W_E(0)",
    )
    axes[0].plot(
        x_values,
        [item["load_ratio_to_initial_excess"] for item in results],
        "s-",
        label="load / initial excess",
    )
    axes[0].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[0].set_title("Retention and readout")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].semilogy(
        x_values,
        onp.maximum(
            [item["initial_storage_mode_energy"] for item in results],
            1.0e-300,
        ),
        "o-",
        label="initial",
    )
    axes[1].semilogy(
        x_values,
        onp.maximum(
            [item["hold_storage_mode_energy"] for item in results],
            1.0e-300,
        ),
        "s-",
        label="hold",
    )
    axes[1].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[1].set_title("Storage-mode electric energy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    best = max(results, key=result_metric)
    samples = best["samples"]
    times = [sample["time"] for sample in samples]
    axes[2].semilogy(
        times,
        onp.maximum([sample["storage_mode_energy"] for sample in samples], 1.0e-300),
        label="storage mode W_E",
    )
    axes[2].semilogy(
        times,
        onp.maximum([sample["self_electric_energy"] for sample in samples], 1.0e-300),
        label="total W_E",
    )
    axes[2].axvline(best["hold_time"], color="tab:green", lw=0.8, ls="-.")
    axes[2].set_title("Best trace")
    axes[2].set_xlabel("time")
    axes[2].grid(alpha=0.25)
    axes[2].legend()

    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_experiment(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax, "hermite")
    streaming = make_streaming_factor(
        grid,
        operator_cache_max_bytes=int(
            max(args.streaming_operator_cache_mb, 0.0) * 1024 * 1024
        ),
    )
    phi0_values = parse_float_list(args.phi0_values)
    potential_signs = parse_float_list(args.potential_signs)
    trapped_betas = parse_float_list(args.trapped_betas)
    hold_times = parse_float_list(args.hold_times)
    load_gammas = parse_float_list(args.load_gammas)
    results = [
        run_case(
            grid,
            streaming,
            phi0=phi0,
            potential_sign=potential_sign,
            trapped_beta=trapped_beta,
            hold_time=hold_time,
            load_gamma=load_gamma,
            args=args,
        )
        for phi0 in phi0_values
        for potential_sign in potential_signs
        for trapped_beta in trapped_betas
        for hold_time in hold_times
        for load_gamma in load_gammas
    ]
    return {
        "config": {
            "nx": args.nx,
            "nv": args.nv,
            "k_wave": args.k_wave,
            "vmax": args.vmax,
            "velocity_space": "hermite",
            "time_integrator": "integrating-factor",
            "streaming_operator_cache_mb": args.streaming_operator_cache_mb,
            "streaming_operator_cache_used_mb": (
                streaming.operator_cache_bytes / (1024 * 1024)
            ),
            "dt": args.dt,
            "construction": args.construction,
            "storage_mode": args.storage_mode,
            "load_mode": args.load_mode,
            "load_duration": args.load_duration,
            "load_gammas": load_gammas,
            "hold_times": hold_times,
            "phi0_values": phi0_values,
            "potential_signs": potential_signs,
            "trapped_betas": trapped_betas,
            "projection_velocity_points": args.projection_velocity_points,
            "trapped_basis_count": args.trapped_basis_count,
            "passing_temperature": args.passing_temperature,
            "fixed_passing_scale": args.fixed_passing_scale,
            "post_window": args.post_window,
            "record_every": args.record_every,
            "bgk_family": (
                "approximate F(v^2/2 - phi) template"
                if args.construction == "approximate"
                else "NNLS self-consistent F(v^2/2 - psi) for prescribed psi"
            ),
            "power_sign": "P_into_plasma = -int J E_ctrl dx",
        },
        "results": [
            {
                **asdict(result),
                "samples": [asdict(sample) for sample in result.samples],
            }
            for result in results
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=48)
    parser.add_argument("--nv", type=int, default=128)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--streaming-operator-cache-mb", type=float, default=64.0)
    parser.add_argument("--construction",
                        choices=("approximate", "self-consistent"),
                        default="approximate")
    parser.add_argument("--storage-mode", type=int, default=1)
    parser.add_argument("--phi0-values", default="0.02,0.05,0.1,0.2")
    parser.add_argument("--potential-signs", default="-1.0")
    parser.add_argument("--trapped-betas", default="0.0,0.5,1.0")
    parser.add_argument("--projection-velocity-points", type=int, default=1024)
    parser.add_argument("--trapped-basis-count", type=int, default=32)
    parser.add_argument("--passing-temperature", type=float, default=1.0)
    parser.add_argument("--fixed-passing-scale", type=float, default=None)
    parser.add_argument("--hold-times", default="4.0,8.0")
    parser.add_argument("--load-mode", type=int, default=1)
    parser.add_argument("--load-duration", type=float, default=1.0)
    parser.add_argument("--load-gammas", default="100.0")
    parser.add_argument("--post-window", type=float, default=0.75)
    parser.add_argument("--record-every", type=int, default=20)
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_experiment(args)
    output = args.output or os.path.join(
        tempfile.gettempdir(),
        "nonlinear_landau_direct_bgk_storage.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")

    best = max(payload["results"], key=result_metric)
    print(
        f"best phi0={best['phi0']:.6g} "
        f"construction={best['construction']} "
        f"sign={best['potential_sign']:.6g} "
        f"beta={best['trapped_beta']:.6g} "
        f"hold={best['hold_time']:.6g} "
        f"gamma={best['load_gamma']:.6g} "
        f"retention={best['electric_retention_to_initial']:.6e} "
        f"load/excess={best['load_ratio_to_initial_excess']:.6e} "
        f"load/WE0={best['load_ratio_to_initial_electric']:.6e} "
        f"Wout_load={best['load_extracted_work']:.6e} "
        f"WE0={best['initial_storage_mode_energy']:.6e} "
        f"WE_hold={best['hold_storage_mode_energy']:.6e} "
        f"field_relerr={best['template_self_field_relative_error']:.6e} "
        f"density_fit={best['density_fit_relative_error']:.6e} "
        f"passing_scale={best['passing_scale']:.6e} "
        f"tail={best['max_high_v_fraction']:.6e} "
        f"balance={best['max_energy_balance_error']:.6e} "
        f"mass={best['max_mass_drift']:.6e} "
        f"min_f={best['min_f']:.6e}"
    )
    for item in payload["results"]:
        print(
            f"phi0={item['phi0']:.6g} "
            f"construction={item['construction']} "
            f"sign={item['potential_sign']:.6g} "
            f"beta={item['trapped_beta']:.6g} "
            f"hold={item['hold_time']:.6g} "
            f"gamma={item['load_gamma']:.6g} "
            f"retention={item['electric_retention_to_initial']:.6e} "
            f"load/excess={item['load_ratio_to_initial_excess']:.6e} "
            f"load/WE0={item['load_ratio_to_initial_electric']:.6e} "
            f"Wout_load={item['load_extracted_work']:.6e} "
            f"WE0={item['initial_storage_mode_energy']:.6e} "
            f"WE_hold={item['hold_storage_mode_energy']:.6e} "
            f"field_relerr={item['template_self_field_relative_error']:.6e} "
            f"density_fit={item['density_fit_relative_error']:.6e} "
            f"passing_scale={item['passing_scale']:.6e} "
            f"tail={item['max_high_v_fraction']:.6e} "
            f"balance={item['max_energy_balance_error']:.6e} "
            f"min_f={item['min_f']:.6e}"
        )


if __name__ == "__main__":
    main()
