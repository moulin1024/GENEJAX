"""BGK-like phase-space hotspot focusing probe.

This benchmark constructs positive BGK-like initial states and releases them
under the self-consistent 1D1V Vlasov-Poisson dynamics without an external load.
It measures whether initially hidden phase-space structure self-focuses into a
localized electric/kinetic hotspot.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as onp

from ...array_backend import np, set_backend, to_scalar
from .direct_bgk_storage import (
    project_physical_to_hermite,
    trapezoid,
)
from .frozen_spectrum import (
    Array,
    Grid,
    full_rk4_step,
    hermite_multiply_v,
    hermite_multiply_v2_moment,
    make_grid,
    make_streaming_factor,
    poisson_field,
)
from .storage_mvp import (
    electric_energy,
    mass,
    min_distribution_value,
    parse_float_list,
    storage_tail_fractions,
    total_energy,
)


@dataclass
class HotspotSample:
    time: float
    total_electric_energy: float
    max_e2: float
    max_local_energy: float
    max_local_excess_energy: float
    density_contrast: float
    temperature_contrast: float
    hotspot_x: float
    density_at_hotspot: float
    temperature_at_hotspot: float
    total_energy: float
    mass: float
    min_f: float
    high_v_fraction: float


@dataclass
class HotspotResult:
    phi0: float
    trapped_beta: float
    harmonic_coefficients: list[float]
    potential_sign: float
    initial_total_electric_energy: float
    max_total_electric_energy: float
    global_electric_energy_gain: float
    initial_max_e2: float
    max_e2: float
    max_e2_gain: float
    initial_max_local_energy: float
    max_local_energy: float
    max_local_energy_gain: float
    initial_max_local_excess_energy: float
    max_local_excess_energy: float
    max_local_excess_energy_gain: float
    max_density_contrast: float
    max_temperature_contrast: float
    hotspot_time: float
    hotspot_x: float
    hotspot_density: float
    hotspot_temperature: float
    max_energy_drift: float
    max_mass_drift: float
    min_f: float
    max_high_v_fraction: float
    samples: list[HotspotSample]


def parse_coefficients(text: str) -> tuple[float, ...]:
    values = tuple(float(item.strip()) for item in text.split(",") if item.strip())
    if not values:
        raise ValueError("expected at least one harmonic coefficient")
    return values


def parse_coefficient_sets(text: str) -> list[tuple[float, ...]]:
    values = [parse_coefficients(part) for part in text.split(";") if part.strip()]
    if not values:
        raise ValueError("expected at least one semicolon-separated coefficient set")
    return values


def harmonic_shape(theta: onp.ndarray,
                   coefficients: tuple[float, ...]) -> onp.ndarray:
    value = onp.zeros_like(theta, dtype=float)
    for index, coefficient in enumerate(coefficients, start=1):
        value += coefficient * onp.cos(index * theta)
    scale = float(onp.max(onp.abs(value)))
    if scale <= 0.0:
        raise ValueError("harmonic shape has zero amplitude")
    return value / scale


def bgk_like_physical(x: onp.ndarray,
                      velocity: onp.ndarray,
                      *,
                      k_wave: float,
                      phi0: float,
                      trapped_beta: float,
                      potential_sign: float,
                      harmonic_coefficients: tuple[float, ...]) -> onp.ndarray:
    theta = k_wave * x[:, None]
    shape = harmonic_shape(theta, harmonic_coefficients)
    v = velocity[None, :]
    hamiltonian = 0.5 * v * v + potential_sign * phi0 * shape
    separatrix = phi0
    f_sep = math.exp(-separatrix) / math.sqrt(2.0 * math.pi)
    passing = onp.exp(-hamiltonian) / math.sqrt(2.0 * math.pi)
    trapped = f_sep * onp.exp(-trapped_beta * (hamiltonian - separatrix))
    physical = onp.where(hamiltonian < separatrix, trapped, passing)
    density = trapezoid(physical, velocity, axis=1)
    mean_density = float(onp.mean(density))
    if mean_density <= 0.0:
        raise ValueError("BGK-like physical distribution has nonpositive mean density")
    return physical / mean_density


def bgk_like_initial_state(grid: Grid,
                           *,
                           phi0: float,
                           trapped_beta: float,
                           potential_sign: float,
                           harmonic_coefficients: tuple[float, ...],
                           projection_velocity_points: int) -> Array:
    velocity = onp.linspace(
        -grid.vmax,
        grid.vmax,
        max(projection_velocity_points, 4 * grid.nv),
    )
    physical = bgk_like_physical(
        onp.asarray(grid.x),
        velocity,
        k_wave=grid.k_wave,
        phi0=phi0,
        trapped_beta=trapped_beta,
        potential_sign=potential_sign,
        harmonic_coefficients=harmonic_coefficients,
    )
    return project_physical_to_hermite(grid, physical, velocity)


def local_moments(grid: Grid, f: Array) -> tuple[Array, Array, Array, Array, Array]:
    density = f[:, 0]
    current = hermite_multiply_v(grid, f)[:, 0]
    second = hermite_multiply_v2_moment(grid, f)
    safe_density = np.maximum(density, 1.0e-14)
    flow = current / safe_density
    temperature = second / safe_density - flow * flow
    return density, current, second, flow, temperature


def sample_state(grid: Grid, time: float, f: Array) -> HotspotSample:
    efield, _charge = poisson_field(grid, f)
    density, _current, second, _flow, temperature = local_moments(grid, f)
    local_energy = 0.5 * efield * efield + 0.5 * second
    local_excess = 0.5 * efield * efield + 0.5 * (second - 1.0)
    hotspot_index = int(to_scalar(np.argmax(local_excess)))
    high_k, high_v = storage_tail_fractions(grid, f)
    density_min = to_scalar(np.min(density))
    density_max = to_scalar(np.max(density))
    temperature_mean = to_scalar(np.mean(temperature))
    temperature_max = to_scalar(np.max(temperature))
    return HotspotSample(
        time=float(time),
        total_electric_energy=electric_energy(grid, efield),
        max_e2=float(to_scalar(np.max(efield * efield))),
        max_local_energy=float(to_scalar(np.max(local_energy))),
        max_local_excess_energy=float(to_scalar(np.max(local_excess))),
        density_contrast=float(
            density_max / max(density_min, 1.0e-300)
            if density_min > 0.0 else math.inf
        ),
        temperature_contrast=float(
            temperature_max / max(temperature_mean, 1.0e-300)
            if temperature_mean > 0.0 else math.inf
        ),
        hotspot_x=float(to_scalar(grid.x[hotspot_index])),
        density_at_hotspot=float(to_scalar(density[hotspot_index])),
        temperature_at_hotspot=float(to_scalar(temperature[hotspot_index])),
        total_energy=total_energy(grid, f, efield),
        mass=mass(grid, f),
        min_f=min_distribution_value(grid, f),
        high_v_fraction=float(high_v),
    )


def run_case(grid: Grid,
             streaming: object,
             *,
             phi0: float,
             trapped_beta: float,
             potential_sign: float,
             harmonic_coefficients: tuple[float, ...],
             args: argparse.Namespace) -> HotspotResult:
    f = bgk_like_initial_state(
        grid,
        phi0=phi0,
        trapped_beta=trapped_beta,
        potential_sign=potential_sign,
        harmonic_coefficients=harmonic_coefficients,
        projection_velocity_points=args.projection_velocity_points,
    )
    steps = math.ceil(args.tfinal / args.dt)
    tfinal = steps * args.dt
    initial_mass = mass(grid, f)
    samples: list[HotspotSample] = []
    time = 0.0
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            samples.append(sample_state(grid, time, f))
        if step == steps:
            break
        f = full_rk4_step(
            grid,
            time,
            f,
            args.dt,
            time_integrator="integrating-factor",
            streaming=streaming,
        )
        time += args.dt

    initial = samples[0]
    best_excess = max(samples, key=lambda item: item.max_local_excess_energy)
    max_total_electric_energy = max(item.total_electric_energy for item in samples)
    max_e2 = max(item.max_e2 for item in samples)
    max_local_energy = max(item.max_local_energy for item in samples)
    max_local_excess = max(item.max_local_excess_energy for item in samples)
    max_energy_drift = max(abs(item.total_energy - initial.total_energy)
                           for item in samples)
    max_mass_drift = max(abs(item.mass - initial_mass) for item in samples)

    return HotspotResult(
        phi0=float(phi0),
        trapped_beta=float(trapped_beta),
        harmonic_coefficients=[float(value) for value in harmonic_coefficients],
        potential_sign=float(potential_sign),
        initial_total_electric_energy=float(initial.total_electric_energy),
        max_total_electric_energy=float(max_total_electric_energy),
        global_electric_energy_gain=float(
            max_total_electric_energy / max(initial.total_electric_energy, 1.0e-300)
        ),
        initial_max_e2=float(initial.max_e2),
        max_e2=float(max_e2),
        max_e2_gain=float(max_e2 / max(initial.max_e2, 1.0e-300)),
        initial_max_local_energy=float(initial.max_local_energy),
        max_local_energy=float(max_local_energy),
        max_local_energy_gain=float(
            max_local_energy / max(initial.max_local_energy, 1.0e-300)
        ),
        initial_max_local_excess_energy=float(initial.max_local_excess_energy),
        max_local_excess_energy=float(max_local_excess),
        max_local_excess_energy_gain=float(
            max_local_excess / max(abs(initial.max_local_excess_energy), 1.0e-300)
        ),
        max_density_contrast=float(max(item.density_contrast for item in samples)),
        max_temperature_contrast=float(
            max(item.temperature_contrast for item in samples)
        ),
        hotspot_time=float(best_excess.time),
        hotspot_x=float(best_excess.hotspot_x),
        hotspot_density=float(best_excess.density_at_hotspot),
        hotspot_temperature=float(best_excess.temperature_at_hotspot),
        max_energy_drift=float(max_energy_drift),
        max_mass_drift=float(max_mass_drift),
        min_f=float(min(item.min_f for item in samples)),
        max_high_v_fraction=float(max(item.high_v_fraction for item in samples)),
        samples=samples,
    )


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib
    matplotlib.use("Agg")


def clean_metric(item: dict) -> float:
    if item["min_f"] < -1.0e-3:
        return -math.inf
    if item["max_high_v_fraction"] > 2.0e-2:
        return -math.inf
    if item["max_energy_drift"] > 1.0e-4:
        return -math.inf
    return item["max_local_excess_energy_gain"]


def clean_thresholds() -> dict[str, float]:
    return {
        "min_f_floor": -1.0e-3,
        "max_high_v_fraction": 2.0e-2,
        "max_energy_drift": 1.0e-4,
    }


def write_plot(path: str, payload: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    results = payload["results"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), constrained_layout=True)
    x_values = list(range(1, len(results) + 1))
    labels = [
        f"p={item['phi0']:g},b={item['trapped_beta']:g},h={','.join(f'{v:g}' for v in item['harmonic_coefficients'])}"
        for item in results
    ]
    axes[0].semilogy(
        x_values,
        onp.maximum([item["max_e2_gain"] for item in results], 1.0e-300),
        "o-",
        label="max E^2 gain",
    )
    axes[0].semilogy(
        x_values,
        onp.maximum([item["max_local_excess_energy_gain"] for item in results], 1.0e-300),
        "s-",
        label="local excess gain",
    )
    axes[0].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[0].set_title("Hotspot gains")
    axes[0].grid(alpha=0.25, which="both")
    axes[0].legend()

    axes[1].plot(
        x_values,
        [item["max_density_contrast"] for item in results],
        "o-",
        label="density contrast",
    )
    axes[1].plot(
        x_values,
        [item["max_temperature_contrast"] for item in results],
        "s-",
        label="temperature contrast",
    )
    axes[1].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[1].set_title("Local contrasts")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    best = max(results, key=clean_metric)
    samples = best["samples"]
    times = [sample["time"] for sample in samples]
    axes[2].semilogy(
        times,
        onp.maximum([sample["max_local_excess_energy"] for sample in samples], 1.0e-300),
        label="max local excess",
    )
    axes[2].semilogy(
        times,
        onp.maximum([sample["max_e2"] for sample in samples], 1.0e-300),
        label="max E^2",
    )
    axes[2].axvline(best["hotspot_time"], color="tab:red", lw=0.8, ls=":")
    axes[2].set_title("Best clean trace")
    axes[2].set_xlabel("time")
    axes[2].grid(alpha=0.25, which="both")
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
    trapped_betas = parse_float_list(args.trapped_betas)
    potential_signs = parse_float_list(args.potential_signs)
    harmonic_sets = parse_coefficient_sets(args.harmonic_sets)
    results = [
        run_case(
            grid,
            streaming,
            phi0=phi0,
            trapped_beta=trapped_beta,
            potential_sign=potential_sign,
            harmonic_coefficients=harmonic_coefficients,
            args=args,
        )
        for phi0 in phi0_values
        for trapped_beta in trapped_betas
        for potential_sign in potential_signs
        for harmonic_coefficients in harmonic_sets
    ]
    serialized_results = [
        {
            **asdict(result),
            "samples": [asdict(sample) for sample in result.samples],
        }
        for result in results
    ]
    best_clean_index = max(
        range(len(serialized_results)),
        key=lambda index: clean_metric(serialized_results[index]),
    )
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
            "tfinal": args.tfinal,
            "phi0_values": phi0_values,
            "trapped_betas": trapped_betas,
            "potential_signs": potential_signs,
            "harmonic_sets": [
                [float(value) for value in harmonic_coefficients]
                for harmonic_coefficients in harmonic_sets
            ],
            "projection_velocity_points": args.projection_velocity_points,
            "record_every": args.record_every,
            "local_excess": "0.5 E^2 + 0.5(<v^2 f> - 1)",
            "clean_thresholds": clean_thresholds(),
        },
        "best_clean_index": best_clean_index,
        "best_clean": serialized_results[best_clean_index],
        "results": serialized_results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=48)
    parser.add_argument("--nv", type=int, default=128)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--tfinal", type=float, default=6.0)
    parser.add_argument("--streaming-operator-cache-mb", type=float, default=64.0)
    parser.add_argument("--phi0-values", default="0.1,0.15,0.2")
    parser.add_argument("--trapped-betas", default="-3.0,-2.0,-1.0")
    parser.add_argument("--potential-signs", default="-1.0")
    parser.add_argument("--harmonic-sets", default="1;1,0.25;1,-0.25;1,0.25,0.1")
    parser.add_argument("--projection-velocity-points", type=int, default=1024)
    parser.add_argument("--record-every", type=int, default=10)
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
        "nonlinear_landau_bgk_hotspot_focus.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")

    best = max(payload["results"], key=clean_metric)
    print(
        f"best phi0={best['phi0']:.6g} "
        f"beta={best['trapped_beta']:.6g} "
        f"sign={best['potential_sign']:.6g} "
        f"harmonics={best['harmonic_coefficients']} "
        f"max_E2_gain={best['max_e2_gain']:.6e} "
        f"max_local_energy_gain={best['max_local_energy_gain']:.6e} "
        f"max_local_excess_gain={best['max_local_excess_energy_gain']:.6e} "
        f"density_contrast={best['max_density_contrast']:.6e} "
        f"temperature_contrast={best['max_temperature_contrast']:.6e} "
        f"hotspot_t={best['hotspot_time']:.6g} "
        f"hotspot_x={best['hotspot_x']:.6g} "
        f"min_f={best['min_f']:.6e} "
        f"tail={best['max_high_v_fraction']:.6e} "
        f"energy_drift={best['max_energy_drift']:.6e}"
    )
    for item in payload["results"]:
        print(
            f"phi0={item['phi0']:.6g} "
            f"beta={item['trapped_beta']:.6g} "
            f"sign={item['potential_sign']:.6g} "
            f"harmonics={item['harmonic_coefficients']} "
            f"max_E2_gain={item['max_e2_gain']:.6e} "
            f"local_excess_gain={item['max_local_excess_energy_gain']:.6e} "
            f"density_contrast={item['max_density_contrast']:.6e} "
            f"temperature_contrast={item['max_temperature_contrast']:.6e} "
            f"hotspot_t={item['hotspot_time']:.6g} "
            f"hotspot_x={item['hotspot_x']:.6g} "
            f"min_f={item['min_f']:.6e} "
            f"tail={item['max_high_v_fraction']:.6e} "
            f"energy_drift={item['max_energy_drift']:.6e}"
        )


if __name__ == "__main__":
    main()
