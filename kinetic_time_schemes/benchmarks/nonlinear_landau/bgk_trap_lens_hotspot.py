"""BGK island capture test for phase-space-lens hotspots.

This benchmark places a self-consistent BGK-like trapped island at the desired
focus location, applies a velocity chirp to the island distribution, and then
releases it under unforced 1D1V Vlasov-Poisson dynamics.  The question is not
only how large the density peak becomes, but how much of that peak survives
after the focus time.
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

from ...array_backend import asnumpy, np, set_backend, to_scalar
from .direct_bgk_storage import project_physical_to_hermite, trapezoid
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
from .phase_space_lens_hotspot import lens_amplitudes, lens_flow
from .storage_mvp import (
    electric_energy,
    mass,
    min_distribution_value,
    parse_float_list,
    storage_tail_fractions,
    total_energy,
)


@dataclass
class TrapSample:
    time: float
    max_density: float
    density_contrast: float
    max_temperature: float
    temperature_contrast: float
    max_local_excess_energy: float
    max_e2: float
    density_peak_x: float
    total_electric_energy: float
    total_energy: float
    mass: float
    min_f: float
    high_v_fraction: float


@dataclass
class RetentionMetric:
    offset: float
    time: float
    max_density: float
    density_retention_to_peak: float
    local_excess_retention_to_peak: float


@dataclass
class TrapResult:
    potential_depth: float
    potential_sign: float
    focus_x: float
    focus_time_design: float
    sigma_v: float
    lens_strength: float
    u2_ratio: float
    u1: float
    u2: float
    max_flow: float
    density_fit_relative_error: float
    passing_scale: float
    initial_max_density: float
    peak_max_density: float
    peak_density_gain_to_initial: float
    peak_density_contrast: float
    peak_time: float
    peak_x: float
    peak_local_excess_energy: float
    max_e2_gain: float
    density_retention_integral: float
    min_density_retention_after_peak: float
    retention_metrics: list[RetentionMetric]
    max_energy_drift: float
    max_mass_drift: float
    min_f: float
    max_high_v_fraction: float
    samples: list[TrapSample]


def parse_optional_float(text: str) -> float | None:
    stripped = text.strip()
    if stripped.lower() in {"none", "auto", ""}:
        return None
    return float(stripped)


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


def shifted_self_consistent_bgk_physical(
    grid: Grid,
    velocity: onp.ndarray,
    *,
    potential_depth: float,
    potential_sign: float,
    focus_x: float,
    mode: int,
    basis_count: int,
    passing_temperature: float,
    fixed_passing_scale: float | None,
    flow: onp.ndarray,
) -> tuple[onp.ndarray, dict[str, float]]:
    if potential_depth <= 0.0:
        sigma = math.sqrt(max(passing_temperature, 1.0e-12))
        v_eff = velocity[None, :] - flow[:, None]
        physical = onp.exp(-0.5 * (v_eff / sigma) ** 2) / (
            math.sqrt(2.0 * math.pi) * sigma
        )
        physical /= float(onp.mean(trapezoid(physical, velocity, axis=1)))
        return physical, {
            "density_fit_relative_error": 0.0,
            "passing_scale": 1.0,
            "min_target_density": 1.0,
            "min_f_physical": float(onp.min(physical)),
        }

    x = onp.asarray(asnumpy(grid.x))
    theta = mode * grid.k_wave * (x - focus_x)
    wave = mode * grid.k_wave
    psi = 0.5 * potential_depth * (1.0 + potential_sign * onp.cos(theta))
    target_density = (
        1.0 - 0.5 * potential_depth * potential_sign * wave * wave * onp.cos(theta)
    )
    if onp.min(target_density) <= 0.0:
        raise ValueError("target BGK density is nonpositive; reduce potential depth")

    v_eff = velocity[None, :] - flow[:, None]
    hamiltonian = 0.5 * v_eff * v_eff - psi[:, None]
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
    physical = onp.where(
        passing,
        passing_scale * passing_distribution,
        onp.sum(hats * trapped_coefficients[None, None, :], axis=2),
    )
    relative_error = (
        float(onp.linalg.norm(fitted_density - target_density))
        / max(float(onp.linalg.norm(target_density)), 1.0e-300)
    )
    physical /= float(onp.mean(trapezoid(physical, velocity, axis=1)))
    return physical, {
        "density_fit_relative_error": relative_error,
        "density_fit_residual_norm": float(residual_norm),
        "passing_scale": passing_scale,
        "min_target_density": float(onp.min(target_density)),
        "min_f_physical": float(onp.min(physical)),
    }


def initial_state(grid: Grid,
                  *,
                  potential_depth: float,
                  potential_sign: float,
                  focus_x: float,
                  focus_time: float,
                  sigma_v: float,
                  lens_strength: float,
                  u2_ratio: float,
                  mode: int,
                  basis_count: int,
                  passing_temperature: float,
                  fixed_passing_scale: float | None,
                  projection_velocity_points: int) -> tuple[Array, dict[str, float]]:
    u1, u2 = lens_amplitudes(grid.k_wave, focus_time, lens_strength, u2_ratio)
    x = onp.asarray(asnumpy(grid.x))
    flow = lens_flow(x, k_wave=grid.k_wave, focus_x=focus_x, u1=u1, u2=u2)
    velocity = onp.linspace(
        -grid.vmax,
        grid.vmax,
        max(projection_velocity_points, 4 * grid.nv),
    )
    physical, diagnostics = shifted_self_consistent_bgk_physical(
        grid,
        velocity,
        potential_depth=potential_depth,
        potential_sign=potential_sign,
        focus_x=focus_x,
        mode=mode,
        basis_count=basis_count,
        passing_temperature=max(passing_temperature, sigma_v * sigma_v),
        fixed_passing_scale=fixed_passing_scale,
        flow=flow,
    )
    diagnostics = {
        **diagnostics,
        "u1": float(u1),
        "u2": float(u2),
        "max_flow": float(onp.max(onp.abs(flow))),
    }
    return project_physical_to_hermite(grid, physical, velocity), diagnostics


def local_moments(grid: Grid, f: Array) -> tuple[Array, Array, Array, Array, Array]:
    density = f[:, 0]
    current = hermite_multiply_v(grid, f)[:, 0]
    second = hermite_multiply_v2_moment(grid, f)
    safe_density = np.maximum(density, 1.0e-14)
    flow = current / safe_density
    temperature = second / safe_density - flow * flow
    return density, current, second, flow, temperature


def sample_state(grid: Grid, time: float, f: Array) -> TrapSample:
    efield, _charge = poisson_field(grid, f)
    density, _current, second, _flow, temperature = local_moments(grid, f)
    local_excess = 0.5 * efield * efield + 0.5 * (second - 1.0)
    density_peak_index = int(to_scalar(np.argmax(density)))
    high_k, high_v = storage_tail_fractions(grid, f)
    density_min = to_scalar(np.min(density))
    density_max = to_scalar(np.max(density))
    temperature_mean = to_scalar(np.mean(temperature))
    temperature_max = to_scalar(np.max(temperature))
    return TrapSample(
        time=float(time),
        max_density=float(density_max),
        density_contrast=float(
            density_max / max(density_min, 1.0e-300)
            if density_min > 0.0 else math.inf
        ),
        max_temperature=float(temperature_max),
        temperature_contrast=float(
            temperature_max / max(temperature_mean, 1.0e-300)
            if temperature_mean > 0.0 else math.inf
        ),
        max_local_excess_energy=float(to_scalar(np.max(local_excess))),
        max_e2=float(to_scalar(np.max(efield * efield))),
        density_peak_x=float(to_scalar(grid.x[density_peak_index])),
        total_electric_energy=electric_energy(grid, efield),
        total_energy=total_energy(grid, f, efield),
        mass=mass(grid, f),
        min_f=min_distribution_value(grid, f),
        high_v_fraction=float(high_v),
    )


def nearest_sample(samples: list[TrapSample], time: float) -> TrapSample:
    return min(samples, key=lambda item: abs(item.time - time))


def integrate_trapezoid(times: list[float], values: list[float]) -> float:
    if len(times) < 2:
        return 0.0
    return float(onp.trapezoid(onp.asarray(values), onp.asarray(times)))


def run_case(grid: Grid,
             streaming: object,
             *,
             potential_depth: float,
             potential_sign: float,
             focus_time: float,
             focus_x: float,
             sigma_v: float,
             lens_strength: float,
             u2_ratio: float,
             args: argparse.Namespace) -> TrapResult:
    f, diagnostics = initial_state(
        grid,
        potential_depth=potential_depth,
        potential_sign=potential_sign,
        focus_x=focus_x,
        focus_time=focus_time,
        sigma_v=sigma_v,
        lens_strength=lens_strength,
        u2_ratio=u2_ratio,
        mode=args.bgk_mode,
        basis_count=args.trapped_basis_count,
        passing_temperature=args.passing_temperature,
        fixed_passing_scale=parse_optional_float(args.fixed_passing_scale),
        projection_velocity_points=args.projection_velocity_points,
    )
    tfinal = args.tfinal if args.tfinal is not None else focus_time + args.hold_window
    steps = math.ceil(tfinal / args.dt)
    initial_mass = mass(grid, f)
    samples: list[TrapSample] = []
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
    peak = max(samples, key=lambda sample: sample.max_density)
    peak_density = max(peak.max_density, 1.0e-300)
    peak_excess = max(abs(peak.max_local_excess_energy), 1.0e-300)
    offsets = parse_float_list(args.retention_offsets)
    retention_metrics = []
    for offset in offsets:
        retained = nearest_sample(samples, peak.time + offset)
        retention_metrics.append(RetentionMetric(
            offset=float(offset),
            time=float(retained.time),
            max_density=float(retained.max_density),
            density_retention_to_peak=float(retained.max_density / peak_density),
            local_excess_retention_to_peak=float(
                retained.max_local_excess_energy / peak_excess
            ),
        ))
    post_peak = [sample for sample in samples if sample.time >= peak.time - 1.0e-12]
    post_times = [sample.time for sample in post_peak]
    post_density_retention = [sample.max_density / peak_density for sample in post_peak]
    density_retention_integral = integrate_trapezoid(
        post_times,
        post_density_retention,
    )
    return TrapResult(
        potential_depth=float(potential_depth),
        potential_sign=float(potential_sign),
        focus_x=float(focus_x),
        focus_time_design=float(focus_time),
        sigma_v=float(sigma_v),
        lens_strength=float(lens_strength),
        u2_ratio=float(u2_ratio),
        u1=float(diagnostics["u1"]),
        u2=float(diagnostics["u2"]),
        max_flow=float(diagnostics["max_flow"]),
        density_fit_relative_error=float(diagnostics["density_fit_relative_error"]),
        passing_scale=float(diagnostics["passing_scale"]),
        initial_max_density=float(initial.max_density),
        peak_max_density=float(peak.max_density),
        peak_density_gain_to_initial=float(
            peak.max_density / max(initial.max_density, 1.0e-300)
        ),
        peak_density_contrast=float(peak.density_contrast),
        peak_time=float(peak.time),
        peak_x=float(peak.density_peak_x),
        peak_local_excess_energy=float(peak.max_local_excess_energy),
        max_e2_gain=float(
            max(sample.max_e2 for sample in samples)
            / max(initial.max_e2, args.e2_gain_floor)
        ),
        density_retention_integral=float(density_retention_integral),
        min_density_retention_after_peak=float(min(post_density_retention)),
        retention_metrics=retention_metrics,
        max_energy_drift=float(
            max(abs(sample.total_energy - initial.total_energy) for sample in samples)
        ),
        max_mass_drift=float(max(abs(sample.mass - initial_mass) for sample in samples)),
        min_f=float(min(sample.min_f for sample in samples)),
        max_high_v_fraction=float(max(sample.high_v_fraction for sample in samples)),
        samples=samples,
    )


def clean_metric(item: dict) -> float:
    if item["min_f"] < -1.0e-3:
        return -math.inf
    if item["max_high_v_fraction"] > 2.0e-2:
        return -math.inf
    if item["max_energy_drift"] > 1.0e-4:
        return -math.inf
    return item["density_retention_integral"]


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib
    matplotlib.use("Agg")


def write_plot(path: str, payload: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    results = payload["results"]
    x_values = list(range(1, len(results) + 1))
    labels = [
        f"phi={item['potential_depth']:g},ret={item['density_retention_integral']:.2g}"
        for item in results
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), constrained_layout=True)
    axes[0].plot(x_values, [item["peak_density_gain_to_initial"] for item in results], "o-", label="peak / initial")
    axes[0].plot(x_values, [item["density_retention_integral"] for item in results], "s-", label="retention integral")
    axes[0].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[0].set_title("Peak and retention")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    offsets = payload["config"]["retention_offsets"]
    for offset in offsets:
        axes[1].plot(
            x_values,
            [
                next(metric["density_retention_to_peak"]
                     for metric in item["retention_metrics"]
                     if abs(metric["offset"] - offset) < 1.0e-12)
                for item in results
            ],
            "o-",
            label=f"+{offset:g}",
        )
    axes[1].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[1].set_title("Density retention")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    best = max(results, key=clean_metric)
    times = [sample["time"] for sample in best["samples"]]
    axes[2].plot(times, [sample["max_density"] for sample in best["samples"]], label="max density")
    axes[2].plot(times, [sample["density_contrast"] for sample in best["samples"]], label="density contrast")
    axes[2].axvline(best["peak_time"], color="tab:red", lw=0.8, ls=":")
    axes[2].set_title("Best clean trace")
    axes[2].set_xlabel("time")
    axes[2].grid(alpha=0.25)
    axes[2].legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_experiment(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax, "hermite")
    domain_length = 2.0 * math.pi / args.k_wave
    focus_x = 0.5 * domain_length if args.focus_x is None else args.focus_x
    streaming = make_streaming_factor(
        grid,
        operator_cache_max_bytes=int(
            max(args.streaming_operator_cache_mb, 0.0) * 1024 * 1024
        ),
    )
    potential_depths = parse_float_list(args.potential_depth_values)
    potential_signs = parse_float_list(args.potential_sign_values)
    focus_times = parse_float_list(args.focus_time_values)
    sigma_values = parse_float_list(args.sigma_v_values)
    lens_strengths = parse_float_list(args.lens_strength_values)
    u2_ratios = parse_float_list(args.u2_ratio_values)
    results = [
        run_case(
            grid,
            streaming,
            potential_depth=potential_depth,
            potential_sign=potential_sign,
            focus_time=focus_time,
            focus_x=focus_x,
            sigma_v=sigma_v,
            lens_strength=lens_strength,
            u2_ratio=u2_ratio,
            args=args,
        )
        for potential_depth in potential_depths
        for potential_sign in potential_signs
        for focus_time in focus_times
        for sigma_v in sigma_values
        for lens_strength in lens_strengths
        for u2_ratio in u2_ratios
    ]
    serialized_results = [
        {
            **asdict(result),
            "samples": [asdict(sample) for sample in result.samples],
            "retention_metrics": [
                asdict(metric) for metric in result.retention_metrics
            ],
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
            "hold_window": args.hold_window,
            "focus_x": focus_x,
            "potential_depth_values": potential_depths,
            "potential_sign_values": potential_signs,
            "focus_time_values": focus_times,
            "sigma_v_values": sigma_values,
            "lens_strength_values": lens_strengths,
            "u2_ratio_values": u2_ratios,
            "retention_offsets": parse_float_list(args.retention_offsets),
            "bgk_mode": args.bgk_mode,
            "trapped_basis_count": args.trapped_basis_count,
            "passing_temperature": args.passing_temperature,
            "fixed_passing_scale": args.fixed_passing_scale,
            "projection_velocity_points": args.projection_velocity_points,
            "record_every": args.record_every,
            "clean_thresholds": {
                "min_f_floor": -1.0e-3,
                "max_high_v_fraction": 2.0e-2,
                "max_energy_drift": 1.0e-4,
            },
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
    parser.add_argument("--vmax", type=float, default=8.0)
    parser.add_argument("--dt", type=float, default=0.0025)
    parser.add_argument("--tfinal", type=float, default=None)
    parser.add_argument("--hold-window", type=float, default=1.2)
    parser.add_argument("--focus-x", type=float, default=None)
    parser.add_argument("--potential-depth-values", default="0.0,0.1,0.2,0.4")
    parser.add_argument("--potential-sign-values", default="1.0")
    parser.add_argument("--focus-time-values", default="0.75")
    parser.add_argument("--sigma-v-values", default="0.75")
    parser.add_argument("--lens-strength-values", default="1.0")
    parser.add_argument("--u2-ratio-values", default="0.0")
    parser.add_argument("--retention-offsets", default="0.2,0.4,0.8,1.2")
    parser.add_argument("--bgk-mode", type=int, default=1)
    parser.add_argument("--trapped-basis-count", type=int, default=32)
    parser.add_argument("--passing-temperature", type=float, default=0.5625)
    parser.add_argument("--fixed-passing-scale", default="none")
    parser.add_argument("--projection-velocity-points", type=int, default=1536)
    parser.add_argument("--record-every", type=int, default=40)
    parser.add_argument("--e2-gain-floor", type=float, default=1.0e-24)
    parser.add_argument("--streaming-operator-cache-mb", type=float, default=64.0)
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
        "nonlinear_landau_bgk_trap_lens_hotspot.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")

    best = payload["best_clean"]
    print(
        f"best phi={best['potential_depth']:.6g} "
        f"sign={best['potential_sign']:.6g} "
        f"T={best['focus_time_design']:.6g} "
        f"gain={best['peak_density_gain_to_initial']:.6e} "
        f"peak_density={best['peak_max_density']:.6e} "
        f"ret_integral={best['density_retention_integral']:.6e} "
        f"min_retention={best['min_density_retention_after_peak']:.6e} "
        f"peak_t={best['peak_time']:.6g} "
        f"peak_x={best['peak_x']:.6g} "
        f"fit={best['density_fit_relative_error']:.6e} "
        f"min_f={best['min_f']:.6e} "
        f"tail={best['max_high_v_fraction']:.6e} "
        f"energy_drift={best['max_energy_drift']:.6e}"
    )
    for item in payload["results"]:
        ret = ",".join(
            f"+{metric['offset']:g}:{metric['density_retention_to_peak']:.3g}"
            for metric in item["retention_metrics"]
        )
        print(
            f"phi={item['potential_depth']:.6g} "
            f"sign={item['potential_sign']:.6g} "
            f"gain={item['peak_density_gain_to_initial']:.6e} "
            f"peak_density={item['peak_max_density']:.6e} "
            f"ret_integral={item['density_retention_integral']:.6e} "
            f"ret=[{ret}] "
            f"peak_t={item['peak_time']:.6g} "
            f"fit={item['density_fit_relative_error']:.6e} "
            f"min_f={item['min_f']:.6e} "
            f"tail={item['max_high_v_fraction']:.6e} "
            f"energy_drift={item['max_energy_drift']:.6e}"
        )


if __name__ == "__main__":
    main()
