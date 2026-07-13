"""Phase-space lens prototype for 1D1V Vlasov-Poisson hotspot focusing.

The initial state is a positive shifted Maxwellian

    f(x, v, 0) = n(x) M_sigma(v - u(x))

with a periodic velocity chirp

    u(x) = -U1 sin(k x) - U2 sin(2 k x).

Near x=0 this acts as a phase-space lens.  For U2/U1 = r, the default
construction chooses U1 so that k (U1 + 2 U2) ~= 1 / T_focus, then releases the
state under self-consistent Vlasov-Poisson dynamics with no forcing.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as onp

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
    reconstruct_hermite_distribution,
    time_step_rk4,
)
from .controlled_storage_mvp import port_power_into_plasma
from .storage_mvp import (
    electric_energy,
    mass,
    min_distribution_value,
    parse_float_list,
    storage_tail_fractions,
    total_energy,
)


@dataclass
class LensSample:
    time: float
    total_electric_energy: float
    max_e2: float
    max_density: float
    density_contrast: float
    temperature_contrast: float
    max_local_energy: float
    max_local_excess_energy: float
    density_peak_x: float
    hotspot_x: float
    total_energy: float
    trap_power_into_plasma: float
    cumulative_trap_work: float
    injected_trap_work: float
    extracted_trap_work: float
    mass: float
    min_f: float
    high_v_fraction: float


@dataclass
class LensResult:
    focus_time_design: float
    focus_x: float
    sigma_v: float
    density_amp: float
    density_phase: float
    lens_strength: float
    u2_ratio: float
    hold_potential_depth: float
    hold_ramp_start: float
    hold_ramp_end: float
    hold_release_time: float | None
    u1: float
    u2: float
    pulse_schedule: list[dict[str, float]]
    max_pulse_flow: float
    max_flow: float
    ballistic_density_gain_estimate: float
    initial_max_density: float
    max_density: float
    max_density_gain: float
    max_density_contrast: float
    density_peak_time: float
    density_peak_x: float
    initial_max_e2: float
    max_e2: float
    max_e2_gain: float
    initial_max_local_excess_energy: float
    max_local_excess_energy: float
    max_local_excess_energy_gain: float
    max_temperature_contrast: float
    density_retention_integral_after_peak: float
    min_density_retention_after_peak: float
    density_retention_at_window_end: float
    cumulative_trap_work: float
    injected_trap_work: float
    extracted_trap_work: float
    max_energy_balance_error: float
    max_energy_drift: float
    max_mass_drift: float
    min_f: float
    max_high_v_fraction: float
    samples: list[LensSample]


def parse_density_phases(text: str) -> list[float]:
    return parse_float_list(text)


def parse_optional_float(text: str) -> float | None:
    stripped = text.strip()
    if stripped.lower() in {"none", "off", "auto", ""}:
        return None
    return float(stripped)


def parse_pulse_schedule(text: str) -> list[dict[str, float]]:
    stripped = text.strip()
    if not stripped or stripped.lower() in {"none", "off", "0"}:
        return []
    pulses = []
    for item in stripped.split(","):
        parts = [float(part.strip()) for part in item.split(":") if part.strip()]
        if len(parts) not in {2, 3}:
            raise ValueError(
                "pulse schedule entries must be time_fraction:strength_ratio"
                " or time_fraction:strength_ratio:u2_ratio"
            )
        time_fraction, strength_ratio = parts[:2]
        u2_ratio = parts[2] if len(parts) == 3 else 0.0
        if not 0.0 < time_fraction < 1.0:
            raise ValueError("pulse time fractions must lie strictly between 0 and 1")
        pulses.append({
            "time_fraction": float(time_fraction),
            "strength_ratio": float(strength_ratio),
            "u2_ratio": float(u2_ratio),
        })
    return sorted(pulses, key=lambda item: item["time_fraction"])


def parse_pulse_schedules(text: str) -> list[list[dict[str, float]]]:
    schedules = [
        parse_pulse_schedule(part)
        for part in text.split(";")
        if part.strip()
    ]
    return schedules or [[]]


def lens_amplitudes(k_wave: float,
                    focus_time: float,
                    lens_strength: float,
                    u2_ratio: float) -> tuple[float, float]:
    denominator = 1.0 + 2.0 * u2_ratio
    if abs(denominator) < 1.0e-10:
        raise ValueError("u2_ratio too close to -0.5; near-axis focal slope vanishes")
    u1 = lens_strength / (k_wave * focus_time * denominator)
    return u1, u2_ratio * u1


def lens_flow(x: onp.ndarray,
              *,
              k_wave: float,
              focus_x: float,
              u1: float,
              u2: float) -> onp.ndarray:
    theta = k_wave * (x - focus_x)
    return -u1 * onp.sin(theta) - u2 * onp.sin(2.0 * theta)


def smoothstep(value: float) -> float:
    value = min(max(value, 0.0), 1.0)
    return value * value * (3.0 - 2.0 * value)


def hold_envelope(time: float,
                  *,
                  ramp_start: float,
                  ramp_end: float,
                  release_time: float | None) -> float:
    if release_time is not None and time >= release_time:
        return 0.0
    if ramp_end <= ramp_start:
        return 1.0 if time >= ramp_start else 0.0
    if time <= ramp_start:
        return 0.0
    if time >= ramp_end:
        return 1.0
    return smoothstep((time - ramp_start) / (ramp_end - ramp_start))


def hold_trap_field(grid: Grid,
                    time: float,
                    *,
                    focus_x: float,
                    depth: float,
                    mode: int,
                    ramp_start: float,
                    ramp_end: float,
                    release_time: float | None) -> Array:
    amplitude = depth * hold_envelope(
        time,
        ramp_start=ramp_start,
        ramp_end=ramp_end,
        release_time=release_time,
    )
    if amplitude == 0.0:
        return np.zeros(grid.nx, dtype=float)
    wave = mode * grid.k_wave
    theta = wave * (grid.x - focus_x)
    return amplitude * wave * np.sin(theta)


def lens_physical(x: onp.ndarray,
                  velocity: onp.ndarray,
                  *,
                  k_wave: float,
                  focus_x: float,
                  sigma_v: float,
                  density_amp: float,
                  density_phase: float,
                  u1: float,
                  u2: float) -> tuple[onp.ndarray, dict[str, float]]:
    theta = k_wave * (x - focus_x)
    density = 1.0 + density_amp * onp.cos(theta - density_phase)
    density_min = float(onp.min(density))
    if density_min <= 0.0:
        raise ValueError("density_amp/density_phase produced nonpositive density")
    density /= float(onp.mean(density))

    flow = lens_flow(x, k_wave=k_wave, focus_x=focus_x, u1=u1, u2=u2)
    sigma = max(sigma_v, 1.0e-8)
    v = velocity[None, :]
    physical = (
        density[:, None]
        * onp.exp(-0.5 * ((v - flow[:, None]) / sigma) ** 2)
        / (math.sqrt(2.0 * math.pi) * sigma)
    )
    physical /= float(onp.mean(trapezoid(physical, velocity, axis=1)))
    diagnostics = {
        "max_flow": float(onp.max(onp.abs(flow))),
        "initial_density_contrast_physical": float(onp.max(density) / onp.min(density)),
    }
    return physical, diagnostics


def lens_initial_state(grid: Grid,
                       *,
                       focus_x: float,
                       sigma_v: float,
                       density_amp: float,
                       density_phase: float,
                       u1: float,
                       u2: float,
                       projection_velocity_points: int) -> tuple[Array, dict[str, float]]:
    velocity = onp.linspace(
        -grid.vmax,
        grid.vmax,
        max(projection_velocity_points, 4 * grid.nv),
    )
    physical, diagnostics = lens_physical(
        onp.asarray(asnumpy(grid.x)),
        velocity,
        k_wave=grid.k_wave,
        focus_x=focus_x,
        sigma_v=sigma_v,
        density_amp=density_amp,
        density_phase=density_phase,
        u1=u1,
        u2=u2,
    )
    return project_physical_to_hermite(grid, physical, velocity), diagnostics


def apply_velocity_kick(grid: Grid,
                        f: Array,
                        *,
                        focus_x: float,
                        u1: float,
                        u2: float,
                        velocity_points: int) -> Array:
    velocity = onp.linspace(
        -grid.vmax,
        grid.vmax,
        max(velocity_points, 4 * grid.nv),
    )
    velocity_backend = np.asarray(velocity)
    _velocity, physical_backend = reconstruct_hermite_distribution(
        grid,
        f,
        velocity=velocity_backend,
    )
    physical = onp.asarray(asnumpy(physical_backend))
    x = onp.asarray(asnumpy(grid.x))
    kick = lens_flow(x, k_wave=grid.k_wave, focus_x=focus_x, u1=u1, u2=u2)
    shifted = onp.empty_like(physical)
    for index, delta_u in enumerate(kick):
        shifted[index, :] = onp.interp(
            velocity - delta_u,
            velocity,
            physical[index, :],
            left=0.0,
            right=0.0,
        )
    density = trapezoid(shifted, velocity, axis=1)
    mean_density = float(onp.mean(density))
    if mean_density <= 0.0:
        raise ValueError("velocity kick produced nonpositive mean density")
    shifted /= mean_density
    return project_physical_to_hermite(grid, shifted, velocity)


def local_moments(grid: Grid, f: Array) -> tuple[Array, Array, Array, Array, Array]:
    density = f[:, 0]
    current = hermite_multiply_v(grid, f)[:, 0]
    second = hermite_multiply_v2_moment(grid, f)
    safe_density = np.maximum(density, 1.0e-14)
    flow = current / safe_density
    temperature = second / safe_density - flow * flow
    return density, current, second, flow, temperature


def sample_state(grid: Grid,
                 time: float,
                 f: Array,
                 *,
                 trap_field: Array | None = None,
                 cumulative_trap_work: float = 0.0,
                 injected_trap_work: float = 0.0,
                 extracted_trap_work: float = 0.0) -> LensSample:
    efield, _charge = poisson_field(grid, f)
    if trap_field is None:
        trap_field = np.zeros(grid.nx, dtype=float)
    density, _current, second, _flow, temperature = local_moments(grid, f)
    local_energy = 0.5 * efield * efield + 0.5 * second
    local_excess = 0.5 * efield * efield + 0.5 * (second - 1.0)
    density_peak_index = int(to_scalar(np.argmax(density)))
    hotspot_index = int(to_scalar(np.argmax(local_excess)))
    high_k, high_v = storage_tail_fractions(grid, f)
    density_min = to_scalar(np.min(density))
    density_max = to_scalar(np.max(density))
    temperature_mean = to_scalar(np.mean(temperature))
    temperature_max = to_scalar(np.max(temperature))
    return LensSample(
        time=float(time),
        total_electric_energy=electric_energy(grid, efield),
        max_e2=float(to_scalar(np.max(efield * efield))),
        max_density=float(density_max),
        density_contrast=float(
            density_max / max(density_min, 1.0e-300)
            if density_min > 0.0 else math.inf
        ),
        temperature_contrast=float(
            temperature_max / max(temperature_mean, 1.0e-300)
            if temperature_mean > 0.0 else math.inf
        ),
        max_local_energy=float(to_scalar(np.max(local_energy))),
        max_local_excess_energy=float(to_scalar(np.max(local_excess))),
        density_peak_x=float(to_scalar(grid.x[density_peak_index])),
        hotspot_x=float(to_scalar(grid.x[hotspot_index])),
        total_energy=total_energy(grid, f, efield),
        trap_power_into_plasma=port_power_into_plasma(grid, f, trap_field),
        cumulative_trap_work=float(cumulative_trap_work),
        injected_trap_work=float(injected_trap_work),
        extracted_trap_work=float(extracted_trap_work),
        mass=mass(grid, f),
        min_f=min_distribution_value(grid, f),
        high_v_fraction=float(high_v),
    )


def integrate_signed_work(dt: float, p0: float, p1: float) -> tuple[float, float, float]:
    work = 0.5 * dt * (p0 + p1)
    if work >= 0.0:
        return work, work, 0.0
    return work, 0.0, -work


def controlled_lens_step(grid: Grid,
                         time: float,
                         f: Array,
                         dt: float,
                         *,
                         focus_x: float,
                         hold_potential_depth: float,
                         hold_mode: int,
                         hold_ramp_start: float,
                         hold_ramp_end: float,
                         hold_release_time: float | None,
                         streaming: object | None) -> Array:
    def field_at(stage_time: float, stage_f: Array) -> Array:
        self_efield, _charge = poisson_field(grid, stage_f, assume_dealiased=True)
        trap = hold_trap_field(
            grid,
            stage_time,
            focus_x=focus_x,
            depth=hold_potential_depth,
            mode=hold_mode,
            ramp_start=hold_ramp_start,
            ramp_end=hold_ramp_end,
            release_time=hold_release_time,
        )
        return self_efield + trap

    return time_step_rk4(
        grid,
        time,
        f,
        dt,
        field_at,
        time_integrator="integrating-factor",
        streaming=streaming,
    )


def run_case(grid: Grid,
             streaming: object,
             *,
             focus_time: float,
             focus_x: float,
             sigma_v: float,
             density_amp: float,
             density_phase: float,
             lens_strength: float,
             u2_ratio: float,
             hold_potential_depth: float,
             hold_release_time: float | None,
             pulse_schedule: list[dict[str, float]],
             args: argparse.Namespace) -> LensResult:
    u1, u2 = lens_amplitudes(grid.k_wave, focus_time, lens_strength, u2_ratio)
    f, diagnostics = lens_initial_state(
        grid,
        focus_x=focus_x,
        sigma_v=sigma_v,
        density_amp=density_amp,
        density_phase=density_phase,
        u1=u1,
        u2=u2,
        projection_velocity_points=args.projection_velocity_points,
    )
    tfinal = args.tfinal if args.tfinal is not None else args.time_factor * focus_time
    steps = math.ceil(tfinal / args.dt)
    pulse_steps: dict[int, list[dict[str, float]]] = {}
    applied_pulses = []
    for pulse in pulse_schedule:
        pulse_time = pulse["time_fraction"] * focus_time
        pulse_step = max(1, min(steps - 1, round(pulse_time / args.dt)))
        actual_time = pulse_step * args.dt
        remaining_time = max(focus_time - actual_time, args.dt)
        pulse_u1, pulse_u2 = lens_amplitudes(
            grid.k_wave,
            remaining_time,
            lens_strength * pulse["strength_ratio"],
            pulse["u2_ratio"],
        )
        pulse_record = {
            **pulse,
            "time": float(actual_time),
            "u1": float(pulse_u1),
            "u2": float(pulse_u2),
        }
        pulse_steps.setdefault(pulse_step, []).append(pulse_record)
        applied_pulses.append(pulse_record)
    x_cpu = onp.asarray(asnumpy(grid.x))
    max_pulse_flow = 0.0
    for pulse in applied_pulses:
        flow = lens_flow(
            x_cpu,
            k_wave=grid.k_wave,
            focus_x=focus_x,
            u1=pulse["u1"],
            u2=pulse["u2"],
        )
        max_pulse_flow = max(max_pulse_flow, float(onp.max(onp.abs(flow))))

    initial_mass = mass(grid, f)
    samples: list[LensSample] = []
    time = 0.0
    cumulative_trap_work = 0.0
    injected_trap_work = 0.0
    extracted_trap_work = 0.0
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            trap_field = hold_trap_field(
                grid,
                time,
                focus_x=focus_x,
                depth=hold_potential_depth,
                mode=args.hold_mode,
                ramp_start=args.hold_ramp_start,
                ramp_end=args.hold_ramp_end,
                release_time=hold_release_time,
            )
            samples.append(
                sample_state(
                    grid,
                    time,
                    f,
                    trap_field=trap_field,
                    cumulative_trap_work=cumulative_trap_work,
                    injected_trap_work=injected_trap_work,
                    extracted_trap_work=extracted_trap_work,
                )
            )
        if step == steps:
            break
        for pulse in pulse_steps.get(step, []):
            f = apply_velocity_kick(
                grid,
                f,
                focus_x=focus_x,
                u1=pulse["u1"],
                u2=pulse["u2"],
                velocity_points=args.kick_velocity_points,
            )
        trap0 = hold_trap_field(
            grid,
            time,
            focus_x=focus_x,
            depth=hold_potential_depth,
            mode=args.hold_mode,
            ramp_start=args.hold_ramp_start,
            ramp_end=args.hold_ramp_end,
            release_time=hold_release_time,
        )
        p0 = port_power_into_plasma(grid, f, trap0)
        if hold_potential_depth == 0.0:
            next_f = full_rk4_step(
                grid,
                time,
                f,
                args.dt,
                time_integrator="integrating-factor",
                streaming=streaming,
            )
        else:
            next_f = controlled_lens_step(
                grid,
                time,
                f,
                args.dt,
                focus_x=focus_x,
                hold_potential_depth=hold_potential_depth,
                hold_mode=args.hold_mode,
                hold_ramp_start=args.hold_ramp_start,
                hold_ramp_end=args.hold_ramp_end,
                hold_release_time=hold_release_time,
                streaming=streaming,
            )
        next_time = time + args.dt
        trap1 = hold_trap_field(
            grid,
            next_time,
            focus_x=focus_x,
            depth=hold_potential_depth,
            mode=args.hold_mode,
            ramp_start=args.hold_ramp_start,
            ramp_end=args.hold_ramp_end,
            release_time=hold_release_time,
        )
        p1 = port_power_into_plasma(grid, next_f, trap1)
        work, injected, extracted = integrate_signed_work(args.dt, p0, p1)
        cumulative_trap_work += work
        injected_trap_work += injected
        extracted_trap_work += extracted
        f = next_f
        time = next_time

    initial = samples[0]
    best_density = max(samples, key=lambda item: item.max_density)
    max_e2 = max(item.max_e2 for item in samples)
    max_local_excess = max(item.max_local_excess_energy for item in samples)
    ballistic_gain = (
        (2.0 * math.pi / grid.k_wave)
        / (math.sqrt(2.0 * math.pi) * sigma_v * focus_time)
    )
    post_peak = [
        sample for sample in samples
        if sample.time >= best_density.time - 1.0e-12
    ]
    post_times = [sample.time for sample in post_peak]
    peak_density = max(best_density.max_density, 1.0e-300)
    post_retention = [sample.max_density / peak_density for sample in post_peak]
    if len(post_times) >= 2:
        retention_integral = float(
            onp.trapezoid(onp.asarray(post_retention), onp.asarray(post_times))
        )
    else:
        retention_integral = 0.0
    end_retention = samples[-1].max_density / peak_density
    max_energy_balance_error = max(
        abs((sample.total_energy - initial.total_energy) - sample.cumulative_trap_work)
        for sample in samples
    )
    return LensResult(
        focus_time_design=float(focus_time),
        focus_x=float(focus_x),
        sigma_v=float(sigma_v),
        density_amp=float(density_amp),
        density_phase=float(density_phase),
        lens_strength=float(lens_strength),
        u2_ratio=float(u2_ratio),
        hold_potential_depth=float(hold_potential_depth),
        hold_ramp_start=float(args.hold_ramp_start),
        hold_ramp_end=float(args.hold_ramp_end),
        hold_release_time=(
            None if hold_release_time is None else float(hold_release_time)
        ),
        pulse_schedule=applied_pulses,
        max_pulse_flow=float(max_pulse_flow),
        u1=float(u1),
        u2=float(u2),
        max_flow=float(diagnostics["max_flow"]),
        ballistic_density_gain_estimate=float(ballistic_gain),
        initial_max_density=float(initial.max_density),
        max_density=float(best_density.max_density),
        max_density_gain=float(best_density.max_density / max(initial.max_density, 1.0e-300)),
        max_density_contrast=float(max(item.density_contrast for item in samples)),
        density_peak_time=float(best_density.time),
        density_peak_x=float(best_density.density_peak_x),
        initial_max_e2=float(initial.max_e2),
        max_e2=float(max_e2),
        max_e2_gain=float(max_e2 / max(initial.max_e2, args.e2_gain_floor)),
        initial_max_local_excess_energy=float(initial.max_local_excess_energy),
        max_local_excess_energy=float(max_local_excess),
        max_local_excess_energy_gain=float(
            max_local_excess / max(abs(initial.max_local_excess_energy), 1.0e-300)
        ),
        max_temperature_contrast=float(max(item.temperature_contrast for item in samples)),
        density_retention_integral_after_peak=float(retention_integral),
        min_density_retention_after_peak=float(min(post_retention)),
        density_retention_at_window_end=float(end_retention),
        cumulative_trap_work=float(cumulative_trap_work),
        injected_trap_work=float(injected_trap_work),
        extracted_trap_work=float(extracted_trap_work),
        max_energy_balance_error=float(max_energy_balance_error),
        max_energy_drift=float(
            max(abs(item.total_energy - initial.total_energy) for item in samples)
        ),
        max_mass_drift=float(max(abs(item.mass - initial_mass) for item in samples)),
        min_f=float(min(item.min_f for item in samples)),
        max_high_v_fraction=float(max(item.high_v_fraction for item in samples)),
        samples=samples,
    )


def clean_metric(item: dict) -> float:
    if item["min_f"] < -1.0e-3:
        return -math.inf
    if item["max_high_v_fraction"] > 2.0e-2:
        return -math.inf
    if (
        not item["pulse_schedule"]
        and item["hold_potential_depth"] == 0.0
        and item["max_energy_drift"] > 1.0e-4
    ):
        return -math.inf
    if item["hold_potential_depth"] != 0.0 and item["max_energy_balance_error"] > 1.0e-4:
        return -math.inf
    return item["max_density_gain"]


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
        f"T={item['focus_time_design']:g},s={item['sigma_v']:g},r={item['u2_ratio']:g},p={len(item['pulse_schedule'])}"
        for item in results
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2), constrained_layout=True)
    axes[0].semilogy(x_values, [item["max_density_gain"] for item in results], "o-", label="density gain")
    axes[0].semilogy(x_values, [item["ballistic_density_gain_estimate"] for item in results], "k:", label="ballistic estimate")
    axes[0].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[0].set_title("Density focusing")
    axes[0].grid(alpha=0.25, which="both")
    axes[0].legend()

    axes[1].semilogy(x_values, [item["max_e2_gain"] for item in results], "o-", label="E^2 gain")
    axes[1].semilogy(x_values, [item["max_local_excess_energy_gain"] for item in results], "s-", label="local excess gain")
    axes[1].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[1].set_title("Energy channels")
    axes[1].grid(alpha=0.25, which="both")
    axes[1].legend()

    best = max(results, key=clean_metric)
    times = [sample["time"] for sample in best["samples"]]
    axes[2].plot(times, [sample["max_density"] for sample in best["samples"]], label="max density")
    axes[2].plot(times, [sample["density_contrast"] for sample in best["samples"]], label="density contrast")
    axes[2].axvline(best["density_peak_time"], color="tab:red", lw=0.8, ls=":")
    axes[2].set_title("Best clean trace")
    axes[2].set_xlabel("time")
    axes[2].grid(alpha=0.25)
    axes[2].legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def collect_gif_frames(args: argparse.Namespace,
                       case: dict) -> list[dict]:
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax, "hermite")
    streaming = make_streaming_factor(
        grid,
        operator_cache_max_bytes=int(
            max(args.streaming_operator_cache_mb, 0.0) * 1024 * 1024
        ),
    )
    f, _diagnostics = lens_initial_state(
        grid,
        focus_x=case["focus_x"],
        sigma_v=case["sigma_v"],
        density_amp=case["density_amp"],
        density_phase=case["density_phase"],
        u1=case["u1"],
        u2=case["u2"],
        projection_velocity_points=args.projection_velocity_points,
    )
    tfinal = args.tfinal if args.tfinal is not None else args.time_factor * case["focus_time_design"]
    steps = math.ceil(tfinal / args.dt)
    pulse_steps: dict[int, list[dict[str, float]]] = {}
    for pulse in case["pulse_schedule"]:
        pulse_step = max(1, min(steps - 1, round(pulse["time"] / args.dt)))
        pulse_steps.setdefault(pulse_step, []).append(pulse)
    velocity_cpu = onp.linspace(-args.vmax, args.vmax, args.gif_velocity_points)
    velocity = np.asarray(velocity_cpu)
    frames: list[dict] = []
    time = 0.0
    gif_every = max(args.gif_every, 1)
    for step in range(steps + 1):
        if step % gif_every == 0 or step == steps:
            efield, _charge = poisson_field(grid, f)
            density, _current, second, flow, temperature = local_moments(grid, f)
            local_excess = 0.5 * efield * efield + 0.5 * (second - 1.0)
            _vel, physical = reconstruct_hermite_distribution(
                grid,
                f,
                velocity=velocity,
            )
            high_k, high_v = storage_tail_fractions(grid, f)
            frames.append({
                "time": float(time),
                "x": onp.asarray(asnumpy(grid.x)),
                "velocity": velocity_cpu,
                "physical": onp.asarray(asnumpy(physical)).T,
                "density": onp.asarray(asnumpy(density)),
                "temperature": onp.asarray(asnumpy(temperature)),
                "flow": onp.asarray(asnumpy(flow)),
                "efield": onp.asarray(asnumpy(efield)),
                "local_excess": onp.asarray(asnumpy(local_excess)),
                "min_f": float(onp.min(onp.asarray(asnumpy(physical)))),
                "high_k_fraction": float(high_k),
                "high_v_fraction": float(high_v),
            })
        if step == steps:
            break
        for pulse in pulse_steps.get(step, []):
            f = apply_velocity_kick(
                grid,
                f,
                focus_x=case["focus_x"],
                u1=pulse["u1"],
                u2=pulse["u2"],
                velocity_points=args.kick_velocity_points,
            )
        if case["hold_potential_depth"] == 0.0:
            f = full_rk4_step(
                grid,
                time,
                f,
                args.dt,
                time_integrator="integrating-factor",
                streaming=streaming,
            )
        else:
            f = controlled_lens_step(
                grid,
                time,
                f,
                args.dt,
                focus_x=case["focus_x"],
                hold_potential_depth=case["hold_potential_depth"],
                hold_mode=args.hold_mode,
                hold_ramp_start=case["hold_ramp_start"],
                hold_ramp_end=case["hold_ramp_end"],
                hold_release_time=case["hold_release_time"],
                streaming=streaming,
            )
        time += args.dt
    return frames


def write_gif(path: str,
              args: argparse.Namespace,
              payload: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    case = payload["best_clean"]
    frames = collect_gif_frames(args, case)
    if not frames:
        raise ValueError("no frames collected for GIF")

    all_f = onp.concatenate([frame["physical"].ravel() for frame in frames])
    finite_f = all_f[onp.isfinite(all_f)]
    f_vmin, f_vmax = onp.percentile(finite_f, [1.0, 99.5])
    if abs(f_vmax - f_vmin) < 1.0e-14:
        f_vmax = f_vmin + 1.0e-14
    density_max = max(float(onp.max(frame["density"])) for frame in frames)
    temperature_max = max(float(onp.max(frame["temperature"])) for frame in frames)
    flow_abs_max = max(float(onp.max(onp.abs(frame["flow"]))) for frame in frames)
    e_abs_max = max(float(onp.max(onp.abs(frame["efield"]))) for frame in frames)
    excess_min = min(float(onp.min(frame["local_excess"])) for frame in frames)
    excess_max = max(float(onp.max(frame["local_excess"])) for frame in frames)
    x = frames[0]["x"]
    velocity = frames[0]["velocity"]
    extent = [float(x[0]), float(x[-1]), float(velocity[0]), float(velocity[-1])]

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), constrained_layout=True)
    image = axes[0, 0].imshow(
        frames[0]["physical"],
        origin="lower",
        aspect="auto",
        extent=extent,
        vmin=f_vmin,
        vmax=f_vmax,
        cmap="viridis",
    )
    axes[0, 0].set_title("phase-space f(x,v)")
    axes[0, 0].set_xlabel("x")
    axes[0, 0].set_ylabel("v")
    fig.colorbar(image, ax=axes[0, 0], fraction=0.046, pad=0.04)

    density_line, = axes[0, 1].plot(x, frames[0]["density"], label="density")
    temp_line, = axes[0, 1].plot(x, frames[0]["temperature"], label="temperature")
    axes[0, 1].set_ylim(0.0, 1.05 * max(density_max, temperature_max, 1.0))
    axes[0, 1].set_title("moments")
    axes[0, 1].set_xlabel("x")
    axes[0, 1].grid(alpha=0.25)
    axes[0, 1].legend(loc="upper right")

    flow_line, = axes[1, 0].plot(x, frames[0]["flow"], label="flow")
    e_line, = axes[1, 0].plot(x, frames[0]["efield"], label="E")
    axes[1, 0].set_ylim(
        -1.1 * max(flow_abs_max, e_abs_max, 1.0e-12),
        1.1 * max(flow_abs_max, e_abs_max, 1.0e-12),
    )
    axes[1, 0].set_title("lens flow and electric field")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].grid(alpha=0.25)
    axes[1, 0].legend(loc="upper right")

    excess_line, = axes[1, 1].plot(x, frames[0]["local_excess"], color="tab:red")
    axes[1, 1].set_ylim(
        excess_min - 0.05 * max(excess_max - excess_min, 1.0e-12),
        excess_max + 0.05 * max(excess_max - excess_min, 1.0e-12),
    )
    axes[1, 1].set_title("local excess energy")
    axes[1, 1].set_xlabel("x")
    axes[1, 1].grid(alpha=0.25)
    title = fig.suptitle("")

    def update(index: int):
        frame = frames[index]
        image.set_data(frame["physical"])
        density_line.set_ydata(frame["density"])
        temp_line.set_ydata(frame["temperature"])
        flow_line.set_ydata(frame["flow"])
        e_line.set_ydata(frame["efield"])
        excess_line.set_ydata(frame["local_excess"])
        title.set_text(
            f"phase-space lens  t={frame['time']:.3f}  "
            f"max n={onp.max(frame['density']):.2f}  "
            f"min f={frame['min_f']:.2e}  "
            f"Hermite tail={frame['high_v_fraction']:.2e}"
        )
        return (
            image,
            density_line,
            temp_line,
            flow_line,
            e_line,
            excess_line,
            title,
        )

    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=args.gif_interval_ms,
        blit=False,
    )
    animation.save(path, writer=PillowWriter(fps=args.gif_fps))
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
    focus_times = parse_float_list(args.focus_time_values)
    sigma_values = parse_float_list(args.sigma_v_values)
    density_amps = parse_float_list(args.density_amp_values)
    density_phases = parse_density_phases(args.density_phase_values)
    lens_strengths = parse_float_list(args.lens_strength_values)
    u2_ratios = parse_float_list(args.u2_ratio_values)
    hold_depths = parse_float_list(args.hold_potential_depth_values)
    hold_release_time = parse_optional_float(args.hold_release_time)
    pulse_schedules = parse_pulse_schedules(args.pulse_schedules)
    results = [
        run_case(
            grid,
            streaming,
            focus_time=focus_time,
            focus_x=focus_x,
            sigma_v=sigma_v,
            density_amp=density_amp,
            density_phase=density_phase,
            lens_strength=lens_strength,
            u2_ratio=u2_ratio,
            hold_potential_depth=hold_depth,
            hold_release_time=hold_release_time,
            pulse_schedule=pulse_schedule,
            args=args,
        )
        for focus_time in focus_times
        for sigma_v in sigma_values
        for density_amp in density_amps
        for density_phase in density_phases
        for lens_strength in lens_strengths
        for u2_ratio in u2_ratios
        for hold_depth in hold_depths
        for pulse_schedule in pulse_schedules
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
            "focus_x": focus_x,
            "tfinal": args.tfinal,
            "time_factor": args.time_factor,
            "focus_time_values": focus_times,
            "sigma_v_values": sigma_values,
            "density_amp_values": density_amps,
            "density_phase_values": density_phases,
            "lens_strength_values": lens_strengths,
            "u2_ratio_values": u2_ratios,
            "hold_potential_depth_values": hold_depths,
            "hold_mode": args.hold_mode,
            "hold_ramp_start": args.hold_ramp_start,
            "hold_ramp_end": args.hold_ramp_end,
            "hold_release_time": hold_release_time,
            "pulse_schedules": pulse_schedules,
            "kick_velocity_points": args.kick_velocity_points,
            "projection_velocity_points": args.projection_velocity_points,
            "record_every": args.record_every,
            "e2_gain_floor": args.e2_gain_floor,
            "clean_thresholds": {
                "min_f_floor": -1.0e-3,
                "max_high_v_fraction": 2.0e-2,
                "max_energy_drift_unforced_only": 1.0e-4,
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
    parser.add_argument("--focus-x", type=float, default=None)
    parser.add_argument("--tfinal", type=float, default=None)
    parser.add_argument("--time-factor", type=float, default=1.4)
    parser.add_argument("--focus-time-values", default="0.5,0.75,1.0")
    parser.add_argument("--sigma-v-values", default="0.5,0.75,1.0")
    parser.add_argument("--density-amp-values", default="0.0")
    parser.add_argument("--density-phase-values", default="0.0")
    parser.add_argument("--lens-strength-values", default="0.8,1.0,1.2")
    parser.add_argument("--u2-ratio-values", default="-0.2,0.0,0.2")
    parser.add_argument("--hold-potential-depth-values", default="0.0")
    parser.add_argument("--hold-mode", type=int, default=1)
    parser.add_argument("--hold-ramp-start", type=float, default=0.55)
    parser.add_argument("--hold-ramp-end", type=float, default=0.75)
    parser.add_argument("--hold-release-time", default="none")
    parser.add_argument(
        "--pulse-schedules",
        default="none",
        help=(
            "semicolon-separated correction schedules. Each schedule is a "
            "comma-separated list of time_fraction:strength_ratio[:u2_ratio] "
            "entries, for example 'none;0.5:0.08:0;0.4:0.06:0,0.7:-0.03:0'."
        ),
    )
    parser.add_argument("--projection-velocity-points", type=int, default=1024)
    parser.add_argument("--kick-velocity-points", type=int, default=1024)
    parser.add_argument("--record-every", type=int, default=20)
    parser.add_argument("--e2-gain-floor", type=float, default=1.0e-24)
    parser.add_argument("--streaming-operator-cache-mb", type=float, default=64.0)
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    parser.add_argument("--gif", default=None)
    parser.add_argument("--gif-every", type=int, default=20)
    parser.add_argument("--gif-fps", type=int, default=8)
    parser.add_argument("--gif-interval-ms", type=int, default=125)
    parser.add_argument("--gif-velocity-points", type=int, default=192)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_experiment(args)
    output = args.output or os.path.join(
        tempfile.gettempdir(),
        "nonlinear_landau_phase_space_lens_hotspot.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")
    if args.gif:
        write_gif(args.gif, args, payload)
        print(f"Wrote {args.gif}")

    best = payload["best_clean"]
    print(
        f"best T={best['focus_time_design']:.6g} "
        f"focus_x={best['focus_x']:.6g} "
        f"sigma={best['sigma_v']:.6g} "
        f"strength={best['lens_strength']:.6g} "
        f"u2_ratio={best['u2_ratio']:.6g} "
        f"hold_phi={best['hold_potential_depth']:.6g} "
        f"pulses={len(best['pulse_schedule'])} "
        f"density_amp={best['density_amp']:.6g} "
        f"max_density_gain={best['max_density_gain']:.6e} "
        f"density_contrast={best['max_density_contrast']:.6e} "
        f"ret_int={best['density_retention_integral_after_peak']:.6e} "
        f"ret_end={best['density_retention_at_window_end']:.6e} "
        f"density_peak_t={best['density_peak_time']:.6g} "
        f"max_E2_gain={best['max_e2_gain']:.6e} "
        f"local_excess_gain={best['max_local_excess_energy_gain']:.6e} "
        f"trap_work={best['cumulative_trap_work']:.6e} "
        f"energy_balance={best['max_energy_balance_error']:.6e} "
        f"min_f={best['min_f']:.6e} "
        f"tail={best['max_high_v_fraction']:.6e} "
        f"energy_drift={best['max_energy_drift']:.6e}"
    )
    for item in payload["results"]:
        print(
            f"T={item['focus_time_design']:.6g} "
            f"focus_x={item['focus_x']:.6g} "
            f"sigma={item['sigma_v']:.6g} "
            f"strength={item['lens_strength']:.6g} "
            f"u2_ratio={item['u2_ratio']:.6g} "
            f"hold_phi={item['hold_potential_depth']:.6g} "
            f"pulses={len(item['pulse_schedule'])} "
            f"density_amp={item['density_amp']:.6g} "
            f"max_density_gain={item['max_density_gain']:.6e} "
            f"density_contrast={item['max_density_contrast']:.6e} "
            f"ret_int={item['density_retention_integral_after_peak']:.6e} "
            f"ret_end={item['density_retention_at_window_end']:.6e} "
            f"density_peak_t={item['density_peak_time']:.6g} "
            f"max_E2_gain={item['max_e2_gain']:.6e} "
            f"local_excess_gain={item['max_local_excess_energy_gain']:.6e} "
            f"trap_work={item['cumulative_trap_work']:.6e} "
            f"energy_balance={item['max_energy_balance_error']:.6e} "
            f"min_f={item['min_f']:.6e} "
            f"tail={item['max_high_v_fraction']:.6e} "
            f"energy_drift={item['max_energy_drift']:.6e}"
        )


if __name__ == "__main__":
    main()
