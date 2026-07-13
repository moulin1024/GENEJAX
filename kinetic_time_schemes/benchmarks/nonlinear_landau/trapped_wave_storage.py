"""Drive-and-release trapped-wave storage probe for 1D1V Vlasov-Poisson.

The experiment tries to form a slowly decaying nonlinear Langmuir/BGK-like
state.  A resonant external drive charges the plasma,

    E_drive = A g(t) sin(k x - omega t + phase),

then the system is released.  Optionally a matched load is attached after a
hold time,

    E_load = gamma w(t) Pi_k J,

to measure how much of the stored coherent wave energy remains readable.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as onp

from ...array_backend import np, set_backend
from .controlled_storage_mvp import (
    modal_electric_energy,
    port_power_into_plasma,
)
from .frozen_spectrum import (
    Array,
    Grid,
    initial_distribution,
    make_grid,
    make_streaming_factor,
    poisson_field,
    time_step_rk4,
)
from .matched_load_storage import (
    integrate_signed_work,
    matched_load_field,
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
class TrappedWaveSample:
    time: float
    self_electric_energy: float
    storage_mode_energy: float
    total_energy: float
    drive_power_in: float
    load_power_in: float
    cumulative_drive_work: float
    cumulative_load_work: float
    drive_injected_work: float
    drive_extracted_work: float
    load_injected_work: float
    load_extracted_work: float
    mass: float
    min_f: float
    high_v_fraction: float


@dataclass
class TrappedWaveResult:
    drive_amplitude: float
    drive_omega: float
    drive_phase: float
    hold_time: float
    load_gamma: float
    initial_excess_energy: float
    release_excess_energy: float
    drive_injected_work: float
    drive_extracted_work: float
    net_drive_work: float
    load_injected_work: float
    load_extracted_work: float
    load_ratio_to_net_drive: float
    load_ratio_to_release_excess: float
    release_storage_mode_energy: float
    max_storage_mode_energy_after_release: float
    final_storage_mode_energy_before_load: float
    electric_retention_to_release: float
    max_energy_balance_error: float
    max_mass_drift: float
    min_f: float
    max_high_v_fraction: float
    samples: list[TrappedWaveSample]


def parse_phase(text: str) -> float:
    return float(eval(text, {"__builtins__": {}}, {"pi": math.pi}))


def parse_phase_list(text: str) -> list[float]:
    values = [parse_phase(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("expected at least one phase")
    return values


def linear_langmuir_frequency(k: float) -> float:
    return math.sqrt(1.0 + 3.0 * k * k)


def smooth_gate(time: float,
                start: float,
                duration: float,
                ramp_fraction: float) -> float:
    if duration <= 0.0 or time < start or time > start + duration:
        return 0.0
    ramp = min(0.5 * duration, max(0.0, ramp_fraction) * duration)
    if ramp <= 0.0:
        return 1.0
    tau = time - start
    if tau < ramp:
        return math.sin(0.5 * math.pi * tau / ramp) ** 2
    if tau > duration - ramp:
        return math.sin(0.5 * math.pi * (duration - tau) / ramp) ** 2
    return 1.0


def drive_field(grid: Grid,
                time: float,
                *,
                amplitude: float,
                mode: int,
                omega: float,
                phase: float,
                start: float,
                duration: float,
                ramp_fraction: float) -> Array:
    gate = smooth_gate(time, start, duration, ramp_fraction)
    if gate == 0.0 or amplitude == 0.0:
        return np.zeros(grid.nx, dtype=float)
    theta = grid.k_wave * grid.x
    return amplitude * gate * np.sin(mode * theta - omega * time + phase)


def controlled_step(grid: Grid,
                    time: float,
                    f: Array,
                    dt: float,
                    *,
                    drive_amplitude: float,
                    drive_mode: int,
                    drive_omega: float,
                    drive_phase: float,
                    drive_duration: float,
                    drive_ramp_fraction: float,
                    load_start: float,
                    load_duration: float,
                    load_gamma: float,
                    load_mode: int,
                    streaming: object | None) -> Array:
    def field_at(stage_time: float, stage_f: Array) -> Array:
        self_efield, _charge = poisson_field(grid, stage_f, assume_dealiased=True)
        drive = drive_field(
            grid,
            stage_time,
            amplitude=drive_amplitude,
            mode=drive_mode,
            omega=drive_omega,
            phase=drive_phase,
            start=0.0,
            duration=drive_duration,
            ramp_fraction=drive_ramp_fraction,
        )
        load = matched_load_field(
            grid,
            stage_f,
            stage_time,
            load_modes=(load_mode,),
            load_start=load_start,
            load_duration=load_duration,
            load_gamma=load_gamma,
        )
        return self_efield + drive + load

    return time_step_rk4(
        grid,
        time,
        f,
        dt,
        field_at,
        time_integrator="integrating-factor",
        streaming=streaming,
    )


def powers(grid: Grid,
           f: Array,
           time: float,
           *,
           drive_amplitude: float,
           drive_mode: int,
           drive_omega: float,
           drive_phase: float,
           drive_duration: float,
           drive_ramp_fraction: float,
           load_start: float,
           load_duration: float,
           load_gamma: float,
           load_mode: int) -> tuple[float, float]:
    drive = drive_field(
        grid,
        time,
        amplitude=drive_amplitude,
        mode=drive_mode,
        omega=drive_omega,
        phase=drive_phase,
        start=0.0,
        duration=drive_duration,
        ramp_fraction=drive_ramp_fraction,
    )
    load = matched_load_field(
        grid,
        f,
        time,
        load_modes=(load_mode,),
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
    )
    return (
        port_power_into_plasma(grid, f, drive),
        port_power_into_plasma(grid, f, load),
    )


def sample_state(grid: Grid,
                 f: Array,
                 time: float,
                 *,
                 storage_mode: int,
                 drive_amplitude: float,
                 drive_mode: int,
                 drive_omega: float,
                 drive_phase: float,
                 drive_duration: float,
                 drive_ramp_fraction: float,
                 load_start: float,
                 load_duration: float,
                 load_gamma: float,
                 load_mode: int,
                 cumulative_drive_work: float,
                 cumulative_load_work: float,
                 drive_injected_work: float,
                 drive_extracted_work: float,
                 load_injected_work: float,
                 load_extracted_work: float) -> TrappedWaveSample:
    self_efield, _charge = poisson_field(grid, f)
    drive_power, load_power = powers(
        grid,
        f,
        time,
        drive_amplitude=drive_amplitude,
        drive_mode=drive_mode,
        drive_omega=drive_omega,
        drive_phase=drive_phase,
        drive_duration=drive_duration,
        drive_ramp_fraction=drive_ramp_fraction,
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
        load_mode=load_mode,
    )
    _high_k, high_v = storage_tail_fractions(grid, f)
    return TrappedWaveSample(
        time=float(time),
        self_electric_energy=electric_energy(grid, self_efield),
        storage_mode_energy=modal_electric_energy(grid, self_efield, storage_mode),
        total_energy=total_energy(grid, f, self_efield),
        drive_power_in=float(drive_power),
        load_power_in=float(load_power),
        cumulative_drive_work=float(cumulative_drive_work),
        cumulative_load_work=float(cumulative_load_work),
        drive_injected_work=float(drive_injected_work),
        drive_extracted_work=float(drive_extracted_work),
        load_injected_work=float(load_injected_work),
        load_extracted_work=float(load_extracted_work),
        mass=mass(grid, f),
        min_f=min_distribution_value(grid, f),
        high_v_fraction=float(high_v),
    )


def nearest_sample(samples: list[TrappedWaveSample],
                   target_time: float) -> TrappedWaveSample:
    return min(samples, key=lambda item: abs(item.time - target_time))


def run_case(grid: Grid,
             streaming: object,
             *,
             drive_amplitude: float,
             drive_omega: float,
             drive_phase: float,
             hold_time: float,
             load_gamma: float,
             args: argparse.Namespace) -> TrappedWaveResult:
    release_time = args.drive_duration
    load_start = release_time + hold_time
    tfinal = load_start + args.load_duration + args.post_window
    steps = math.ceil(tfinal / args.dt)
    tfinal = steps * args.dt

    f = initial_distribution(grid, args.initial_alpha)
    baseline_f = initial_distribution(grid, 0.0)
    baseline_e, _ = poisson_field(grid, baseline_f)
    baseline_energy = total_energy(grid, baseline_f, baseline_e)
    initial_e, _ = poisson_field(grid, f)
    initial_energy = total_energy(grid, f, initial_e)
    initial_excess_energy = max(initial_energy - baseline_energy, 0.0)
    initial_mass = mass(grid, f)

    cumulative_drive_work = 0.0
    cumulative_load_work = 0.0
    drive_injected_work = 0.0
    drive_extracted_work = 0.0
    load_injected_work = 0.0
    load_extracted_work = 0.0
    samples: list[TrappedWaveSample] = []

    time = 0.0
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            samples.append(
                sample_state(
                    grid,
                    f,
                    time,
                    storage_mode=args.storage_mode,
                    drive_amplitude=drive_amplitude,
                    drive_mode=args.drive_mode,
                    drive_omega=drive_omega,
                    drive_phase=drive_phase,
                    drive_duration=args.drive_duration,
                    drive_ramp_fraction=args.drive_ramp_fraction,
                    load_start=load_start,
                    load_duration=args.load_duration,
                    load_gamma=load_gamma,
                    load_mode=args.load_mode,
                    cumulative_drive_work=cumulative_drive_work,
                    cumulative_load_work=cumulative_load_work,
                    drive_injected_work=drive_injected_work,
                    drive_extracted_work=drive_extracted_work,
                    load_injected_work=load_injected_work,
                    load_extracted_work=load_extracted_work,
                )
            )
        if step == steps:
            break

        p_drive0, p_load0 = powers(
            grid,
            f,
            time,
            drive_amplitude=drive_amplitude,
            drive_mode=args.drive_mode,
            drive_omega=drive_omega,
            drive_phase=drive_phase,
            drive_duration=args.drive_duration,
            drive_ramp_fraction=args.drive_ramp_fraction,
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
            drive_amplitude=drive_amplitude,
            drive_mode=args.drive_mode,
            drive_omega=drive_omega,
            drive_phase=drive_phase,
            drive_duration=args.drive_duration,
            drive_ramp_fraction=args.drive_ramp_fraction,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
            load_mode=args.load_mode,
            streaming=streaming,
        )
        next_time = time + args.dt
        p_drive1, p_load1 = powers(
            grid,
            next_f,
            next_time,
            drive_amplitude=drive_amplitude,
            drive_mode=args.drive_mode,
            drive_omega=drive_omega,
            drive_phase=drive_phase,
            drive_duration=args.drive_duration,
            drive_ramp_fraction=args.drive_ramp_fraction,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
            load_mode=args.load_mode,
        )
        drive_positive, drive_negative = integrate_signed_work(
            args.dt, p_drive0, p_drive1)
        load_positive, load_negative = integrate_signed_work(
            args.dt, p_load0, p_load1)
        cumulative_drive_work += 0.5 * args.dt * (p_drive0 + p_drive1)
        cumulative_load_work += 0.5 * args.dt * (p_load0 + p_load1)
        drive_injected_work += drive_positive
        drive_extracted_work += drive_negative
        load_injected_work += load_positive
        load_extracted_work += load_negative
        f = next_f
        time = next_time

    release = nearest_sample(samples, release_time)
    before_load = [
        sample for sample in samples
        if release_time - 1.0e-12 <= sample.time <= load_start + 1.0e-12
    ] or [release]
    final_before_load = nearest_sample(samples, load_start)
    release_excess_energy = max(release.total_energy - baseline_energy, 0.0)
    net_drive_work = drive_injected_work - drive_extracted_work
    max_balance_error = max(
        abs((sample.total_energy - initial_energy)
            - sample.cumulative_drive_work
            - sample.cumulative_load_work)
        for sample in samples
    )
    max_mass_drift = max(abs(sample.mass - initial_mass) for sample in samples)
    if net_drive_work > 0.0:
        load_ratio_to_net_drive = load_extracted_work / net_drive_work
    else:
        load_ratio_to_net_drive = 0.0
    if release_excess_energy > 0.0:
        load_ratio_to_release_excess = load_extracted_work / release_excess_energy
    else:
        load_ratio_to_release_excess = 0.0
    if release.storage_mode_energy > 0.0:
        electric_retention = (
            final_before_load.storage_mode_energy / release.storage_mode_energy
        )
    else:
        electric_retention = 0.0

    return TrappedWaveResult(
        drive_amplitude=float(drive_amplitude),
        drive_omega=float(drive_omega),
        drive_phase=float(drive_phase),
        hold_time=float(hold_time),
        load_gamma=float(load_gamma),
        initial_excess_energy=float(initial_excess_energy),
        release_excess_energy=float(release_excess_energy),
        drive_injected_work=float(drive_injected_work),
        drive_extracted_work=float(drive_extracted_work),
        net_drive_work=float(net_drive_work),
        load_injected_work=float(load_injected_work),
        load_extracted_work=float(load_extracted_work),
        load_ratio_to_net_drive=float(load_ratio_to_net_drive),
        load_ratio_to_release_excess=float(load_ratio_to_release_excess),
        release_storage_mode_energy=float(release.storage_mode_energy),
        max_storage_mode_energy_after_release=float(
            max(sample.storage_mode_energy for sample in before_load)
        ),
        final_storage_mode_energy_before_load=float(
            final_before_load.storage_mode_energy
        ),
        electric_retention_to_release=float(electric_retention),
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
    if item["load_ratio_to_net_drive"] > 0.0:
        return item["load_ratio_to_net_drive"]
    return item["electric_retention_to_release"]


def write_plot(path: str, payload: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    results = payload["results"]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.3), constrained_layout=True)
    x_values = list(range(1, len(results) + 1))
    labels = [
        f"A={item['drive_amplitude']:g},w={item['drive_omega']:.2g},T={item['hold_time']:g}"
        for item in results
    ]
    axes[0].plot(
        x_values,
        [item["electric_retention_to_release"] for item in results],
        "o-",
        label="W_E(hold) / W_E(release)",
    )
    axes[0].plot(
        x_values,
        [item["load_ratio_to_net_drive"] for item in results],
        "s-",
        label="load out / net drive",
    )
    axes[0].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[0].set_title("Retention and readout")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].semilogy(
        x_values,
        onp.maximum(
            [item["release_storage_mode_energy"] for item in results],
            1.0e-300,
        ),
        "o-",
        label="release",
    )
    axes[1].semilogy(
        x_values,
        onp.maximum(
            [item["final_storage_mode_energy_before_load"] for item in results],
            1.0e-300,
        ),
        "s-",
        label="before load",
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
        onp.maximum(
            [sample["storage_mode_energy"] for sample in samples],
            1.0e-300,
        ),
        label="storage mode W_E",
    )
    axes[2].semilogy(
        times,
        onp.maximum(
            [sample["self_electric_energy"] for sample in samples],
            1.0e-300,
        ),
        label="total W_E",
    )
    release_time = payload["config"]["drive_duration"]
    axes[2].axvline(release_time, color="black", lw=0.8, ls="--")
    axes[2].axvline(
        release_time + best["hold_time"],
        color="tab:green",
        lw=0.8,
        ls="-.",
    )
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
    drive_amplitudes = parse_float_list(args.drive_amplitudes)
    if args.drive_omegas == "langmuir":
        drive_omegas = [linear_langmuir_frequency(args.drive_mode * args.k_wave)]
    else:
        drive_omegas = parse_float_list(args.drive_omegas)
    drive_phases = parse_phase_list(args.drive_phases)
    hold_times = parse_float_list(args.hold_times)
    load_gammas = parse_float_list(args.load_gammas)
    results = [
        run_case(
            grid,
            streaming,
            drive_amplitude=drive_amplitude,
            drive_omega=drive_omega,
            drive_phase=drive_phase,
            hold_time=hold_time,
            load_gamma=load_gamma,
            args=args,
        )
        for drive_amplitude in drive_amplitudes
        for drive_omega in drive_omegas
        for drive_phase in drive_phases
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
            "initial_alpha": args.initial_alpha,
            "storage_mode": args.storage_mode,
            "drive_mode": args.drive_mode,
            "drive_duration": args.drive_duration,
            "drive_ramp_fraction": args.drive_ramp_fraction,
            "drive_amplitudes": drive_amplitudes,
            "drive_omegas": drive_omegas,
            "drive_phases": drive_phases,
            "hold_times": hold_times,
            "load_mode": args.load_mode,
            "load_duration": args.load_duration,
            "load_gammas": load_gammas,
            "post_window": args.post_window,
            "record_every": args.record_every,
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
    parser.add_argument("--initial-alpha", type=float, default=0.0)
    parser.add_argument("--storage-mode", type=int, default=1)
    parser.add_argument("--drive-mode", type=int, default=1)
    parser.add_argument("--drive-amplitudes", default="0.02,0.05,0.1,0.2")
    parser.add_argument("--drive-omegas", default="langmuir")
    parser.add_argument("--drive-phases", default="0")
    parser.add_argument("--drive-duration", type=float, default=8.0)
    parser.add_argument("--drive-ramp-fraction", type=float, default=0.25)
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
        "nonlinear_landau_trapped_wave_storage.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")

    best = max(payload["results"], key=result_metric)
    print(
        f"best A={best['drive_amplitude']:.6g} "
        f"omega={best['drive_omega']:.6g} "
        f"phase={best['drive_phase']:.6g} "
        f"hold={best['hold_time']:.6g} "
        f"gamma={best['load_gamma']:.6g} "
        f"retention={best['electric_retention_to_release']:.6e} "
        f"load/net_drive={best['load_ratio_to_net_drive']:.6e} "
        f"load/release={best['load_ratio_to_release_excess']:.6e} "
        f"drive_net={best['net_drive_work']:.6e} "
        f"Wout_load={best['load_extracted_work']:.6e} "
        f"WE_release={best['release_storage_mode_energy']:.6e} "
        f"WE_hold={best['final_storage_mode_energy_before_load']:.6e} "
        f"balance={best['max_energy_balance_error']:.6e} "
        f"mass={best['max_mass_drift']:.6e} "
        f"min_f={best['min_f']:.6e}"
    )
    for item in payload["results"]:
        print(
            f"A={item['drive_amplitude']:.6g} "
            f"omega={item['drive_omega']:.6g} "
            f"phase={item['drive_phase']:.6g} "
            f"hold={item['hold_time']:.6g} "
            f"gamma={item['load_gamma']:.6g} "
            f"retention={item['electric_retention_to_release']:.6e} "
            f"load/net_drive={item['load_ratio_to_net_drive']:.6e} "
            f"load/release={item['load_ratio_to_release_excess']:.6e} "
            f"drive_net={item['net_drive_work']:.6e} "
            f"Wout_load={item['load_extracted_work']:.6e} "
            f"WE_release={item['release_storage_mode_energy']:.6e} "
            f"WE_hold={item['final_storage_mode_energy_before_load']:.6e} "
            f"balance={item['max_energy_balance_error']:.6e}"
        )


if __name__ == "__main__":
    main()
