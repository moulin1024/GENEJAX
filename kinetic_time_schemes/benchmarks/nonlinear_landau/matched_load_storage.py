"""Matched-load extraction for nonlinear 1D1V Vlasov-Poisson.

This benchmark tests the efficient extraction mechanism suggested by the
linear Landau model: after a charging pulse and hold time, connect a load
matched to the modal current,

    E_load(x,t) = gamma w(t) sum_{k in K} Pi_k J(x,t),

where Pi_k keeps one spatial Fourier mode.  With the solver convention
``f_t + v f_x - E f_v = 0``, the external port power into the plasma is

    P_in = - int J E_ctrl dx,

so the matched load has negative power and extracts energy.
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
from .controlled_storage_mvp import (
    Pulse,
    control_field,
    current_density,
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
from .storage_mvp import (
    electric_energy,
    mass,
    min_distribution_value,
    parse_float_list,
    storage_tail_fractions,
    total_energy,
)


@dataclass
class MatchedLoadSample:
    time: float
    self_electric_energy: float
    total_energy: float
    prescribed_power_in: float
    load_power_in: float
    total_power_in: float
    cumulative_prescribed_work: float
    cumulative_load_work: float
    injected_work: float
    extracted_work: float
    mass: float
    min_f: float
    high_v_fraction: float


@dataclass
class MatchedLoadResult:
    hold_time: float
    load_gamma: float
    load_modes: list[int]
    initial_excess_energy: float
    injected_work: float
    extracted_work: float
    mode_extracted_work: dict[str, float]
    efficiency: float
    extraction_ratio_to_initial_excess: float
    final_total_energy: float
    max_energy_balance_error: float
    max_mass_drift: float
    min_f: float
    samples: list[MatchedLoadSample]


def hann_window(time: float, start: float, duration: float) -> float:
    if duration <= 0.0:
        return 0.0
    if time < start or time > start + duration:
        return 0.0
    tau = (time - start) / duration
    return math.sin(math.pi * tau) ** 2


def modal_projection(grid: Grid, value: Array, mode: int) -> Array:
    mode = abs(int(mode))
    if mode == 0 or mode > grid.nx // 2:
        return np.zeros_like(value)
    coeffs = np.fft.rfft(value)
    filtered = np.zeros_like(coeffs)
    filtered[mode] = coeffs[mode]
    return np.fft.irfft(filtered, n=grid.nx)


def parse_int_list(text: str) -> list[int]:
    values = [int(part.strip()) for part in text.split(",") if part.strip()]
    if not values:
        raise ValueError(f"empty integer list: {text!r}")
    return values


def parse_mode_sets(text: str) -> list[tuple[int, ...]]:
    mode_sets: list[tuple[int, ...]] = []
    for group in text.split(";"):
        if not group.strip():
            continue
        modes = tuple(sorted(set(parse_int_list(group))))
        if not modes:
            continue
        mode_sets.append(modes)
    if not mode_sets:
        raise ValueError(f"empty mode-set list: {text!r}")
    return mode_sets


def matched_load_fields_by_mode(grid: Grid,
                                f: Array,
                                time: float,
                                *,
                                load_modes: tuple[int, ...],
                                load_start: float,
                                load_duration: float,
                                load_gamma: float) -> dict[int, Array]:
    window = hann_window(time, load_start, load_duration)
    if window == 0.0 or load_gamma == 0.0:
        return {
            mode: np.zeros(grid.nx, dtype=float)
            for mode in load_modes
        }
    current = current_density(grid, f)
    return {
        mode: load_gamma * window * modal_projection(grid, current, mode)
        for mode in load_modes
    }


def matched_load_field(grid: Grid,
                       f: Array,
                       time: float,
                       *,
                       load_modes: tuple[int, ...],
                       load_start: float,
                       load_duration: float,
                       load_gamma: float) -> Array:
    if not load_modes:
        return np.zeros(grid.nx, dtype=float)
    fields = matched_load_fields_by_mode(
        grid,
        f,
        time,
        load_modes=load_modes,
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
    )
    total = np.zeros(grid.nx, dtype=float)
    for field in fields.values():
        total = total + field
    return total


def prescribed_and_load_fields(grid: Grid,
                               f: Array,
                               time: float,
                               pulses: list[Pulse],
                               *,
                               load_modes: tuple[int, ...],
                               load_start: float,
                               load_duration: float,
                               load_gamma: float) -> tuple[Array, Array]:
    prescribed = control_field(grid, time, pulses)
    load = matched_load_field(
        grid,
        f,
        time,
        load_modes=load_modes,
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
    )
    return prescribed, load


def controlled_matched_step(grid: Grid,
                            time: float,
                            f: Array,
                            dt: float,
                            pulses: list[Pulse],
                            *,
                            load_modes: tuple[int, ...],
                            load_start: float,
                            load_duration: float,
                            load_gamma: float,
                            streaming: object | None) -> Array:
    def field_at(stage_time: float, stage_f: Array) -> Array:
        self_efield, _charge = poisson_field(grid, stage_f, assume_dealiased=True)
        prescribed, load = prescribed_and_load_fields(
            grid,
            stage_f,
            stage_time,
            pulses,
            load_modes=load_modes,
            load_start=load_start,
            load_duration=load_duration,
            load_gamma=load_gamma,
        )
        return self_efield + prescribed + load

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
           pulses: list[Pulse],
           *,
           load_modes: tuple[int, ...],
           load_start: float,
           load_duration: float,
           load_gamma: float) -> tuple[float, float, float]:
    prescribed, load = prescribed_and_load_fields(
        grid,
        f,
        time,
        pulses,
        load_modes=load_modes,
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
    )
    prescribed_power = port_power_into_plasma(grid, f, prescribed)
    load_power = port_power_into_plasma(grid, f, load)
    return prescribed_power, load_power, prescribed_power + load_power


def load_powers_by_mode(grid: Grid,
                        f: Array,
                        time: float,
                        *,
                        load_modes: tuple[int, ...],
                        load_start: float,
                        load_duration: float,
                        load_gamma: float) -> dict[int, float]:
    fields = matched_load_fields_by_mode(
        grid,
        f,
        time,
        load_modes=load_modes,
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
    )
    return {
        mode: port_power_into_plasma(grid, f, field)
        for mode, field in fields.items()
    }


def integrate_signed_work(dt: float, p0: float, p1: float) -> tuple[float, float]:
    work = 0.5 * dt * (p0 + p1)
    if work >= 0.0:
        return work, 0.0
    return 0.0, -work


def make_sample(grid: Grid,
                f: Array,
                time: float,
                pulses: list[Pulse],
                *,
                load_modes: tuple[int, ...],
                load_start: float,
                load_duration: float,
                load_gamma: float,
                cumulative_prescribed_work: float,
                cumulative_load_work: float,
                injected_work: float,
                extracted_work: float) -> MatchedLoadSample:
    self_efield, _charge = poisson_field(grid, f)
    prescribed_power, load_power, total_power = powers(
        grid,
        f,
        time,
        pulses,
        load_modes=load_modes,
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
    )
    _high_k, high_v = storage_tail_fractions(grid, f)
    return MatchedLoadSample(
        time=float(time),
        self_electric_energy=electric_energy(grid, self_efield),
        total_energy=total_energy(grid, f, self_efield),
        prescribed_power_in=float(prescribed_power),
        load_power_in=float(load_power),
        total_power_in=float(total_power),
        cumulative_prescribed_work=float(cumulative_prescribed_work),
        cumulative_load_work=float(cumulative_load_work),
        injected_work=float(injected_work),
        extracted_work=float(extracted_work),
        mass=mass(grid, f),
        min_f=min_distribution_value(grid, f),
        high_v_fraction=float(high_v),
    )


def run_case(grid: Grid,
             streaming: object,
             *,
             hold_time: float,
             load_gamma: float,
             load_modes: tuple[int, ...],
             args: argparse.Namespace) -> MatchedLoadResult:
    load_start = hold_time
    steps = math.ceil((hold_time + args.load_duration + args.post_window) / args.dt)
    tfinal = steps * args.dt
    pulses = [
        Pulse(
            start=0.0,
            duration=args.charge_duration,
            amplitude=args.charge_amplitude,
            mode=args.charge_mode,
            phase=args.charge_phase,
        )
    ]

    f = initial_distribution(grid, args.initial_alpha)
    baseline_f = initial_distribution(grid, 0.0)
    baseline_e, _baseline_charge = poisson_field(grid, baseline_f)
    baseline_energy = total_energy(grid, baseline_f, baseline_e)
    initial_e, _charge = poisson_field(grid, f)
    initial_energy = total_energy(grid, f, initial_e)
    initial_excess_energy = max(initial_energy - baseline_energy, 0.0)
    initial_mass = mass(grid, f)
    cumulative_prescribed_work = 0.0
    cumulative_load_work = 0.0
    injected_work = 0.0
    extracted_work = 0.0
    mode_extracted_work = {mode: 0.0 for mode in load_modes}
    samples: list[MatchedLoadSample] = []

    time = 0.0
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            samples.append(
                make_sample(
                    grid,
                    f,
                    time,
                    pulses,
                    load_modes=load_modes,
                    load_start=load_start,
                    load_duration=args.load_duration,
                    load_gamma=load_gamma,
                    cumulative_prescribed_work=cumulative_prescribed_work,
                    cumulative_load_work=cumulative_load_work,
                    injected_work=injected_work,
                    extracted_work=extracted_work,
                )
            )
        if step == steps:
            break

        p_prescribed0, p_load0, _p_total0 = powers(
            grid,
            f,
            time,
            pulses,
            load_modes=load_modes,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        load_by_mode0 = load_powers_by_mode(
            grid,
            f,
            time,
            load_modes=load_modes,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        next_f = controlled_matched_step(
            grid,
            time,
            f,
            args.dt,
            pulses,
            load_modes=load_modes,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
            streaming=streaming,
        )
        next_time = time + args.dt
        p_prescribed1, p_load1, _p_total1 = powers(
            grid,
            next_f,
            next_time,
            pulses,
            load_modes=load_modes,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        load_by_mode1 = load_powers_by_mode(
            grid,
            next_f,
            next_time,
            load_modes=load_modes,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        prescribed_positive, prescribed_negative = integrate_signed_work(
            args.dt, p_prescribed0, p_prescribed1)
        load_positive, load_negative = integrate_signed_work(
            args.dt, p_load0, p_load1)
        for mode in load_modes:
            _mode_positive, mode_negative = integrate_signed_work(
                args.dt, load_by_mode0[mode], load_by_mode1[mode])
            mode_extracted_work[mode] += mode_negative
        cumulative_prescribed_work += 0.5 * args.dt * (
            p_prescribed0 + p_prescribed1
        )
        cumulative_load_work += 0.5 * args.dt * (p_load0 + p_load1)
        injected_work += prescribed_positive + load_positive
        extracted_work += prescribed_negative + load_negative
        f = next_f
        time = next_time

    max_balance_error = max(
        abs((sample.total_energy - initial_energy)
            - sample.cumulative_prescribed_work
            - sample.cumulative_load_work)
        for sample in samples
    )
    max_mass_drift = max(abs(sample.mass - initial_mass) for sample in samples)
    efficiency = 0.0 if injected_work <= 0.0 else extracted_work / injected_work
    extraction_ratio_to_initial_excess = (
        0.0 if initial_excess_energy <= 0.0
        else extracted_work / initial_excess_energy
    )
    return MatchedLoadResult(
        hold_time=float(hold_time),
        load_gamma=float(load_gamma),
        load_modes=[int(mode) for mode in load_modes],
        initial_excess_energy=float(initial_excess_energy),
        injected_work=float(injected_work),
        extracted_work=float(extracted_work),
        mode_extracted_work={
            str(mode): float(work)
            for mode, work in mode_extracted_work.items()
        },
        efficiency=float(efficiency),
        extraction_ratio_to_initial_excess=float(extraction_ratio_to_initial_excess),
        final_total_energy=float(samples[-1].total_energy),
        max_energy_balance_error=float(max_balance_error),
        max_mass_drift=float(max_mass_drift),
        min_f=float(min(sample.min_f for sample in samples)),
        samples=samples,
    )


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
    holds = sorted({item["hold_time"] for item in results})
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)
    for hold in holds:
        mode_sets = sorted({
            ",".join(str(mode) for mode in item["load_modes"])
            for item in results
            if item["hold_time"] == hold
        })
        items = [item for item in results if item["hold_time"] == hold]
        values = [
            item["efficiency"]
            if item["injected_work"] > 0.0
            else item["extraction_ratio_to_initial_excess"]
            for item in items
        ]
        if len(mode_sets) == 1:
            axes[0].semilogx(
                [item["load_gamma"] for item in items],
                values,
                marker="o",
                label=f"T={hold:g}, K={mode_sets[0]}",
            )
        else:
            x_values = list(range(1, len(items) + 1))
            labels = [
                f"g={item['load_gamma']:g},K={','.join(str(m) for m in item['load_modes'])}"
                for item in items
            ]
            axes[0].plot(x_values, values, marker="o", label=f"T={hold:g}")
            axes[0].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[0].set_title("Matched-load extraction")
    axes[0].set_xlabel("load gamma / modes")
    axes[0].set_ylabel("extracted work / input or initial excess")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    best = max(results, key=result_metric)
    samples = best["samples"]
    times = [item["time"] for item in samples]
    axes[1].semilogy(
        times,
        onp.maximum([item["self_electric_energy"] for item in samples], 1.0e-300),
        label="self electric energy",
    )
    axes[1].semilogy(
        times,
        onp.maximum([item["total_energy"] for item in samples], 1.0e-300),
        label="total energy",
    )
    axes[1].axvline(best["hold_time"], color="black", lw=0.8, ls="--")
    axes[1].set_title(
        f"Best: T={best['hold_time']:g}, gamma={best['load_gamma']:g}, "
        f"K={','.join(str(mode) for mode in best['load_modes'])}"
    )
    axes[1].set_xlabel("time")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def result_metric(item: dict) -> float:
    if item["injected_work"] > 0.0:
        return item["efficiency"]
    return item["extraction_ratio_to_initial_excess"]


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
    hold_times = parse_float_list(args.hold_times)
    load_gammas = parse_float_list(args.load_gammas)
    if args.load_mode_sets:
        load_mode_sets = parse_mode_sets(args.load_mode_sets)
    elif args.load_modes:
        load_mode_sets = parse_mode_sets(args.load_modes)
    else:
        load_mode_sets = [(int(args.load_mode),)]
    results = [
        run_case(
            grid,
            streaming,
            hold_time=hold_time,
            load_gamma=load_gamma,
            load_modes=load_modes,
            args=args,
        )
        for hold_time in hold_times
        for load_gamma in load_gammas
        for load_modes in load_mode_sets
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
            "charge_amplitude": args.charge_amplitude,
            "charge_mode": args.charge_mode,
            "charge_phase": args.charge_phase,
            "charge_duration": args.charge_duration,
            "load_mode": args.load_mode,
            "load_mode_sets": [
                [int(mode) for mode in modes]
                for modes in load_mode_sets
            ],
            "load_duration": args.load_duration,
            "hold_times": hold_times,
            "load_gammas": load_gammas,
            "post_window": args.post_window,
            "record_every": args.record_every,
            "matched_load": "E_load = gamma * sum_{k in K} Pi_k J",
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
    parser.add_argument("--nv", type=int, default=96)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--streaming-operator-cache-mb", type=float, default=64.0)
    parser.add_argument("--initial-alpha", type=float, default=0.0)
    parser.add_argument("--charge-amplitude", type=float, default=0.02)
    parser.add_argument("--charge-mode", type=int, default=1)
    parser.add_argument("--charge-phase", type=float, default=0.0)
    parser.add_argument("--charge-duration", type=float, default=0.5)
    parser.add_argument("--load-mode", type=int, default=1)
    parser.add_argument("--load-modes", default=None)
    parser.add_argument("--load-mode-sets", default=None)
    parser.add_argument("--load-duration", type=float, default=1.0)
    parser.add_argument("--hold-times", default="2.0,4.0,6.0,8.0")
    parser.add_argument("--load-gammas", default="0.3,1.0,3.0,10.0")
    parser.add_argument("--post-window", type=float, default=1.0)
    parser.add_argument("--record-every", type=int, default=5)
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
        "nonlinear_landau_matched_load_storage.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")

    best = max(payload["results"], key=result_metric)
    print(
        f"best hold={best['hold_time']:.6g} "
            f"gamma={best['load_gamma']:.6g} "
            f"modes={','.join(str(mode) for mode in best['load_modes'])} "
            f"eta={best['efficiency']:.6e} "
            f"eta_initial={best['extraction_ratio_to_initial_excess']:.6e} "
            f"Win={best['injected_work']:.6e} "
            f"Wout={best['extracted_work']:.6e} "
            f"mode_Wout={best['mode_extracted_work']} "
        f"balance={best['max_energy_balance_error']:.6e} "
        f"mass={best['max_mass_drift']:.6e} "
        f"min_f={best['min_f']:.6e}"
    )
    for item in payload["results"]:
        print(
            f"hold={item['hold_time']:.6g} "
            f"gamma={item['load_gamma']:.6g} "
            f"modes={','.join(str(mode) for mode in item['load_modes'])} "
            f"eta={item['efficiency']:.6e} "
            f"eta_initial={item['extraction_ratio_to_initial_excess']:.6e} "
            f"Win={item['injected_work']:.6e} "
            f"Wout={item['extracted_work']:.6e} "
            f"mode_Wout={item['mode_extracted_work']} "
            f"balance={item['max_energy_balance_error']:.6e}"
        )


if __name__ == "__main__":
    main()
