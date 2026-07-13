"""Echo refocusing followed by matched-load extraction.

This benchmark tests whether a pump pulse can refocus phase-mixed Hermite
structure into a low spatial current, then extract it with a matched load,

    E_load(x,t) = gamma w(t) sum_{k in K} Pi_k J(x,t).

For an initial/source mode ``k_s`` and pump mode ``k_p > k_s``, the classical
echo estimate is

    t_echo = (k_p t_pump - k_s t_source) / (k_p - k_s),

where pulse times are pulse centers.  The accounting keeps prescribed pulse
work separate from matched-load work so pump energy is not counted as recovered
stored energy.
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
    Pulse,
    control_field,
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
    parse_int_list,
    parse_mode_sets,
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
class EchoLoadSample:
    time: float
    self_electric_energy: float
    echo_mode_energy: float
    total_energy: float
    prescribed_power_in: float
    load_power_in: float
    cumulative_prescribed_work: float
    cumulative_load_work: float
    prescribed_injected_work: float
    prescribed_extracted_work: float
    load_injected_work: float
    load_extracted_work: float
    mass: float
    min_f: float
    high_v_fraction: float


@dataclass
class EchoLoadResult:
    hold_time: float
    pump_amplitude: float
    pump_phase: float
    load_gamma: float
    load_modes: list[int]
    source_mode: int
    pump_mode: int
    echo_mode: int
    source_center: float
    pump_center: float
    predicted_echo_time: float
    load_start: float
    initial_excess_energy: float
    prescribed_injected_work: float
    prescribed_extracted_work: float
    load_injected_work: float
    load_extracted_work: float
    gross_load_ratio_to_initial_excess: float
    net_external_ratio_to_initial_excess: float
    max_echo_mode_energy_after_pump: float
    observed_echo_time: float
    final_total_energy: float
    max_energy_balance_error: float
    max_mass_drift: float
    min_f: float
    max_high_v_fraction: float
    samples: list[EchoLoadSample]


def parse_phase(text: str) -> float:
    return float(eval(text, {"__builtins__": {}}, {"pi": math.pi}))


def parse_phase_list(text: str) -> list[float]:
    phases = [parse_phase(item.strip()) for item in text.split(",") if item.strip()]
    if not phases:
        raise ValueError("expected at least one phase")
    return phases


def echo_time_from_centers(source_mode: int,
                           pump_mode: int,
                           source_center: float,
                           pump_center: float) -> float:
    echo_mode = pump_mode - source_mode
    if echo_mode <= 0:
        raise ValueError("pump-mode must be larger than source-mode")
    return (pump_mode * pump_center - source_mode * source_center) / echo_mode


def resolve_load_mode_sets(args: argparse.Namespace,
                           echo_mode: int) -> list[tuple[int, ...]]:
    if args.load_mode_sets:
        text = args.load_mode_sets.replace("echo", str(echo_mode))
        text = text.replace("source", str(args.source_mode))
        text = text.replace("pump", str(args.pump_mode))
        return parse_mode_sets(text)
    if args.load_modes:
        text = args.load_modes.replace("echo", str(echo_mode))
        text = text.replace("source", str(args.source_mode))
        text = text.replace("pump", str(args.pump_mode))
        return [tuple(sorted(set(parse_int_list(text))))]
    return [(echo_mode,)]


def controlled_step(grid: Grid,
                    time: float,
                    f: Array,
                    dt: float,
                    prescribed_pulses: list[Pulse],
                    *,
                    load_modes: tuple[int, ...],
                    load_start: float,
                    load_duration: float,
                    load_gamma: float,
                    streaming: object | None) -> Array:
    def field_at(stage_time: float, stage_f: Array) -> Array:
        self_efield, _charge = poisson_field(grid, stage_f, assume_dealiased=True)
        prescribed = control_field(grid, stage_time, prescribed_pulses)
        load = matched_load_field(
            grid,
            stage_f,
            stage_time,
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
           prescribed_pulses: list[Pulse],
           *,
           load_modes: tuple[int, ...],
           load_start: float,
           load_duration: float,
           load_gamma: float) -> tuple[float, float]:
    prescribed = control_field(grid, time, prescribed_pulses)
    load = matched_load_field(
        grid,
        f,
        time,
        load_modes=load_modes,
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
    )
    return (
        port_power_into_plasma(grid, f, prescribed),
        port_power_into_plasma(grid, f, load),
    )


def sample_state(grid: Grid,
                 f: Array,
                 time: float,
                 prescribed_pulses: list[Pulse],
                 *,
                 echo_mode: int,
                 load_modes: tuple[int, ...],
                 load_start: float,
                 load_duration: float,
                 load_gamma: float,
                 cumulative_prescribed_work: float,
                 cumulative_load_work: float,
                 prescribed_injected_work: float,
                 prescribed_extracted_work: float,
                 load_injected_work: float,
                 load_extracted_work: float) -> EchoLoadSample:
    self_efield, _charge = poisson_field(grid, f)
    prescribed_power, load_power = powers(
        grid,
        f,
        time,
        prescribed_pulses,
        load_modes=load_modes,
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
    )
    _high_k, high_v = storage_tail_fractions(grid, f)
    return EchoLoadSample(
        time=float(time),
        self_electric_energy=electric_energy(grid, self_efield),
        echo_mode_energy=modal_electric_energy(grid, self_efield, echo_mode),
        total_energy=total_energy(grid, f, self_efield),
        prescribed_power_in=float(prescribed_power),
        load_power_in=float(load_power),
        cumulative_prescribed_work=float(cumulative_prescribed_work),
        cumulative_load_work=float(cumulative_load_work),
        prescribed_injected_work=float(prescribed_injected_work),
        prescribed_extracted_work=float(prescribed_extracted_work),
        load_injected_work=float(load_injected_work),
        load_extracted_work=float(load_extracted_work),
        mass=mass(grid, f),
        min_f=min_distribution_value(grid, f),
        high_v_fraction=float(high_v),
    )


def run_case(grid: Grid,
             streaming: object,
             *,
             hold_time: float,
             pump_amplitude: float,
             pump_phase: float,
             load_gamma: float,
             load_modes: tuple[int, ...],
             args: argparse.Namespace) -> EchoLoadResult:
    source_center = 0.0
    prescribed_pulses: list[Pulse] = []
    if args.charge_amplitude != 0.0 and args.charge_duration > 0.0:
        source_center = 0.5 * args.charge_duration
        prescribed_pulses.append(
            Pulse(
                start=0.0,
                duration=args.charge_duration,
                amplitude=args.charge_amplitude,
                mode=args.source_mode,
                phase=parse_phase(args.charge_phase),
            )
        )

    pump_start = hold_time
    pump_center = pump_start + 0.5 * args.pump_duration
    pump_end = pump_start + args.pump_duration
    echo_mode = args.pump_mode - args.source_mode
    predicted_echo_time = echo_time_from_centers(
        args.source_mode,
        args.pump_mode,
        source_center,
        pump_center,
    )
    load_start = max(pump_end, predicted_echo_time - 0.5 * args.load_duration)
    tfinal = max(
        load_start + args.load_duration + args.post_window,
        predicted_echo_time + args.echo_window,
    )
    steps = math.ceil(tfinal / args.dt)
    tfinal = steps * args.dt
    prescribed_pulses.append(
        Pulse(
            start=pump_start,
            duration=args.pump_duration,
            amplitude=pump_amplitude,
            mode=args.pump_mode,
            phase=pump_phase,
        )
    )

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
    prescribed_injected_work = 0.0
    prescribed_extracted_work = 0.0
    load_injected_work = 0.0
    load_extracted_work = 0.0
    samples: list[EchoLoadSample] = []

    time = 0.0
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            samples.append(
                sample_state(
                    grid,
                    f,
                    time,
                    prescribed_pulses,
                    echo_mode=echo_mode,
                    load_modes=load_modes,
                    load_start=load_start,
                    load_duration=args.load_duration,
                    load_gamma=load_gamma,
                    cumulative_prescribed_work=cumulative_prescribed_work,
                    cumulative_load_work=cumulative_load_work,
                    prescribed_injected_work=prescribed_injected_work,
                    prescribed_extracted_work=prescribed_extracted_work,
                    load_injected_work=load_injected_work,
                    load_extracted_work=load_extracted_work,
                )
            )
        if step == steps:
            break

        p_prescribed0, p_load0 = powers(
            grid,
            f,
            time,
            prescribed_pulses,
            load_modes=load_modes,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        next_f = controlled_step(
            grid,
            time,
            f,
            args.dt,
            prescribed_pulses,
            load_modes=load_modes,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
            streaming=streaming,
        )
        next_time = time + args.dt
        p_prescribed1, p_load1 = powers(
            grid,
            next_f,
            next_time,
            prescribed_pulses,
            load_modes=load_modes,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        prescribed_positive, prescribed_negative = integrate_signed_work(
            args.dt, p_prescribed0, p_prescribed1)
        load_positive, load_negative = integrate_signed_work(
            args.dt, p_load0, p_load1)
        cumulative_prescribed_work += 0.5 * args.dt * (
            p_prescribed0 + p_prescribed1
        )
        cumulative_load_work += 0.5 * args.dt * (p_load0 + p_load1)
        prescribed_injected_work += prescribed_positive
        prescribed_extracted_work += prescribed_negative
        load_injected_work += load_positive
        load_extracted_work += load_negative
        f = next_f
        time = next_time

    max_balance_error = max(
        abs((sample.total_energy - initial_energy)
            - sample.cumulative_prescribed_work
            - sample.cumulative_load_work)
        for sample in samples
    )
    max_mass_drift = max(abs(sample.mass - initial_mass) for sample in samples)
    after_pump = [
        sample for sample in samples
        if sample.time >= pump_end - 1.0e-12
    ] or samples[-1:]
    observed = max(after_pump, key=lambda item: item.echo_mode_energy)
    net_external_work = (
        load_extracted_work + prescribed_extracted_work
        - load_injected_work - prescribed_injected_work
    )
    if initial_excess_energy > 0.0:
        gross_ratio = load_extracted_work / initial_excess_energy
        net_ratio = net_external_work / initial_excess_energy
    else:
        gross_ratio = 0.0
        net_ratio = 0.0

    return EchoLoadResult(
        hold_time=float(hold_time),
        pump_amplitude=float(pump_amplitude),
        pump_phase=float(pump_phase),
        load_gamma=float(load_gamma),
        load_modes=[int(mode) for mode in load_modes],
        source_mode=int(args.source_mode),
        pump_mode=int(args.pump_mode),
        echo_mode=int(echo_mode),
        source_center=float(source_center),
        pump_center=float(pump_center),
        predicted_echo_time=float(predicted_echo_time),
        load_start=float(load_start),
        initial_excess_energy=float(initial_excess_energy),
        prescribed_injected_work=float(prescribed_injected_work),
        prescribed_extracted_work=float(prescribed_extracted_work),
        load_injected_work=float(load_injected_work),
        load_extracted_work=float(load_extracted_work),
        gross_load_ratio_to_initial_excess=float(gross_ratio),
        net_external_ratio_to_initial_excess=float(net_ratio),
        max_echo_mode_energy_after_pump=float(observed.echo_mode_energy),
        observed_echo_time=float(observed.time),
        final_total_energy=float(samples[-1].total_energy),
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
    return item["net_external_ratio_to_initial_excess"]


def write_plot(path: str, payload: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    results = payload["results"]
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.3), constrained_layout=True)
    x_values = list(range(1, len(results) + 1))
    labels = [
        f"A={item['pump_amplitude']:g},p={item['pump_phase']:.2g},g={item['load_gamma']:g}"
        for item in results
    ]
    axes[0].plot(
        x_values,
        [item["gross_load_ratio_to_initial_excess"] for item in results],
        "o-",
        label="gross load",
    )
    axes[0].plot(
        x_values,
        [item["net_external_ratio_to_initial_excess"] for item in results],
        "s-",
        label="net external",
    )
    axes[0].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[0].set_ylabel("work / initial excess")
    axes[0].set_title("Echo + matched load")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    axes[1].semilogy(
        x_values,
        onp.maximum(
            [item["max_echo_mode_energy_after_pump"] for item in results],
            1.0e-300,
        ),
        "o-",
    )
    axes[1].set_xticks(x_values, labels, rotation=35, ha="right")
    axes[1].set_title("Echo-mode electric energy")
    axes[1].grid(alpha=0.25)

    best = max(results, key=result_metric)
    samples = best["samples"]
    times = [item["time"] for item in samples]
    axes[2].semilogy(
        times,
        onp.maximum([item["self_electric_energy"] for item in samples], 1.0e-300),
        label="self W_E",
    )
    axes[2].semilogy(
        times,
        onp.maximum([item["echo_mode_energy"] for item in samples], 1.0e-300),
        label="echo-mode W_E",
    )
    axes[2].axvline(best["hold_time"], color="black", lw=0.8, ls="--")
    axes[2].axvline(best["predicted_echo_time"], color="tab:red", lw=0.8, ls=":")
    axes[2].axvline(best["load_start"], color="tab:green", lw=0.8, ls="-.")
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
    hold_times = parse_float_list(args.hold_times)
    pump_amplitudes = parse_float_list(args.pump_amplitudes)
    pump_phases = parse_phase_list(args.pump_phases)
    load_gammas = parse_float_list(args.load_gammas)
    echo_mode = args.pump_mode - args.source_mode
    load_mode_sets = resolve_load_mode_sets(args, echo_mode)
    results = [
        run_case(
            grid,
            streaming,
            hold_time=hold_time,
            pump_amplitude=pump_amplitude,
            pump_phase=pump_phase,
            load_gamma=load_gamma,
            load_modes=load_modes,
            args=args,
        )
        for hold_time in hold_times
        for pump_amplitude in pump_amplitudes
        for pump_phase in pump_phases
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
            "source_mode": args.source_mode,
            "charge_amplitude": args.charge_amplitude,
            "charge_phase": args.charge_phase,
            "charge_duration": args.charge_duration,
            "pump_mode": args.pump_mode,
            "pump_duration": args.pump_duration,
            "pump_amplitudes": pump_amplitudes,
            "pump_phases": pump_phases,
            "echo_mode": echo_mode,
            "load_mode_sets": [
                [int(mode) for mode in modes]
                for modes in load_mode_sets
            ],
            "load_duration": args.load_duration,
            "load_gammas": load_gammas,
            "hold_times": hold_times,
            "post_window": args.post_window,
            "echo_window": args.echo_window,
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
    parser.add_argument("--nv", type=int, default=128)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.005)
    parser.add_argument("--streaming-operator-cache-mb", type=float, default=64.0)
    parser.add_argument("--initial-alpha", type=float, default=0.5)
    parser.add_argument("--source-mode", type=int, default=1)
    parser.add_argument("--charge-amplitude", type=float, default=0.0)
    parser.add_argument("--charge-phase", default="0")
    parser.add_argument("--charge-duration", type=float, default=0.5)
    parser.add_argument("--pump-mode", type=int, default=3)
    parser.add_argument("--pump-duration", type=float, default=0.5)
    parser.add_argument("--pump-amplitudes", default="0.02,0.05,0.1")
    parser.add_argument("--pump-phases", default="0,0.5*pi,pi,1.5*pi")
    parser.add_argument("--load-modes", default="echo")
    parser.add_argument("--load-mode-sets", default=None)
    parser.add_argument("--load-duration", type=float, default=1.0)
    parser.add_argument("--load-gammas", default="10.0,100.0")
    parser.add_argument("--hold-times", default="2.0")
    parser.add_argument("--post-window", type=float, default=0.75)
    parser.add_argument("--echo-window", type=float, default=0.75)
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
        "nonlinear_landau_echo_matched_load_storage.json",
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
        f"pump_A={best['pump_amplitude']:.6g} "
        f"pump_phase={best['pump_phase']:.6g} "
        f"gamma={best['load_gamma']:.6g} "
        f"modes={','.join(str(mode) for mode in best['load_modes'])} "
        f"t_echo_pred={best['predicted_echo_time']:.6g} "
        f"t_echo_obs={best['observed_echo_time']:.6g} "
        f"gross={best['gross_load_ratio_to_initial_excess']:.6e} "
        f"net={best['net_external_ratio_to_initial_excess']:.6e} "
        f"Win_pulse={best['prescribed_injected_work']:.6e} "
        f"Wout_load={best['load_extracted_work']:.6e} "
        f"max_echo_WE={best['max_echo_mode_energy_after_pump']:.6e} "
        f"balance={best['max_energy_balance_error']:.6e} "
        f"mass={best['max_mass_drift']:.6e} "
        f"min_f={best['min_f']:.6e}"
    )
    for item in payload["results"]:
        print(
            f"hold={item['hold_time']:.6g} "
            f"pump_A={item['pump_amplitude']:.6g} "
            f"pump_phase={item['pump_phase']:.6g} "
            f"gamma={item['load_gamma']:.6g} "
            f"modes={','.join(str(mode) for mode in item['load_modes'])} "
            f"gross={item['gross_load_ratio_to_initial_excess']:.6e} "
            f"net={item['net_external_ratio_to_initial_excess']:.6e} "
            f"Win_pulse={item['prescribed_injected_work']:.6e} "
            f"Wout_load={item['load_extracted_work']:.6e} "
            f"echo_WE={item['max_echo_mode_energy_after_pump']:.6e} "
            f"balance={item['max_energy_balance_error']:.6e}"
        )


if __name__ == "__main__":
    main()
