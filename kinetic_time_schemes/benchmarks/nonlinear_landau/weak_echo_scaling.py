"""Weakly nonlinear plasma-echo scaling probe.

This benchmark uses the nonlinear Hermite Vlasov-Poisson solver with two
small external pulses.  It measures the self-consistent electric-field energy
in the echo mode ``k_echo = k2 - k1`` near the classical echo time

    t_echo = (k2 * t2 - k1 * t1) / (k2 - k1),

where ``t1`` and ``t2`` are pulse-center times.  The default modes are k1=1
and k2=3 so the echo mode k=2 is not directly driven by either pulse.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as onp

from ...array_backend import set_backend
from .controlled_storage_mvp import (
    Pulse,
    controlled_rk4_step,
    control_field,
    modal_electric_energy,
    port_power_into_plasma,
)
from .frozen_spectrum import (
    make_grid,
    make_streaming_factor,
    initial_distribution,
)
from .storage_mvp import (
    mass,
    min_distribution_value,
    parse_float_list,
    poisson_field,
    storage_tail_fractions,
    total_energy,
)


@dataclass
class EchoScalingRecord:
    charge_amplitude: float
    readout_amplitude: float
    hold_time: float
    echo_mode: int
    predicted_echo_time: float
    observed_echo_time: float
    max_echo_energy: float
    baseline_echo_energy: float
    excess_echo_energy: float
    echo_field_amplitude: float
    excess_echo_field_amplitude: float
    amplitude_product: float
    amplitude_ratio: float
    excess_amplitude_ratio: float
    max_energy_balance_error: float
    max_mass_drift: float
    min_f: float
    high_v_fraction_at_echo: float


def parse_phase(text: str) -> float:
    return float(eval(text, {"__builtins__": {}}, {"pi": math.pi}))


def echo_time_from_centers(charge_mode: int,
                           readout_mode: int,
                           charge_center: float,
                           readout_center: float) -> float:
    echo_mode = readout_mode - charge_mode
    if echo_mode <= 0:
        raise ValueError("readout-mode must be larger than charge-mode")
    return (
        readout_mode * readout_center
        - charge_mode * charge_center
    ) / echo_mode


def run_case(args: argparse.Namespace,
             *,
             charge_amplitude: float,
             readout_amplitude: float,
             hold_time: float) -> EchoScalingRecord:
    grid = make_grid(
        args.nx,
        args.nv,
        args.k_wave,
        args.vmax,
        "hermite",
    )
    streaming = make_streaming_factor(
        grid,
        operator_cache_max_bytes=int(
            max(args.streaming_operator_cache_mb, 0.0) * 1024 * 1024
        ),
    )
    charge_center = 0.5 * args.charge_duration
    readout_center = hold_time + 0.5 * args.readout_duration
    predicted_echo_time = echo_time_from_centers(
        args.charge_mode,
        args.readout_mode,
        charge_center,
        readout_center,
    )
    echo_mode = args.readout_mode - args.charge_mode
    tfinal = max(
        hold_time + args.readout_duration + args.post_window,
        predicted_echo_time + args.echo_window,
    )
    steps = math.ceil(tfinal / args.dt)
    tfinal = steps * args.dt
    pulses = [
        Pulse(
            start=0.0,
            duration=args.charge_duration,
            amplitude=charge_amplitude,
            mode=args.charge_mode,
            phase=args.charge_phase,
        ),
        Pulse(
            start=hold_time,
            duration=args.readout_duration,
            amplitude=readout_amplitude,
            mode=args.readout_mode,
            phase=args.readout_phase,
        ),
    ]

    f = initial_distribution(grid, 0.0)
    initial_e, _ = poisson_field(grid, f)
    initial_energy = total_energy(grid, f, initial_e)
    initial_mass = mass(grid, f)
    cumulative_work = 0.0
    max_balance_error = 0.0
    max_mass_drift = 0.0
    min_f = math.inf
    max_echo_energy = 0.0
    observed_echo_time = predicted_echo_time
    baseline_echo_energy = 0.0
    high_v_at_echo = 0.0

    readout_end = hold_time + args.readout_duration
    echo_start = max(readout_end, predicted_echo_time - args.echo_window)
    echo_end = predicted_echo_time + args.echo_window
    baseline_start = max(0.0, hold_time - args.baseline_window)
    baseline_end = hold_time

    time = 0.0
    for step in range(steps + 1):
        self_e, _charge = poisson_field(grid, f)
        echo_energy = modal_electric_energy(grid, self_e, echo_mode)
        if baseline_start <= time <= baseline_end:
            baseline_echo_energy = max(baseline_echo_energy, echo_energy)
        if echo_start <= time <= echo_end and echo_energy > max_echo_energy:
            max_echo_energy = echo_energy
            observed_echo_time = time
            _high_k, high_v_at_echo = storage_tail_fractions(grid, f)
        current_energy = total_energy(grid, f, self_e)
        max_balance_error = max(
            max_balance_error,
            abs((current_energy - initial_energy) - cumulative_work),
        )
        max_mass_drift = max(max_mass_drift, abs(mass(grid, f) - initial_mass))
        min_f = min(min_f, min_distribution_value(grid, f))
        if step == steps:
            break

        ectrl0 = control_field(grid, time, pulses)
        power0 = port_power_into_plasma(grid, f, ectrl0)
        next_f = controlled_rk4_step(
            grid,
            time,
            f,
            args.dt,
            pulses,
            time_integrator="integrating-factor",
            streaming=streaming,
        )
        next_time = time + args.dt
        ectrl1 = control_field(grid, next_time, pulses)
        power1 = port_power_into_plasma(grid, next_f, ectrl1)
        cumulative_work += 0.5 * args.dt * (power0 + power1)
        f = next_f
        time = next_time

    excess_echo_energy = max(max_echo_energy - baseline_echo_energy, 0.0)
    amplitude_product = abs(charge_amplitude * readout_amplitude)
    echo_field_amplitude = math.sqrt(max(max_echo_energy, 0.0))
    excess_echo_field_amplitude = math.sqrt(excess_echo_energy)
    if amplitude_product <= 0.0:
        amplitude_ratio = 0.0
        excess_amplitude_ratio = 0.0
    else:
        amplitude_ratio = echo_field_amplitude / amplitude_product
        excess_amplitude_ratio = excess_echo_field_amplitude / amplitude_product
    return EchoScalingRecord(
        charge_amplitude=float(charge_amplitude),
        readout_amplitude=float(readout_amplitude),
        hold_time=float(hold_time),
        echo_mode=int(echo_mode),
        predicted_echo_time=float(predicted_echo_time),
        observed_echo_time=float(observed_echo_time),
        max_echo_energy=float(max_echo_energy),
        baseline_echo_energy=float(baseline_echo_energy),
        excess_echo_energy=float(excess_echo_energy),
        echo_field_amplitude=float(echo_field_amplitude),
        excess_echo_field_amplitude=float(excess_echo_field_amplitude),
        amplitude_product=float(amplitude_product),
        amplitude_ratio=float(amplitude_ratio),
        excess_amplitude_ratio=float(excess_amplitude_ratio),
        max_energy_balance_error=float(max_balance_error),
        max_mass_drift=float(max_mass_drift),
        min_f=float(min_f),
        high_v_fraction_at_echo=float(high_v_at_echo),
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

    records = payload["records"]
    products = onp.asarray([item["amplitude_product"] for item in records])
    amplitudes = onp.asarray([
        item["excess_echo_field_amplitude"] for item in records
    ])
    ratios = onp.asarray([item["excess_amplitude_ratio"] for item in records])
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.3), constrained_layout=True)
    axes[0].loglog(products, onp.maximum(amplitudes, 1.0e-300), "o")
    if products.size:
        order = onp.argsort(products)
        reference = amplitudes[order[0]] / max(products[order[0]], 1.0e-300)
        axes[0].loglog(
            products[order],
            reference * products[order],
            "--",
            label="linear in A1 A2",
        )
    axes[0].set_title("Echo amplitude scaling")
    axes[0].set_xlabel("|A1 A2|")
    axes[0].set_ylabel("sqrt(excess echo energy)")
    axes[0].grid(alpha=0.25, which="both")
    axes[0].legend()

    axes[1].semilogx(products, ratios, "o")
    axes[1].set_title("Normalized echo amplitude")
    axes[1].set_xlabel("|A1 A2|")
    axes[1].set_ylabel("sqrt(excess energy) / |A1 A2|")
    axes[1].grid(alpha=0.25, which="both")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_experiment(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    charge_amplitudes = parse_float_list(args.charge_amplitudes)
    readout_amplitudes = parse_float_list(args.readout_amplitudes)
    hold_times = parse_float_list(args.hold_times)
    args.charge_phase = parse_phase(args.charge_phase)
    args.readout_phase = parse_phase(args.readout_phase)
    records = [
        run_case(
            args,
            charge_amplitude=charge_amplitude,
            readout_amplitude=readout_amplitude,
            hold_time=hold_time,
        )
        for hold_time in hold_times
        for charge_amplitude in charge_amplitudes
        for readout_amplitude in readout_amplitudes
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
            "dt": args.dt,
            "charge_mode": args.charge_mode,
            "readout_mode": args.readout_mode,
            "echo_mode": args.readout_mode - args.charge_mode,
            "charge_duration": args.charge_duration,
            "readout_duration": args.readout_duration,
            "charge_phase": args.charge_phase,
            "readout_phase": args.readout_phase,
            "hold_times": hold_times,
            "charge_amplitudes": charge_amplitudes,
            "readout_amplitudes": readout_amplitudes,
            "echo_window": args.echo_window,
            "baseline_window": args.baseline_window,
        },
        "records": [asdict(record) for record in records],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=48)
    parser.add_argument("--nv", type=int, default=96)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--streaming-operator-cache-mb", type=float, default=64.0)
    parser.add_argument("--charge-mode", type=int, default=1)
    parser.add_argument("--readout-mode", type=int, default=3)
    parser.add_argument("--charge-duration", type=float, default=0.5)
    parser.add_argument("--readout-duration", type=float, default=0.5)
    parser.add_argument("--charge-phase", default="0")
    parser.add_argument("--readout-phase", default="0")
    parser.add_argument("--hold-times", default="2.0")
    parser.add_argument("--charge-amplitudes", default="0.005,0.01,0.02")
    parser.add_argument("--readout-amplitudes", default="0.005,0.01,0.02")
    parser.add_argument("--post-window", type=float, default=2.0)
    parser.add_argument("--echo-window", type=float, default=0.5)
    parser.add_argument("--baseline-window", type=float, default=0.5)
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
        "nonlinear_landau_weak_echo_scaling.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")

    best = max(payload["records"], key=lambda item: item["excess_echo_energy"])
    print(
        f"best A1={best['charge_amplitude']:.6g} "
        f"A2={best['readout_amplitude']:.6g} "
        f"T={best['hold_time']:.6g} "
        f"t_echo_pred={best['predicted_echo_time']:.6g} "
        f"t_echo_obs={best['observed_echo_time']:.6g} "
        f"excess_WE={best['excess_echo_energy']:.6e} "
        f"amp_ratio={best['excess_amplitude_ratio']:.6e} "
        f"balance={best['max_energy_balance_error']:.6e} "
        f"mass={best['max_mass_drift']:.6e} "
        f"min_f={best['min_f']:.6e}"
    )
    for item in payload["records"]:
        print(
            f"A1={item['charge_amplitude']:.6g} "
            f"A2={item['readout_amplitude']:.6g} "
            f"T={item['hold_time']:.6g} "
            f"t_pred={item['predicted_echo_time']:.6g} "
            f"t_obs={item['observed_echo_time']:.6g} "
            f"excess_WE={item['excess_echo_energy']:.6e} "
            f"amp_ratio={item['excess_amplitude_ratio']:.6e} "
            f"balance={item['max_energy_balance_error']:.6e}"
        )


if __name__ == "__main__":
    main()
