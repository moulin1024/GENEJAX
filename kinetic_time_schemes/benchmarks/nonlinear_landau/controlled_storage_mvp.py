"""Echo/readout storage probe for nonlinear 1D1V Vlasov-Poisson.

The run starts from a homogeneous Maxwellian, applies a charging pulse, waits
for phase mixing, then applies a readout pulse.  The external control field is
treated as a port:

    P_into_plasma = - int J(x,t) E_ctrl(x,t) dx

with the sign chosen for the Vlasov convention used by the solver,
``f_t + v f_x - E f_v = 0``.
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
from .frozen_spectrum import (
    Array,
    Grid,
    hermite_multiply_v,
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
    momentum,
    parse_float_list,
    storage_tail_fractions,
    total_energy,
)


@dataclass(frozen=True)
class Pulse:
    start: float
    duration: float
    amplitude: float
    mode: int
    phase: float


@dataclass
class EchoSample:
    time: float
    self_electric_energy: float
    echo_mode_energy: float
    total_energy: float
    port_power_into_plasma: float
    cumulative_work_into_plasma: float
    injected_work: float
    extracted_work: float
    extracted_work_after_readout: float
    mass: float
    momentum: float
    min_f: float
    high_k_fraction: float
    high_v_fraction: float


@dataclass
class EchoResult:
    hold_time: float
    readout_phase: float
    load_phase: float | None
    predicted_echo_time: float | None
    tfinal: float
    injected_work: float
    extracted_work: float
    extracted_work_after_readout: float
    readout_efficiency: float
    max_self_electric_energy_after_readout: float
    max_echo_mode_energy_after_readout: float
    max_energy_balance_error: float
    max_mass_drift: float
    min_f: float
    samples: list[EchoSample]


def parse_phase_list(text: str) -> list[float]:
    values = []
    for item in text.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(float(eval(item, {"__builtins__": {}}, {"pi": math.pi})))
    if not values:
        raise ValueError("expected at least one comma-separated phase")
    return values


def hann_envelope(time: float, start: float, duration: float) -> float:
    if duration <= 0.0:
        return 0.0
    if time < start or time > start + duration:
        return 0.0
    tau = (time - start) / duration
    return math.sin(math.pi * tau) ** 2


def control_field(grid: Grid, time: float, pulses: list[Pulse]) -> Array:
    field = np.zeros(grid.nx, dtype=float)
    theta = grid.k_wave * grid.x
    for pulse in pulses:
        envelope = hann_envelope(time, pulse.start, pulse.duration)
        if envelope == 0.0 or pulse.amplitude == 0.0:
            continue
        field = field + (
            pulse.amplitude
            * envelope
            * np.sin(pulse.mode * theta + pulse.phase)
        )
    return field


def current_density(grid: Grid, f: Array) -> Array:
    if grid.velocity_space == "hermite":
        return hermite_multiply_v(grid, f)[:, 0]
    return grid.dv * np.sum(f * grid.v[None, :], axis=1)


def port_power_into_plasma(grid: Grid, f: Array, ectrl: Array) -> float:
    current = current_density(grid, f)
    return -to_scalar(grid.dx * np.sum(current * ectrl))


def modal_electric_energy(grid: Grid, efield: Array, mode: int) -> float:
    mode = abs(int(mode))
    if mode == 0 or mode > grid.nx // 2:
        return 0.0
    ehat = np.fft.rfft(efield)
    coefficient = ehat[mode]
    if mode == grid.nx // 2 and grid.nx % 2 == 0:
        return 0.5 * grid.dx * to_scalar(np.abs(coefficient) ** 2) / grid.nx
    return grid.dx * to_scalar(np.abs(coefficient) ** 2) / grid.nx


def controlled_rk4_step(grid: Grid,
                        time: float,
                        f: Array,
                        dt: float,
                        pulses: list[Pulse],
                        *,
                        time_integrator: str,
                        streaming: object | None) -> Array:
    def field_at(stage_time: float, stage_f: Array) -> Array:
        self_efield, _charge = poisson_field(grid, stage_f, assume_dealiased=True)
        return self_efield + control_field(grid, stage_time, pulses)

    return time_step_rk4(
        grid,
        time,
        f,
        dt,
        field_at,
        time_integrator=time_integrator,
        streaming=streaming,
    )


def predicted_echo_time(hold_time: float,
                        charge_mode: int,
                        readout_mode: int) -> float | None:
    if readout_mode <= charge_mode:
        return None
    return readout_mode * hold_time / (readout_mode - charge_mode)


def sample_state(grid: Grid,
                 time: float,
                 f: Array,
                 pulses: list[Pulse],
                 echo_mode: int,
                 cumulative_work: float,
                 injected_work: float,
                 extracted_work: float,
                 extracted_after_readout: float) -> EchoSample:
    self_efield, _charge = poisson_field(grid, f)
    ectrl = control_field(grid, time, pulses)
    high_k, high_v = storage_tail_fractions(grid, f)
    return EchoSample(
        time=float(time),
        self_electric_energy=electric_energy(grid, self_efield),
        echo_mode_energy=modal_electric_energy(grid, self_efield, echo_mode),
        total_energy=total_energy(grid, f, self_efield),
        port_power_into_plasma=port_power_into_plasma(grid, f, ectrl),
        cumulative_work_into_plasma=float(cumulative_work),
        injected_work=float(injected_work),
        extracted_work=float(extracted_work),
        extracted_work_after_readout=float(extracted_after_readout),
        mass=mass(grid, f),
        momentum=momentum(grid, f),
        min_f=min_distribution_value(grid, f),
        high_k_fraction=high_k,
        high_v_fraction=high_v,
    )


def integrate_work(dt: float, p0: float, p1: float) -> tuple[float, float, float]:
    work = 0.5 * dt * (p0 + p1)
    if work >= 0.0:
        return work, work, 0.0
    return work, 0.0, -work


def run_case(grid: Grid,
             *,
             hold_time: float,
             readout_phase: float,
             load_phase: float | None,
             args: argparse.Namespace,
             streaming: object | None) -> EchoResult:
    echo_time = predicted_echo_time(
        hold_time,
        args.charge_mode,
        args.readout_mode,
    )
    latest_time = hold_time + args.readout_duration + args.post_window
    if echo_time is not None:
        latest_time = max(latest_time, echo_time + args.echo_window)
    steps = math.ceil(latest_time / args.dt)
    tfinal = steps * args.dt
    readout_start = hold_time
    readout_end = hold_time + args.readout_duration
    echo_mode = abs(args.readout_mode - args.charge_mode)

    pulses = [
        Pulse(
            start=0.0,
            duration=args.charge_duration,
            amplitude=args.charge_amplitude,
            mode=args.charge_mode,
            phase=args.charge_phase,
        ),
        Pulse(
            start=readout_start,
            duration=args.readout_duration,
            amplitude=args.readout_amplitude,
            mode=args.readout_mode,
            phase=readout_phase,
        ),
    ]
    if args.load_amplitude != 0.0 and echo_time is not None:
        phase = 0.0 if load_phase is None else load_phase
        pulses.append(
            Pulse(
                start=max(readout_end, echo_time - 0.5 * args.load_duration),
                duration=args.load_duration,
                amplitude=args.load_amplitude,
                mode=echo_mode,
                phase=phase,
            )
        )

    f = initial_distribution(grid, args.initial_alpha)
    self_efield, _charge = poisson_field(grid, f)
    initial_energy = total_energy(grid, f, self_efield)
    initial_mass = mass(grid, f)
    cumulative_work = 0.0
    injected_work = 0.0
    extracted_work = 0.0
    extracted_after_readout = 0.0
    samples: list[EchoSample] = []

    time = 0.0
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            samples.append(
                sample_state(
                    grid,
                    time,
                    f,
                    pulses,
                    echo_mode,
                    cumulative_work,
                    injected_work,
                    extracted_work,
                    extracted_after_readout,
                )
            )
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
            time_integrator=args.time_integrator,
            streaming=streaming,
        )
        next_time = time + args.dt
        ectrl1 = control_field(grid, next_time, pulses)
        power1 = port_power_into_plasma(grid, next_f, ectrl1)
        work, positive_work, negative_work = integrate_work(
            args.dt,
            power0,
            power1,
        )
        cumulative_work += work
        injected_work += positive_work
        extracted_work += negative_work
        if next_time >= readout_start:
            extracted_after_readout += negative_work
        f = next_f
        time = next_time

    after_readout = [
        item for item in samples
        if item.time >= readout_end - 1.0e-12
    ]
    if not after_readout:
        after_readout = samples[-1:]
    max_balance_error = max(
        abs((item.total_energy - initial_energy)
            - item.cumulative_work_into_plasma)
        for item in samples
    )
    max_mass_drift = max(abs(item.mass - initial_mass) for item in samples)
    efficiency = (
        0.0 if injected_work <= 0.0
        else extracted_after_readout / injected_work
    )
    return EchoResult(
        hold_time=float(hold_time),
        readout_phase=float(readout_phase),
        load_phase=None if load_phase is None else float(load_phase),
        predicted_echo_time=None if echo_time is None else float(echo_time),
        tfinal=float(tfinal),
        injected_work=float(injected_work),
        extracted_work=float(extracted_work),
        extracted_work_after_readout=float(extracted_after_readout),
        readout_efficiency=float(efficiency),
        max_self_electric_energy_after_readout=float(
            max(item.self_electric_energy for item in after_readout)
        ),
        max_echo_mode_energy_after_readout=float(
            max(item.echo_mode_energy for item in after_readout)
        ),
        max_energy_balance_error=float(max_balance_error),
        max_mass_drift=float(max_mass_drift),
        min_f=float(min(item.min_f for item in samples)),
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
        items = [item for item in results if item["hold_time"] == hold]
        phases = [
            item["readout_phase"]
            if item.get("load_phase") is None
            else item["load_phase"]
            for item in items
        ]
        efficiencies = [item["readout_efficiency"] for item in items]
        axes[0].plot(phases, efficiencies, marker="o", label=f"T={hold:g}")
    axes[0].set_title("Readout efficiency")
    phase_label = "readout phase"
    if any(item.get("load_phase") is not None for item in results):
        phase_label = "load phase"
    axes[0].set_xlabel(phase_label)
    axes[0].set_ylabel("extracted work after readout / injected work")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    best = max(results, key=lambda item: item["readout_efficiency"])
    samples = best["samples"]
    times = [item["time"] for item in samples]
    axes[1].semilogy(
        times,
        onp.maximum([item["self_electric_energy"] for item in samples], 1.0e-300),
        label="total self W_E",
    )
    axes[1].semilogy(
        times,
        onp.maximum([item["echo_mode_energy"] for item in samples], 1.0e-300),
        label="echo mode W_E",
    )
    axes[1].axvline(best["hold_time"], color="black", lw=0.8, ls="--")
    if best["predicted_echo_time"] is not None:
        axes[1].axvline(best["predicted_echo_time"], color="tab:red", lw=0.8, ls=":")
    axes[1].set_title(
        f"Best trace: T={best['hold_time']:g}, "
        f"phase={(best['load_phase'] if best.get('load_phase') is not None else best['readout_phase']):.3g}"
    )
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("electric energy")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_experiment(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(
        args.nx,
        args.nv,
        args.k_wave,
        args.vmax,
        args.velocity_space,
    )
    streaming = None
    if args.time_integrator == "integrating-factor":
        streaming = make_streaming_factor(
            grid,
            operator_cache_max_bytes=int(
                max(args.streaming_operator_cache_mb, 0.0) * 1024 * 1024
            ),
        )
    hold_times = parse_float_list(args.hold_times)
    phases = parse_phase_list(args.readout_phases)
    load_phases = [None]
    if args.load_amplitude != 0.0:
        load_phases = [
            float(value)
            for value in parse_phase_list(args.load_phases)
        ]
    results = [
        run_case(
            grid,
            hold_time=hold_time,
            readout_phase=phase,
            load_phase=load_phase,
            args=args,
            streaming=streaming,
        )
        for hold_time in hold_times
        for phase in phases
        for load_phase in load_phases
    ]
    return {
        "config": {
            "nx": args.nx,
            "nv": args.nv,
            "k_wave": args.k_wave,
            "vmax": args.vmax,
            "velocity_space": args.velocity_space,
            "time_integrator": args.time_integrator,
            "streaming_operator_cache_mb": args.streaming_operator_cache_mb,
            "streaming_operator_cache_used_mb": (
                None if streaming is None
                else streaming.operator_cache_bytes / (1024 * 1024)
            ),
            "dt": args.dt,
            "initial_alpha": args.initial_alpha,
            "charge_amplitude": args.charge_amplitude,
            "charge_mode": args.charge_mode,
            "charge_phase": args.charge_phase,
            "charge_duration": args.charge_duration,
            "readout_amplitude": args.readout_amplitude,
            "readout_mode": args.readout_mode,
            "readout_duration": args.readout_duration,
            "load_amplitude": args.load_amplitude,
            "load_duration": args.load_duration,
            "load_phases": load_phases,
            "hold_times": hold_times,
            "readout_phases": phases,
            "post_window": args.post_window,
            "echo_window": args.echo_window,
            "record_every": args.record_every,
            "power_sign": "P_into_plasma = -int J E_ctrl dx",
        },
        "results": [
            {
                **asdict(result),
                "samples": [asdict(item) for item in result.samples],
            }
            for result in results
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--nv", type=int, default=64)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--velocity-space",
                        choices=("hermite", "fourier"),
                        default="hermite")
    parser.add_argument("--time-integrator",
                        choices=("explicit", "integrating-factor"),
                        default="integrating-factor")
    parser.add_argument("--streaming-operator-cache-mb",
                        type=float,
                        default=64.0)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--initial-alpha", type=float, default=0.0)
    parser.add_argument("--charge-amplitude", type=float, default=0.02)
    parser.add_argument("--charge-mode", type=int, default=1)
    parser.add_argument("--charge-phase", type=float, default=0.0)
    parser.add_argument("--charge-duration", type=float, default=0.5)
    parser.add_argument("--readout-amplitude", type=float, default=0.02)
    parser.add_argument("--readout-mode", type=int, default=2)
    parser.add_argument("--readout-duration", type=float, default=0.5)
    parser.add_argument("--load-amplitude", type=float, default=0.0)
    parser.add_argument("--load-duration", type=float, default=0.5)
    parser.add_argument("--load-phases", default="0,0.25*pi,0.5*pi,0.75*pi,pi,1.25*pi,1.5*pi,1.75*pi")
    parser.add_argument("--hold-times", default="2.0,4.0")
    parser.add_argument("--readout-phases", default="0,0.5*pi,pi,1.5*pi")
    parser.add_argument("--post-window", type=float, default=2.0)
    parser.add_argument("--echo-window", type=float, default=0.75)
    parser.add_argument("--record-every", type=int, default=2)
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
        "nonlinear_landau_controlled_storage_mvp.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")

    best = max(payload["results"], key=lambda item: item["readout_efficiency"])
    print(
        f"best hold={best['hold_time']:.6g} "
        f"phase={best['readout_phase']:.6g} "
        f"load_phase={best['load_phase']} "
        f"eta={best['readout_efficiency']:.6e} "
        f"Win={best['injected_work']:.6e} "
        f"Wout_readout={best['extracted_work_after_readout']:.6e} "
        f"max_echo_WE={best['max_echo_mode_energy_after_readout']:.6e} "
        f"balance={best['max_energy_balance_error']:.6e} "
        f"mass={best['max_mass_drift']:.6e} "
        f"min_f={best['min_f']:.6e}"
    )
    for item in payload["results"]:
        print(
            f"hold={item['hold_time']:.6g} "
            f"phase={item['readout_phase']:.6g} "
            f"load_phase={item['load_phase']} "
            f"eta={item['readout_efficiency']:.6e} "
            f"Win={item['injected_work']:.6e} "
            f"Wout_readout={item['extracted_work_after_readout']:.6e} "
            f"balance={item['max_energy_balance_error']:.6e}"
        )


if __name__ == "__main__":
    main()
