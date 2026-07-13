"""Minimal plasma-storage probe for nonlinear 1D1V Vlasov-Poisson.

The experiment treats the initial Landau density modulation as a charging
operation.  It then asks how much of the injected free energy naturally returns
to the ordered electric-field channel after a hold time.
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
    full_rk4_step,
    hermite_multiply_v,
    hermite_multiply_v2_moment,
    initial_distribution,
    make_grid,
    make_streaming_factor,
    poisson_field,
    reconstruct_hermite_distribution,
)


@dataclass
class TimeSample:
    time: float
    electric_energy: float
    total_energy: float
    mass: float
    momentum: float
    min_f: float
    high_k_fraction: float
    high_v_fraction: float


@dataclass
class HoldMetric:
    hold_time: float
    window_end: float
    electric_energy_at_hold: float
    max_electric_energy_in_window: float
    passive_recovery_ratio_to_injected: float
    passive_recovery_ratio_to_initial_electric: float
    high_v_fraction_at_hold: float


@dataclass
class AlphaResult:
    alpha: float
    injected_free_energy: float
    initial_electric_energy: float
    initial_total_energy: float
    thermal_baseline_energy: float
    max_total_energy_drift: float
    max_mass_drift: float
    min_f: float
    hold_metrics: list[HoldMetric]
    samples: list[TimeSample]


def parse_float_list(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("expected at least one comma-separated float")
    return values


def electric_energy(grid: Grid, efield: Array) -> float:
    return 0.5 * grid.dx * to_scalar(np.sum(efield * efield))


def mass(grid: Grid, f: Array) -> float:
    if grid.velocity_space == "hermite":
        return to_scalar(grid.dx * np.sum(f[:, 0]))
    return to_scalar(grid.dx * grid.dv * np.sum(f))


def momentum(grid: Grid, f: Array) -> float:
    if grid.velocity_space == "hermite":
        moment = hermite_multiply_v(grid, f)[:, 0]
        return to_scalar(grid.dx * np.sum(moment))
    return to_scalar(grid.dx * grid.dv * np.sum(f * grid.v[None, :]))


def total_energy(grid: Grid, f: Array, efield: Array) -> float:
    if grid.velocity_space == "hermite":
        kinetic = 0.5 * grid.dx * to_scalar(
            np.sum(hermite_multiply_v2_moment(grid, f))
        )
    else:
        kinetic = 0.5 * grid.dx * grid.dv * to_scalar(
            np.sum(f * grid.v[None, :] ** 2)
        )
    return kinetic + electric_energy(grid, efield)


def storage_tail_fractions(grid: Grid, f: Array) -> tuple[float, float]:
    fhat_x = np.fft.fft(f, axis=0)
    x_energy = np.abs(fhat_x) ** 2
    total_x = to_scalar(np.sum(x_energy))
    high_k = np.abs(grid.kx) >= (2.0 / 3.0) * to_scalar(np.max(np.abs(grid.kx)))
    high_k_fraction = 0.0 if total_x == 0.0 else to_scalar(
        np.sum(x_energy[high_k, :]) / total_x
    )

    if grid.velocity_space == "hermite":
        mode_energy = np.sum(f * f, axis=0)
        total_v = to_scalar(np.sum(mode_energy))
        cutoff = math.floor((2.0 / 3.0) * max(grid.nv - 1, 1))
        high_v_fraction = 0.0 if total_v == 0.0 else to_scalar(
            np.sum(mode_energy[cutoff:]) / total_v
        )
        return high_k_fraction, high_v_fraction

    fhat_v = np.fft.fft(f, axis=1)
    v_energy = np.abs(fhat_v) ** 2
    total_v = to_scalar(np.sum(v_energy))
    high_v = np.abs(grid.kv) >= (2.0 / 3.0) * to_scalar(np.max(np.abs(grid.kv)))
    high_v_fraction = 0.0 if total_v == 0.0 else to_scalar(
        np.sum(v_energy[:, high_v]) / total_v
    )
    return high_k_fraction, high_v_fraction


def min_distribution_value(grid: Grid, f: Array) -> float:
    if grid.velocity_space != "hermite":
        return to_scalar(np.min(f))
    _velocity, reconstructed = reconstruct_hermite_distribution(grid, f)
    return to_scalar(np.min(reconstructed))


def sample_state(grid: Grid, time: float, f: Array) -> TimeSample:
    efield, _charge = poisson_field(grid, f)
    high_k, high_v = storage_tail_fractions(grid, f)
    return TimeSample(
        time=float(time),
        electric_energy=electric_energy(grid, efield),
        total_energy=total_energy(grid, f, efield),
        mass=mass(grid, f),
        momentum=momentum(grid, f),
        min_f=min_distribution_value(grid, f),
        high_k_fraction=high_k,
        high_v_fraction=high_v,
    )


def nearest_sample(samples: list[TimeSample], target_time: float) -> TimeSample:
    return min(samples, key=lambda item: abs(item.time - target_time))


def max_electric_in_window(samples: list[TimeSample],
                           start_time: float,
                           end_time: float) -> float:
    values = [
        item.electric_energy
        for item in samples
        if start_time - 1.0e-12 <= item.time <= end_time + 1.0e-12
    ]
    if not values:
        raise ValueError(
            f"no samples in recovery window [{start_time}, {end_time}]"
        )
    return max(values)


def run_alpha(grid: Grid,
              *,
              alpha: float,
              dt: float,
              tfinal: float,
              record_every: int,
              hold_times: list[float],
              recovery_window: float,
              thermal_baseline_energy: float,
              time_integrator: str,
              streaming: object | None) -> AlphaResult:
    steps = round(tfinal / dt)
    if abs(steps * dt - tfinal) > 1.0e-12:
        raise ValueError("tfinal must be an integer multiple of dt")

    hold_steps = {round(time / dt) for time in hold_times}
    window_end_steps = {
        round((time + recovery_window) / dt)
        for time in hold_times
    }

    f = initial_distribution(grid, alpha)
    samples: list[TimeSample] = []
    time = 0.0
    for step in range(steps + 1):
        if (
            step % record_every == 0
            or step in hold_steps
            or step in window_end_steps
            or step == steps
        ):
            samples.append(sample_state(grid, time, f))
        if step == steps:
            break
        f = full_rk4_step(
            grid,
            time,
            f,
            dt,
            time_integrator=time_integrator,
            streaming=streaming,
        )
        time += dt

    initial = samples[0]
    injected = initial.total_energy - thermal_baseline_energy
    if injected <= 0.0:
        injected = initial.electric_energy
    injected = max(injected, 1.0e-300)
    initial_electric = max(initial.electric_energy, 1.0e-300)

    hold_metrics = []
    for hold_time in hold_times:
        window_end = hold_time + recovery_window
        hold_sample = nearest_sample(samples, hold_time)
        max_window = max_electric_in_window(samples, hold_time, window_end)
        hold_metrics.append(
            HoldMetric(
                hold_time=float(hold_time),
                window_end=float(window_end),
                electric_energy_at_hold=hold_sample.electric_energy,
                max_electric_energy_in_window=max_window,
                passive_recovery_ratio_to_injected=max_window / injected,
                passive_recovery_ratio_to_initial_electric=(
                    max_window / initial_electric
                ),
                high_v_fraction_at_hold=hold_sample.high_v_fraction,
            )
        )

    return AlphaResult(
        alpha=float(alpha),
        injected_free_energy=float(injected),
        initial_electric_energy=float(initial.electric_energy),
        initial_total_energy=float(initial.total_energy),
        thermal_baseline_energy=float(thermal_baseline_energy),
        max_total_energy_drift=float(
            max(abs(item.total_energy - initial.total_energy)
                for item in samples)
        ),
        max_mass_drift=float(max(abs(item.mass - initial.mass) for item in samples)),
        min_f=float(min(item.min_f for item in samples)),
        hold_metrics=hold_metrics,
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
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), constrained_layout=True)

    for result in results:
        alpha = result["alpha"]
        holds = [item["hold_time"] for item in result["hold_metrics"]]
        recovery = [
            item["passive_recovery_ratio_to_injected"]
            for item in result["hold_metrics"]
        ]
        axes[0].semilogy(holds, onp.maximum(recovery, 1.0e-300),
                         marker="o", label=f"alpha={alpha:g}")

    axes[0].set_title("Passive electric-channel recovery")
    axes[0].set_xlabel("hold time")
    axes[0].set_ylabel("max window W_E / injected free energy")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    for result in results:
        alpha = result["alpha"]
        samples = result["samples"]
        times = [item["time"] for item in samples]
        electric = [item["electric_energy"] for item in samples]
        axes[1].semilogy(times, onp.maximum(electric, 1.0e-300),
                         label=f"alpha={alpha:g}")

    axes[1].set_title("Electric energy history")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("W_E")
    axes[1].grid(alpha=0.25)
    axes[1].legend()

    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_experiment(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)

    alphas = parse_float_list(args.alphas)
    hold_times = parse_float_list(args.hold_times)
    if args.recovery_window <= 0.0:
        raise ValueError("recovery-window must be positive")
    tfinal = max(hold_times) + args.recovery_window
    steps = round(tfinal / args.dt)
    tfinal = steps * args.dt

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
    thermal_f = initial_distribution(grid, 0.0)
    thermal_e, _thermal_charge = poisson_field(grid, thermal_f)
    thermal_baseline_energy = total_energy(grid, thermal_f, thermal_e)

    results = [
        run_alpha(
            grid,
            alpha=alpha,
            dt=args.dt,
            tfinal=tfinal,
            record_every=args.record_every,
            hold_times=hold_times,
            recovery_window=args.recovery_window,
            thermal_baseline_energy=thermal_baseline_energy,
            time_integrator=args.time_integrator,
            streaming=streaming,
        )
        for alpha in alphas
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
            "alphas": alphas,
            "hold_times": hold_times,
            "recovery_window": args.recovery_window,
            "dt": args.dt,
            "tfinal": tfinal,
            "record_every": args.record_every,
        },
        "interpretation": {
            "injected_free_energy": "H(alpha) - H(alpha=0), falling back to W_E(0) if non-positive",
            "passive_recovery_ratio_to_injected": "max_{t in [T_hold,T_hold+window]} W_E(t) / injected_free_energy",
        },
        "results": [
            {
                **asdict(result),
                "hold_metrics": [asdict(item) for item in result.hold_metrics],
                "samples": [asdict(item) for item in result.samples],
            }
            for result in results
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=32)
    parser.add_argument("--nv", type=int, default=48)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--velocity-space",
                        choices=("hermite", "fourier"),
                        default="hermite")
    parser.add_argument("--time-integrator",
                        choices=("explicit", "integrating-factor"),
                        default="explicit")
    parser.add_argument("--streaming-operator-cache-mb",
                        type=float,
                        default=0.0)
    parser.add_argument("--alphas", default="0.01,0.05,0.1,0.3")
    parser.add_argument("--hold-times", default="2.0,4.0,6.0,8.0")
    parser.add_argument("--recovery-window", type=float, default=2.0)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--record-every", type=int, default=1)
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
        "nonlinear_landau_storage_mvp.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")

    for result in payload["results"]:
        best = max(
            result["hold_metrics"],
            key=lambda item: item["passive_recovery_ratio_to_injected"],
        )
        print(
            f"alpha={result['alpha']:.6g} "
            f"injected={result['injected_free_energy']:.6e} "
            f"W_E0={result['initial_electric_energy']:.6e} "
            f"best_passive_ratio={best['passive_recovery_ratio_to_injected']:.6e} "
            f"at_hold={best['hold_time']:.6g} "
            f"max_dH={result['max_total_energy_drift']:.6e} "
            f"max_dM={result['max_mass_drift']:.6e} "
            f"min_f={result['min_f']:.6e}"
        )


if __name__ == "__main__":
    main()
