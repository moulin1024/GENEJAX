"""Controlled single-mode storage probe for linearized Landau damping.

For one spatial Fourier mode, the linearized Vlasov-Poisson equation around a
normalized Maxwellian is

    h_t = -i k v h - (E_self + E_ctrl) F0'(v),
    E_self = -i/k int h dv.

This script applies a prescribed charging field, waits, then connects a
matched linear load

    E_load = - gamma J_k,       J_k = int v h dv,

inside a finite time window.  With the sign convention above, the external
port power into the plasma is

    P_in = L/2 Re(E_ctrl conj(J_k)).

Thus the matched load has P_in <= 0 and extracts energy from the phase-mixed
linear perturbation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as np

from .stability import maxwellian, maxwellian_prime, velocity_grid


Array = np.ndarray


@dataclass
class LinearSample:
    time: float
    field_energy: float
    free_energy: float
    charge_abs: float
    current_abs: float
    prescribed_power_in: float
    load_power_in: float
    total_power_in: float
    cumulative_prescribed_work: float
    cumulative_load_work: float
    injected_work: float
    extracted_work: float
    energy_balance_error: float


@dataclass
class LinearResult:
    hold_time: float
    load_gamma: float
    injected_work: float
    extracted_work: float
    efficiency: float
    final_free_energy: float
    max_energy_balance_error: float
    max_field_energy_after_hold: float
    samples: list[LinearSample]


def parse_float_list(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("expected at least one comma-separated value")
    return values


def hermite_velocity_matrix(nv: int) -> Array:
    matrix = np.zeros((nv, nv), dtype=complex)
    if nv > 1:
        modes = np.arange(1, nv, dtype=float)
        indices = np.arange(nv - 1)
        coupling = np.sqrt(modes)
        matrix[indices, indices + 1] = coupling
        matrix[indices + 1, indices] = coupling
    return matrix


def hann_envelope(time: float, start: float, duration: float) -> float:
    if duration <= 0.0:
        return 0.0
    if time < start or time > start + duration:
        return 0.0
    tau = (time - start) / duration
    return math.sin(math.pi * tau) ** 2


def prescribed_field(time: float,
                     *,
                     amplitude: float,
                     phase: float,
                     duration: float) -> complex:
    envelope = hann_envelope(time, 0.0, duration)
    return amplitude * envelope * complex(math.cos(phase), math.sin(phase))


def charge(weights: Array, h: Array) -> complex:
    return complex(weights @ h)


def hermite_charge(h: Array) -> complex:
    return complex(h[0])


def current(v: Array, weights: Array, h: Array) -> complex:
    return complex(weights @ (v * h))


def hermite_current(h: Array) -> complex:
    if h.shape[0] < 2:
        return 0.0j
    return complex(h[1])


def self_field(k: float, weights: Array, h: Array) -> complex:
    return -1j * charge(weights, h) / k


def hermite_self_field(k: float, h: Array) -> complex:
    return -1j * hermite_charge(h) / k


def field_energy(k: float, weights: Array, h: Array) -> float:
    length = 2.0 * math.pi / abs(k)
    efield = self_field(k, weights, h)
    return 0.25 * length * float(abs(efield) ** 2)


def hermite_field_energy(k: float, h: Array) -> float:
    length = 2.0 * math.pi / abs(k)
    efield = hermite_self_field(k, h)
    return 0.25 * length * float(abs(efield) ** 2)


def free_energy(k: float, v: Array, weights: Array, h: Array) -> float:
    length = 2.0 * math.pi / abs(k)
    f0 = maxwellian(v)
    kinetic = float(np.sum(weights * np.abs(h) ** 2 / np.maximum(f0, 1.0e-300)))
    return 0.25 * length * (kinetic + abs(self_field(k, weights, h)) ** 2)


def hermite_free_energy(k: float, h: Array) -> float:
    length = 2.0 * math.pi / abs(k)
    kinetic = float(np.sum(np.abs(h) ** 2))
    return 0.25 * length * (
        kinetic + abs(hermite_self_field(k, h)) ** 2
    )


def port_power(length: float, ectrl: complex, j: complex) -> float:
    return 0.5 * length * float(np.real(ectrl * np.conj(j)))


def rhs(k: float,
        v: Array,
        weights: Array,
        f0_prime: Array,
        h: Array,
        time: float,
        *,
        charge_amplitude: float,
        charge_phase: float,
        charge_duration: float,
        load_start: float,
        load_duration: float,
        load_gamma: float) -> Array:
    e_self = self_field(k, weights, h)
    e_prescribed = prescribed_field(
        time,
        amplitude=charge_amplitude,
        phase=charge_phase,
        duration=charge_duration,
    )
    load_window = hann_envelope(time, load_start, load_duration)
    e_load = -load_gamma * load_window * current(v, weights, h)
    e_total = e_self + e_prescribed + e_load
    return -1j * k * v * h - e_total * f0_prime


def hermite_rhs(k: float,
                velocity_matrix: Array,
                h: Array,
                time: float,
                *,
                charge_amplitude: float,
                charge_phase: float,
                charge_duration: float,
                load_start: float,
                load_duration: float,
                load_gamma: float) -> Array:
    e_self = hermite_self_field(k, h)
    e_prescribed = prescribed_field(
        time,
        amplitude=charge_amplitude,
        phase=charge_phase,
        duration=charge_duration,
    )
    load_window = hann_envelope(time, load_start, load_duration)
    e_load = -load_gamma * load_window * hermite_current(h)
    e_total = e_self + e_prescribed + e_load
    force = np.zeros_like(h)
    if h.shape[0] > 1:
        # F0'(v) is -psi_1 in this normalized Hermite basis, and the
        # linearized force is -E F0'.
        force[1] = e_total
    return -1j * k * (velocity_matrix @ h) + force


def rk4_step(k: float,
             v: Array,
             weights: Array,
             f0_prime: Array,
             h: Array,
             time: float,
             dt: float,
             *,
             charge_amplitude: float,
             charge_phase: float,
             charge_duration: float,
             load_start: float,
             load_duration: float,
             load_gamma: float) -> Array:
    kwargs = {
        "charge_amplitude": charge_amplitude,
        "charge_phase": charge_phase,
        "charge_duration": charge_duration,
        "load_start": load_start,
        "load_duration": load_duration,
        "load_gamma": load_gamma,
    }
    k1 = rhs(k, v, weights, f0_prime, h, time, **kwargs)
    k2 = rhs(k, v, weights, f0_prime, h + 0.5 * dt * k1,
             time + 0.5 * dt, **kwargs)
    k3 = rhs(k, v, weights, f0_prime, h + 0.5 * dt * k2,
             time + 0.5 * dt, **kwargs)
    k4 = rhs(k, v, weights, f0_prime, h + dt * k3, time + dt, **kwargs)
    return h + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def hermite_rk4_step(k: float,
                     velocity_matrix: Array,
                     h: Array,
                     time: float,
                     dt: float,
                     *,
                     charge_amplitude: float,
                     charge_phase: float,
                     charge_duration: float,
                     load_start: float,
                     load_duration: float,
                     load_gamma: float) -> Array:
    kwargs = {
        "charge_amplitude": charge_amplitude,
        "charge_phase": charge_phase,
        "charge_duration": charge_duration,
        "load_start": load_start,
        "load_duration": load_duration,
        "load_gamma": load_gamma,
    }
    k1 = hermite_rhs(k, velocity_matrix, h, time, **kwargs)
    k2 = hermite_rhs(k, velocity_matrix, h + 0.5 * dt * k1,
                     time + 0.5 * dt, **kwargs)
    k3 = hermite_rhs(k, velocity_matrix, h + 0.5 * dt * k2,
                     time + 0.5 * dt, **kwargs)
    k4 = hermite_rhs(k, velocity_matrix, h + dt * k3, time + dt, **kwargs)
    return h + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def powers(k: float,
           v: Array,
           weights: Array,
           h: Array,
           time: float,
           *,
           charge_amplitude: float,
           charge_phase: float,
           charge_duration: float,
           load_start: float,
           load_duration: float,
           load_gamma: float) -> tuple[float, float, float]:
    length = 2.0 * math.pi / abs(k)
    j = current(v, weights, h)
    e_prescribed = prescribed_field(
        time,
        amplitude=charge_amplitude,
        phase=charge_phase,
        duration=charge_duration,
    )
    e_load = (
        -load_gamma
        * hann_envelope(time, load_start, load_duration)
        * j
    )
    p_prescribed = port_power(length, e_prescribed, j)
    p_load = port_power(length, e_load, j)
    return p_prescribed, p_load, p_prescribed + p_load


def hermite_powers(k: float,
                   h: Array,
                   time: float,
                   *,
                   charge_amplitude: float,
                   charge_phase: float,
                   charge_duration: float,
                   load_start: float,
                   load_duration: float,
                   load_gamma: float) -> tuple[float, float, float]:
    length = 2.0 * math.pi / abs(k)
    j = hermite_current(h)
    e_prescribed = prescribed_field(
        time,
        amplitude=charge_amplitude,
        phase=charge_phase,
        duration=charge_duration,
    )
    e_load = (
        -load_gamma
        * hann_envelope(time, load_start, load_duration)
        * j
    )
    p_prescribed = port_power(length, e_prescribed, j)
    p_load = port_power(length, e_load, j)
    return p_prescribed, p_load, p_prescribed + p_load


def integrate_signed_work(dt: float, p0: float, p1: float) -> tuple[float, float]:
    work = 0.5 * dt * (p0 + p1)
    if work >= 0.0:
        return work, 0.0
    return 0.0, -work


def make_sample(k: float,
                v: Array,
                weights: Array,
                h: Array,
                time: float,
                *,
                charge_amplitude: float,
                charge_phase: float,
                charge_duration: float,
                load_start: float,
                load_duration: float,
                load_gamma: float,
                initial_free_energy: float,
                cumulative_prescribed_work: float,
                cumulative_load_work: float,
                injected_work: float,
                extracted_work: float) -> LinearSample:
    p_prescribed, p_load, p_total = powers(
        k,
        v,
        weights,
        h,
        time,
        charge_amplitude=charge_amplitude,
        charge_phase=charge_phase,
        charge_duration=charge_duration,
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
    )
    energy = free_energy(k, v, weights, h)
    total_work = cumulative_prescribed_work + cumulative_load_work
    return LinearSample(
        time=float(time),
        field_energy=field_energy(k, weights, h),
        free_energy=energy,
        charge_abs=float(abs(charge(weights, h))),
        current_abs=float(abs(current(v, weights, h))),
        prescribed_power_in=float(p_prescribed),
        load_power_in=float(p_load),
        total_power_in=float(p_total),
        cumulative_prescribed_work=float(cumulative_prescribed_work),
        cumulative_load_work=float(cumulative_load_work),
        injected_work=float(injected_work),
        extracted_work=float(extracted_work),
        energy_balance_error=float(abs((energy - initial_free_energy) - total_work)),
    )


def make_hermite_sample(k: float,
                        h: Array,
                        time: float,
                        *,
                        charge_amplitude: float,
                        charge_phase: float,
                        charge_duration: float,
                        load_start: float,
                        load_duration: float,
                        load_gamma: float,
                        initial_free_energy: float,
                        cumulative_prescribed_work: float,
                        cumulative_load_work: float,
                        injected_work: float,
                        extracted_work: float) -> LinearSample:
    p_prescribed, p_load, p_total = hermite_powers(
        k,
        h,
        time,
        charge_amplitude=charge_amplitude,
        charge_phase=charge_phase,
        charge_duration=charge_duration,
        load_start=load_start,
        load_duration=load_duration,
        load_gamma=load_gamma,
    )
    energy = hermite_free_energy(k, h)
    total_work = cumulative_prescribed_work + cumulative_load_work
    return LinearSample(
        time=float(time),
        field_energy=hermite_field_energy(k, h),
        free_energy=energy,
        charge_abs=float(abs(hermite_charge(h))),
        current_abs=float(abs(hermite_current(h))),
        prescribed_power_in=float(p_prescribed),
        load_power_in=float(p_load),
        total_power_in=float(p_total),
        cumulative_prescribed_work=float(cumulative_prescribed_work),
        cumulative_load_work=float(cumulative_load_work),
        injected_work=float(injected_work),
        extracted_work=float(extracted_work),
        energy_balance_error=float(abs((energy - initial_free_energy) - total_work)),
    )


def run_case(v: Array,
             weights: Array,
             *,
             hold_time: float,
             load_gamma: float,
             args: argparse.Namespace) -> LinearResult:
    f0_prime = maxwellian_prime(v)
    load_start = hold_time
    tfinal = hold_time + args.load_duration + args.post_window
    steps = math.ceil(tfinal / args.dt)
    tfinal = steps * args.dt
    h = np.zeros_like(v, dtype=complex)
    initial_energy = free_energy(args.k, v, weights, h)
    cumulative_prescribed_work = 0.0
    cumulative_load_work = 0.0
    injected_work = 0.0
    extracted_work = 0.0
    samples: list[LinearSample] = []

    time = 0.0
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            samples.append(
                make_sample(
                    args.k,
                    v,
                    weights,
                    h,
                    time,
                    charge_amplitude=args.charge_amplitude,
                    charge_phase=args.charge_phase,
                    charge_duration=args.charge_duration,
                    load_start=load_start,
                    load_duration=args.load_duration,
                    load_gamma=load_gamma,
                    initial_free_energy=initial_energy,
                    cumulative_prescribed_work=cumulative_prescribed_work,
                    cumulative_load_work=cumulative_load_work,
                    injected_work=injected_work,
                    extracted_work=extracted_work,
                )
            )
        if step == steps:
            break

        p_prescribed0, p_load0, _p_total0 = powers(
            args.k,
            v,
            weights,
            h,
            time,
            charge_amplitude=args.charge_amplitude,
            charge_phase=args.charge_phase,
            charge_duration=args.charge_duration,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        next_h = rk4_step(
            args.k,
            v,
            weights,
            f0_prime,
            h,
            time,
            args.dt,
            charge_amplitude=args.charge_amplitude,
            charge_phase=args.charge_phase,
            charge_duration=args.charge_duration,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        next_time = time + args.dt
        p_prescribed1, p_load1, _p_total1 = powers(
            args.k,
            v,
            weights,
            next_h,
            next_time,
            charge_amplitude=args.charge_amplitude,
            charge_phase=args.charge_phase,
            charge_duration=args.charge_duration,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        prescribed_positive, prescribed_negative = integrate_signed_work(
            args.dt, p_prescribed0, p_prescribed1)
        load_positive, load_negative = integrate_signed_work(
            args.dt, p_load0, p_load1)
        cumulative_prescribed_work += (
            0.5 * args.dt * (p_prescribed0 + p_prescribed1)
        )
        cumulative_load_work += 0.5 * args.dt * (p_load0 + p_load1)
        injected_work += prescribed_positive + load_positive
        extracted_work += prescribed_negative + load_negative
        h = next_h
        time = next_time

    after_hold = [sample for sample in samples if sample.time >= hold_time]
    if not after_hold:
        after_hold = samples[-1:]
    efficiency = 0.0 if injected_work <= 0.0 else extracted_work / injected_work
    return LinearResult(
        hold_time=float(hold_time),
        load_gamma=float(load_gamma),
        injected_work=float(injected_work),
        extracted_work=float(extracted_work),
        efficiency=float(efficiency),
        final_free_energy=float(samples[-1].free_energy),
        max_energy_balance_error=float(
            max(sample.energy_balance_error for sample in samples)
        ),
        max_field_energy_after_hold=float(
            max(sample.field_energy for sample in after_hold)
        ),
        samples=samples,
    )


def run_case_hermite(*,
                     nv: int,
                     hold_time: float,
                     load_gamma: float,
                     args: argparse.Namespace) -> LinearResult:
    velocity_matrix = hermite_velocity_matrix(nv)
    load_start = hold_time
    tfinal = hold_time + args.load_duration + args.post_window
    steps = math.ceil(tfinal / args.dt)
    tfinal = steps * args.dt
    h = np.zeros(nv, dtype=complex)
    initial_energy = hermite_free_energy(args.k, h)
    cumulative_prescribed_work = 0.0
    cumulative_load_work = 0.0
    injected_work = 0.0
    extracted_work = 0.0
    samples: list[LinearSample] = []

    time = 0.0
    for step in range(steps + 1):
        if step % args.record_every == 0 or step == steps:
            samples.append(
                make_hermite_sample(
                    args.k,
                    h,
                    time,
                    charge_amplitude=args.charge_amplitude,
                    charge_phase=args.charge_phase,
                    charge_duration=args.charge_duration,
                    load_start=load_start,
                    load_duration=args.load_duration,
                    load_gamma=load_gamma,
                    initial_free_energy=initial_energy,
                    cumulative_prescribed_work=cumulative_prescribed_work,
                    cumulative_load_work=cumulative_load_work,
                    injected_work=injected_work,
                    extracted_work=extracted_work,
                )
            )
        if step == steps:
            break

        p_prescribed0, p_load0, _p_total0 = hermite_powers(
            args.k,
            h,
            time,
            charge_amplitude=args.charge_amplitude,
            charge_phase=args.charge_phase,
            charge_duration=args.charge_duration,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        next_h = hermite_rk4_step(
            args.k,
            velocity_matrix,
            h,
            time,
            args.dt,
            charge_amplitude=args.charge_amplitude,
            charge_phase=args.charge_phase,
            charge_duration=args.charge_duration,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        next_time = time + args.dt
        p_prescribed1, p_load1, _p_total1 = hermite_powers(
            args.k,
            next_h,
            next_time,
            charge_amplitude=args.charge_amplitude,
            charge_phase=args.charge_phase,
            charge_duration=args.charge_duration,
            load_start=load_start,
            load_duration=args.load_duration,
            load_gamma=load_gamma,
        )
        prescribed_positive, prescribed_negative = integrate_signed_work(
            args.dt, p_prescribed0, p_prescribed1)
        load_positive, load_negative = integrate_signed_work(
            args.dt, p_load0, p_load1)
        cumulative_prescribed_work += (
            0.5 * args.dt * (p_prescribed0 + p_prescribed1)
        )
        cumulative_load_work += 0.5 * args.dt * (p_load0 + p_load1)
        injected_work += prescribed_positive + load_positive
        extracted_work += prescribed_negative + load_negative
        h = next_h
        time = next_time

    after_hold = [sample for sample in samples if sample.time >= hold_time]
    if not after_hold:
        after_hold = samples[-1:]
    efficiency = 0.0 if injected_work <= 0.0 else extracted_work / injected_work
    return LinearResult(
        hold_time=float(hold_time),
        load_gamma=float(load_gamma),
        injected_work=float(injected_work),
        extracted_work=float(extracted_work),
        efficiency=float(efficiency),
        final_free_energy=float(samples[-1].free_energy),
        max_energy_balance_error=float(
            max(sample.energy_balance_error for sample in samples)
        ),
        max_field_energy_after_hold=float(
            max(sample.field_energy for sample in after_hold)
        ),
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
        axes[0].semilogx(
            [item["load_gamma"] for item in items],
            [item["efficiency"] for item in items],
            marker="o",
            label=f"T={hold:g}",
        )
    axes[0].set_title("Matched-load efficiency")
    axes[0].set_xlabel("load gamma")
    axes[0].set_ylabel("extracted work / injected work")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    best = max(results, key=lambda item: item["efficiency"])
    samples = best["samples"]
    axes[1].semilogy(
        [item["time"] for item in samples],
        np.maximum([item["field_energy"] for item in samples], 1.0e-300),
        label="field energy",
    )
    axes[1].semilogy(
        [item["time"] for item in samples],
        np.maximum([item["free_energy"] for item in samples], 1.0e-300),
        label="linear free energy",
    )
    axes[1].axvline(best["hold_time"], color="black", lw=0.8, ls="--")
    axes[1].set_title(
        f"Best trace: T={best['hold_time']:g}, gamma={best['load_gamma']:g}"
    )
    axes[1].set_xlabel("time")
    axes[1].grid(alpha=0.25)
    axes[1].legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_experiment(args: argparse.Namespace) -> dict:
    hold_times = parse_float_list(args.hold_times)
    load_gammas = parse_float_list(args.load_gammas)
    if args.velocity_space == "hermite":
        results = [
            run_case_hermite(
                nv=args.nv,
                hold_time=hold_time,
                load_gamma=load_gamma,
                args=args,
            )
            for hold_time in hold_times
            for load_gamma in load_gammas
        ]
    else:
        v, weights = velocity_grid(args.nv, args.vmax)
        results = [
            run_case(
                v,
                weights,
                hold_time=hold_time,
                load_gamma=load_gamma,
                args=args,
            )
            for hold_time in hold_times
            for load_gamma in load_gammas
        ]
    return {
        "config": {
            "velocity_space": args.velocity_space,
            "nv": args.nv,
            "vmax": args.vmax,
            "k": args.k,
            "dt": args.dt,
            "charge_amplitude": args.charge_amplitude,
            "charge_phase": args.charge_phase,
            "charge_duration": args.charge_duration,
            "hold_times": hold_times,
            "load_gammas": load_gammas,
            "load_duration": args.load_duration,
            "post_window": args.post_window,
            "record_every": args.record_every,
            "port_power": "P_in = L/2 Re(E_ctrl conj(J_k))",
            "matched_load": "E_load = -gamma J_k",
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
    parser.add_argument("--velocity-space",
                        choices=("hermite", "grid"),
                        default="hermite")
    parser.add_argument("--nv", type=int, default=256)
    parser.add_argument("--vmax", type=float, default=8.0)
    parser.add_argument("--k", type=float, default=0.5)
    parser.add_argument("--dt", type=float, default=0.02)
    parser.add_argument("--charge-amplitude", type=float, default=0.02)
    parser.add_argument("--charge-phase", type=float, default=0.0)
    parser.add_argument("--charge-duration", type=float, default=0.5)
    parser.add_argument("--hold-times", default="2.0,4.0,6.0,8.0")
    parser.add_argument("--load-gammas", default="0.01,0.03,0.1,0.3,1.0")
    parser.add_argument("--load-duration", type=float, default=1.0)
    parser.add_argument("--post-window", type=float, default=1.0)
    parser.add_argument("--record-every", type=int, default=5)
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_experiment(args)
    output = args.output or os.path.join(
        tempfile.gettempdir(),
        "linear_landau_controlled_storage.json",
    )
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    if args.plot:
        write_plot(args.plot, payload)
        print(f"Wrote {args.plot}")

    best = max(payload["results"], key=lambda item: item["efficiency"])
    print(
        f"best hold={best['hold_time']:.6g} "
        f"gamma={best['load_gamma']:.6g} "
        f"eta={best['efficiency']:.6e} "
        f"Win={best['injected_work']:.6e} "
        f"Wout={best['extracted_work']:.6e} "
        f"balance={best['max_energy_balance_error']:.6e} "
        f"final_free={best['final_free_energy']:.6e}"
    )
    for item in payload["results"]:
        print(
            f"hold={item['hold_time']:.6g} "
            f"gamma={item['load_gamma']:.6g} "
            f"eta={item['efficiency']:.6e} "
            f"Win={item['injected_work']:.6e} "
            f"Wout={item['extracted_work']:.6e} "
            f"balance={item['max_energy_balance_error']:.6e}"
        )


if __name__ == "__main__":
    main()
