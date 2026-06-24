"""Standard RK4 diagnostics for nonlinear Landau damping.

The workflow is intentionally reference-method only: it advances the nonlinear
Vlasov-Poisson problem with full-stage Poisson RK4, then reports trajectory
diagnostics, frozen one-step spectra, and finite-amplitude perturbation growth.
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
    dense_jacobian,
    full_rk4_step,
    initial_distribution,
    make_grid,
    poisson_field,
    spectrum_result,
)


@dataclass
class TrajectoryDiagnostic:
    time: float
    electric_l2: float
    mass: float
    momentum: float
    total_energy: float
    min_f: float
    high_k_fraction: float
    high_v_fraction: float


@dataclass
class PerturbationDiagnostic:
    time: float
    max_f_amplification: float
    mean_f_amplification: float
    max_efield_amplification: float
    mean_efield_amplification: float


def l2_norm(grid: Grid, value: Array) -> float:
    return math.sqrt(max(to_scalar(grid.dx * grid.dv * np.sum(value * value)), 0.0))


def l2_norm_x(grid: Grid, value: Array) -> float:
    return math.sqrt(max(to_scalar(grid.dx * np.sum(value * value)), 0.0))


def mass(grid: Grid, f: Array) -> float:
    return to_scalar(grid.dx * grid.dv * np.sum(f))


def momentum(grid: Grid, f: Array) -> float:
    return to_scalar(grid.dx * grid.dv * np.sum(f * grid.v[None, :]))


def total_energy(grid: Grid, f: Array, efield: Array) -> float:
    kinetic = 0.5 * grid.dx * grid.dv * to_scalar(np.sum(f * grid.v[None, :] ** 2))
    electric = 0.5 * grid.dx * to_scalar(np.sum(efield * efield))
    return kinetic + electric


def spectral_tail_fractions(grid: Grid, f: Array) -> tuple[float, float]:
    fhat_x = np.fft.fft(f, axis=0)
    x_energy = np.abs(fhat_x) ** 2
    total_x = to_scalar(np.sum(x_energy))
    high_k = np.abs(grid.kx) >= (2.0 / 3.0) * to_scalar(np.max(np.abs(grid.kx)))
    high_k_fraction = 0.0 if total_x == 0.0 else to_scalar(np.sum(x_energy[high_k, :]) / total_x)

    fhat_v = np.fft.fft(f, axis=1)
    v_energy = np.abs(fhat_v) ** 2
    total_v = to_scalar(np.sum(v_energy))
    high_v = np.abs(grid.kv) >= (2.0 / 3.0) * to_scalar(np.max(np.abs(grid.kv)))
    high_v_fraction = 0.0 if total_v == 0.0 else to_scalar(np.sum(v_energy[:, high_v]) / total_v)
    return high_k_fraction, high_v_fraction


def trajectory_diagnostic(grid: Grid, time: float, f: Array) -> TrajectoryDiagnostic:
    efield, _charge = poisson_field(grid, f)
    high_k, high_v = spectral_tail_fractions(grid, f)
    return TrajectoryDiagnostic(
        time=float(time),
        electric_l2=l2_norm_x(grid, efield),
        mass=mass(grid, f),
        momentum=momentum(grid, f),
        total_energy=total_energy(grid, f, efield),
        min_f=to_scalar(np.min(f)),
        high_k_fraction=high_k,
        high_v_fraction=high_v,
    )


def parse_float_list(text: str) -> list[float]:
    values = [float(item.strip()) for item in text.split(",") if item.strip()]
    if not values:
        raise ValueError("expected at least one comma-separated value")
    return values


def nearest_recorded_state(states: dict[int, Array], target_step: int) -> Array:
    if target_step not in states:
        raise ValueError(f"missing recorded state for step {target_step}")
    return states[target_step]


def run_reference_trajectory(
    grid: Grid,
    *,
    alpha: float,
    dt: float,
    tfinal: float,
    record_every: int,
    snapshot_steps: set[int],
) -> tuple[list[TrajectoryDiagnostic], dict[int, Array]]:
    steps = round(tfinal / dt)
    if abs(steps * dt - tfinal) > 1.0e-12:
        raise ValueError("tfinal must be an integer multiple of dt")
    state = initial_distribution(grid, alpha)
    diagnostics: list[TrajectoryDiagnostic] = []
    recorded_states: dict[int, Array] = {}
    time = 0.0
    for step in range(steps + 1):
        if step % record_every == 0 or step in snapshot_steps or step == steps:
            diagnostics.append(trajectory_diagnostic(grid, time, state))
        if step in snapshot_steps:
            recorded_states[step] = np.array(state, copy=True)
        if step == steps:
            break
        state = full_rk4_step(grid, time, state, dt)
        time += dt
    return diagnostics, recorded_states


def run_frozen_spectra(
    grid: Grid,
    recorded_states: dict[int, Array],
    *,
    dt: float,
    snapshot_steps: list[int],
    epsilon: float,
) -> list[dict]:
    results = []
    for step in snapshot_steps:
        time = step * dt
        state = nearest_recorded_state(recorded_states, step)
        matrix = dense_jacobian(
            lambda trial_state, time=time: full_rk4_step(grid, time, trial_state, dt),
            state,
            epsilon,
        )
        result = spectrum_result("full-rk4", time, dt, matrix)
        record = asdict(result)
        record["snapshot_step"] = int(step)
        results.append(record)
    return results


def normalized_random_perturbation(grid: Grid, rng: onp.random.Generator, shape: tuple[int, int]) -> Array:
    perturbation = np.asarray(rng.standard_normal(shape))
    perturbation = perturbation - to_scalar(np.mean(perturbation))
    norm = l2_norm(grid, perturbation)
    if norm == 0.0:
        raise ValueError("zero random perturbation")
    return perturbation / norm


def run_perturbation_growth(
    grid: Grid,
    base_state: Array,
    *,
    base_time: float,
    dt: float,
    horizon: float,
    epsilon: float,
    n_perturbations: int,
    seed: int,
    record_every: int,
) -> list[PerturbationDiagnostic]:
    steps = round(horizon / dt)
    if abs(steps * dt - horizon) > 1.0e-12:
        raise ValueError("perturbation horizon must be an integer multiple of dt")
    rng = onp.random.default_rng(seed)
    reference = np.array(base_state, copy=True)
    perturbed = [
        reference + epsilon * normalized_random_perturbation(grid, rng, reference.shape)
        for _ in range(n_perturbations)
    ]
    initial_e_reference, _ = poisson_field(grid, reference)
    initial_e_denominators = []
    for state in perturbed:
        efield, _ = poisson_field(grid, state)
        initial_e_denominators.append(max(l2_norm_x(grid, efield - initial_e_reference), epsilon))

    diagnostics: list[PerturbationDiagnostic] = []
    time = base_time
    for step in range(steps + 1):
        if step % record_every == 0 or step == steps:
            e_reference, _ = poisson_field(grid, reference)
            f_amplifications = []
            e_amplifications = []
            for state, e_denominator in zip(perturbed, initial_e_denominators, strict=True):
                efield, _ = poisson_field(grid, state)
                f_amplifications.append(l2_norm(grid, state - reference) / epsilon)
                e_amplifications.append(l2_norm_x(grid, efield - e_reference) / e_denominator)
            diagnostics.append(
                PerturbationDiagnostic(
                    time=float(time),
                    max_f_amplification=float(onp.max(f_amplifications)),
                    mean_f_amplification=float(onp.mean(f_amplifications)),
                    max_efield_amplification=float(onp.max(e_amplifications)),
                    mean_efield_amplification=float(onp.mean(e_amplifications)),
                )
            )
        if step == steps:
            break
        reference = full_rk4_step(grid, time, reference, dt)
        perturbed = [full_rk4_step(grid, time, state, dt) for state in perturbed]
        time += dt
    return diagnostics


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

    trajectory = payload["trajectory"]
    perturbations = payload["perturbation_growth"]
    spectra = payload["frozen_spectra"]
    times = onp.asarray([item["time"] for item in trajectory])
    e_l2 = onp.asarray([item["electric_l2"] for item in trajectory])
    mass0 = trajectory[0]["mass"]
    energy0 = trajectory[0]["total_energy"]
    mass_drift = onp.asarray([abs(item["mass"] - mass0) for item in trajectory])
    energy_drift = onp.asarray([abs(item["total_energy"] - energy0) for item in trajectory])

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), constrained_layout=True)
    axes[0, 0].semilogy(times, onp.maximum(e_l2, 1.0e-300))
    axes[0, 0].set_title("Electric field L2")
    axes[0, 0].set_xlabel("time")
    axes[0, 0].grid(alpha=0.25)

    axes[0, 1].semilogy(times, onp.maximum(mass_drift, 1.0e-300), label="mass")
    axes[0, 1].semilogy(times, onp.maximum(energy_drift, 1.0e-300), label="energy")
    axes[0, 1].set_title("Invariant drift")
    axes[0, 1].set_xlabel("time")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)

    if perturbations:
        p_times = onp.asarray([item["time"] for item in perturbations])
        axes[1, 0].semilogy(p_times, [item["max_f_amplification"] for item in perturbations], label="f max")
        axes[1, 0].semilogy(p_times, [item["mean_f_amplification"] for item in perturbations], label="f mean")
        axes[1, 0].semilogy(
            p_times,
            [item["max_efield_amplification"] for item in perturbations],
            label="E max",
        )
        axes[1, 0].set_title("Perturbation growth")
        axes[1, 0].set_xlabel("time")
        axes[1, 0].legend()
        axes[1, 0].grid(alpha=0.25)

    if spectra:
        axes[1, 1].plot(
            [item["snapshot_time"] for item in spectra],
            [item["spectral_radius"] for item in spectra],
            marker="o",
        )
        axes[1, 1].axhline(1.0, color="black", lw=0.8, ls="--")
        axes[1, 1].set_title("Frozen RK4 spectral radius")
        axes[1, 1].set_xlabel("snapshot time")
        axes[1, 1].grid(alpha=0.25)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def run_workflow(args: argparse.Namespace) -> dict:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax)
    snapshot_times = parse_float_list(args.snapshot_times)
    snapshot_steps = sorted({round(time / args.dt) for time in snapshot_times})
    actual_snapshot_times = [step * args.dt for step in snapshot_steps]
    perturbation_step = round(args.perturbation_time / args.dt)
    needed_steps = set(snapshot_steps)
    if args.perturbations > 0:
        needed_steps.add(perturbation_step)

    trajectory, recorded_states = run_reference_trajectory(
        grid,
        alpha=args.alpha,
        dt=args.dt,
        tfinal=args.tfinal,
        record_every=args.record_every,
        snapshot_steps=needed_steps,
    )

    spectra = []
    if args.compute_spectra:
        spectra = run_frozen_spectra(
            grid,
            recorded_states,
            dt=args.dt,
            snapshot_steps=snapshot_steps,
            epsilon=args.jacobian_epsilon,
        )

    perturbation_growth = []
    if args.perturbations > 0:
        perturbation_growth = [
            asdict(item)
            for item in run_perturbation_growth(
                grid,
                nearest_recorded_state(recorded_states, perturbation_step),
                base_time=perturbation_step * args.dt,
                dt=args.dt,
                horizon=args.perturbation_horizon,
                epsilon=args.perturbation_epsilon,
                n_perturbations=args.perturbations,
                seed=args.seed,
                record_every=args.perturbation_record_every,
            )
        ]

    return {
        "config": {
            "nx": args.nx,
            "nv": args.nv,
            "k_wave": args.k_wave,
            "vmax": args.vmax,
            "alpha": args.alpha,
            "dt": args.dt,
            "tfinal": args.tfinal,
            "snapshot_times": actual_snapshot_times,
            "perturbation_time": perturbation_step * args.dt,
            "perturbation_horizon": args.perturbation_horizon,
            "perturbation_epsilon": args.perturbation_epsilon,
            "perturbations": args.perturbations,
        },
        "trajectory": [asdict(item) for item in trajectory],
        "frozen_spectra": spectra,
        "perturbation_growth": perturbation_growth,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--nv", type=int, default=24)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--alpha", type=float, default=0.7)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--tfinal", type=float, default=2.0)
    parser.add_argument("--record-every", type=int, default=2)
    parser.add_argument("--snapshot-times", default="0.5,1.0,1.5,2.0")
    parser.add_argument("--compute-spectra", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jacobian-epsilon", type=float, default=1.0e-7)
    parser.add_argument("--perturbation-time", type=float, default=1.0)
    parser.add_argument("--perturbation-horizon", type=float, default=1.0)
    parser.add_argument("--perturbation-epsilon", type=float, default=1.0e-8)
    parser.add_argument("--perturbations", type=int, default=4)
    parser.add_argument("--perturbation-record-every", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None,
                        help=("Array backend for numerical kernels. Defaults "
                              "to KINETIC_TIME_SCHEMES_ARRAY_BACKEND or numpy."))
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = run_workflow(args)
    output = args.output or os.path.join(tempfile.gettempdir(), "nonlinear_landau_rk4_workflow.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    print(f"Wrote {output}")
    plot = args.plot
    if plot:
        write_plot(plot, payload)
        print(f"Wrote {plot}")
    trajectory = payload["trajectory"]
    mass0 = trajectory[0]["mass"]
    energy0 = trajectory[0]["total_energy"]
    print(f"max_mass_drift={max(abs(item['mass'] - mass0) for item in trajectory):.6e}")
    print(f"max_energy_drift={max(abs(item['total_energy'] - energy0) for item in trajectory):.6e}")
    print(f"min_f={min(item['min_f'] for item in trajectory):.6e}")
    for item in payload["frozen_spectra"]:
        print(
            f"spectrum t={item['snapshot_time']:.3f} "
            f"rho={item['spectral_radius']:.6e} "
            f"unstable={item['unstable_count']}/{item['dimension']}"
        )
    if payload["perturbation_growth"]:
        last = payload["perturbation_growth"][-1]
        print(
            f"perturbation final t={last['time']:.3f} "
            f"max_f_amp={last['max_f_amplification']:.6e} "
            f"max_E_amp={last['max_efield_amplification']:.6e}"
        )


if __name__ == "__main__":
    main()
