"""Frozen-state spectra for nonlinear Landau damping.

This benchmark uses the pseudospectral 1D1V Vlasov-Poisson system

    f_t + v f_x - E f_v = 0,       E_x = 1 - int f dv

with nonlinear Landau initial data

    f(x,v,0) = M(v) (1 + alpha cos(k x)).

A full-RK4 trajectory supplies a physical nonlinear snapshot and endpoint
histories.  Around that snapshot, we assemble the dense finite-difference
one-step Jacobian for several field reconstruction schemes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass
from typing import Any

import numpy as onp

from ...array_backend import asnumpy, np, set_backend, to_scalar
from ...galerkin import (
    GalerkinMemory,
    append_memory_pair,
    orthonormalize,
    residual_minimizing_correction,
)
from ...history import lagrange_predict
from ...mms.integrators import ab4_predict, am4_correct


Array = Any


PREDICTOR_ORDER = {
    "constant": 0,
    "linear": 1,
    "quadratic": 2,
    "cubic": 3,
}


@dataclass(frozen=True)
class Grid:
    nx: int
    nv: int
    k_wave: float
    vmax: float
    x: Array
    v: Array
    dx: float
    dv: float
    kx: Array
    kv: Array


@dataclass
class SnapshotData:
    time: float
    state: Array
    efield: Array
    charge: Array
    field_history: list[tuple[float, Array]]
    charge_history: list[tuple[float, Array]]
    rhs_history: list[Array]
    memory: GalerkinMemory


@dataclass
class SpectrumResult:
    method: str
    snapshot_time: float
    dt: float
    dimension: int
    spectral_radius: float
    unstable_count: int
    max_real_part: float
    max_imag_abs: float
    eigenvalues: list[tuple[float, float]]


def make_grid(nx: int, nv: int, k_wave: float, vmax: float) -> Grid:
    x_length = 2.0 * math.pi / k_wave
    dx = x_length / nx
    dv = 2.0 * vmax / nv
    x = dx * np.arange(nx)
    v = -vmax + dv * np.arange(nv)
    kx = 2.0 * math.pi * np.fft.fftfreq(nx, d=dx)
    kv = 2.0 * math.pi * np.fft.fftfreq(nv, d=dv)
    return Grid(nx=nx, nv=nv, k_wave=k_wave, vmax=vmax, x=x, v=v,
                dx=dx, dv=dv, kx=kx, kv=kv)


def initial_distribution(grid: Grid, alpha: float) -> Array:
    maxwellian = np.exp(-0.5 * grid.v * grid.v) / math.sqrt(2.0 * math.pi)
    maxwellian = maxwellian / (grid.dv * np.sum(maxwellian))
    return (1.0 + alpha * np.cos(grid.k_wave * grid.x))[:, None] * maxwellian[None, :]


def derivative_x(grid: Grid, value: Array) -> Array:
    value_hat = np.fft.fft(value, axis=0)
    return np.fft.ifft(1j * grid.kx[:, None] * value_hat, axis=0).real


def derivative_v(grid: Grid, value: Array) -> Array:
    value_hat = np.fft.fft(value, axis=1)
    return np.fft.ifft(1j * grid.kv[None, :] * value_hat, axis=1).real


def derivative_x_vector(grid: Grid, value: Array) -> Array:
    value_hat = np.fft.fft(value)
    return np.fft.ifft(1j * grid.kx * value_hat).real


def density(grid: Grid, f: Array) -> Array:
    return grid.dv * np.sum(f, axis=1)


def charge_source(grid: Grid, f: Array) -> Array:
    charge = 1.0 - density(grid, f)
    return charge - np.mean(charge)


def poisson_response(grid: Grid, charge: Array) -> Array:
    charge = charge - np.mean(charge)
    charge_hat = np.fft.rfft(charge)
    wave_numbers = 2.0 * math.pi * np.fft.rfftfreq(grid.nx, d=grid.dx)
    e_hat = np.zeros_like(charge_hat, dtype=complex)
    e_hat[1:] = charge_hat[1:] / (1j * wave_numbers[1:])
    return np.fft.irfft(e_hat, n=grid.nx)


def poisson_field(grid: Grid, f: Array) -> tuple[Array, Array]:
    charge = charge_source(grid, f)
    return poisson_response(grid, charge), charge


def rhs_with_field(grid: Grid, f: Array, efield: Array) -> Array:
    return (
        -grid.v[None, :] * derivative_x(grid, f)
        + efield[:, None] * derivative_v(grid, f)
    )


def rhs_full(grid: Grid, f: Array) -> Array:
    efield, _charge = poisson_field(grid, f)
    return rhs_with_field(grid, f, efield)


def rk4_step(grid: Grid, time: float, f: Array, dt: float, field_at) -> Array:
    e1 = field_at(time, f)
    k1 = rhs_with_field(grid, f, e1)
    t2 = time + 0.5 * dt
    f2 = f + 0.5 * dt * k1
    e2 = field_at(t2, f2)
    k2 = rhs_with_field(grid, f2, e2)
    f3 = f + 0.5 * dt * k2
    e3 = field_at(t2, f3)
    k3 = rhs_with_field(grid, f3, e3)
    t4 = time + dt
    f4 = f + dt * k3
    e4 = field_at(t4, f4)
    k4 = rhs_with_field(grid, f4, e4)
    return f + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


def full_rk4_step(grid: Grid, time: float, f: Array, dt: float) -> Array:
    def full_field(_stage_time: float, stage_f: Array) -> Array:
        efield, _charge = poisson_field(grid, stage_f)
        return efield

    return rk4_step(grid, time, f, dt, full_field)


def one_step_full(grid: Grid, snapshot: SnapshotData, dt: float, state: Array) -> Array:
    return full_rk4_step(grid, snapshot.time, state, dt)


def one_step_cubic(grid: Grid, snapshot: SnapshotData, dt: float, state: Array,
                   predictor: str) -> Array:
    order = PREDICTOR_ORDER[predictor]
    e_current, charge_current = poisson_field(grid, state)
    field_history = [*snapshot.field_history[:-1], (snapshot.time, e_current)]
    charge_history = [*snapshot.charge_history[:-1], (snapshot.time, charge_current)]
    _ = charge_history

    def predicted_field(stage_time: float, _stage_f: Array) -> Array:
        return lagrange_predict(field_history, stage_time, order)

    return rk4_step(grid, snapshot.time, state, dt, predicted_field)


def one_step_galerkin(grid: Grid,
                      snapshot: SnapshotData,
                      dt: float,
                      state: Array,
                      predictor: str,
                      response_theta: float,
                      response_ridge: float) -> Array:
    order = PREDICTOR_ORDER[predictor]
    e_current, charge_current = poisson_field(grid, state)
    field_history = [*snapshot.field_history[:-1], (snapshot.time, e_current)]
    charge_history = [*snapshot.charge_history[:-1], (snapshot.time, charge_current)]

    def corrected_field(stage_time: float, stage_f: Array) -> Array:
        e_pred = lagrange_predict(field_history, stage_time, order)
        charge_stage = charge_source(grid, stage_f)
        correction = residual_minimizing_field_correction(
            grid,
            snapshot.memory.fields,
            e_pred,
            charge_stage,
            response_ridge,
        )
        return e_pred + response_theta * correction

    return rk4_step(grid, snapshot.time, state, dt, corrected_field)


def one_step_am4(grid: Grid, snapshot: SnapshotData, dt: float, state: Array) -> Array:
    rhs_history = [*snapshot.rhs_history[:-1], rhs_full(grid, state)]
    predicted = ab4_predict(state, dt, rhs_history)
    rhs_predicted = rhs_full(grid, predicted)
    return am4_correct(state, dt, rhs_predicted, rhs_history)


def append_endpoint_to_memory(grid: Grid,
                              memory: GalerkinMemory,
                              field_history: list[tuple[float, Array]],
                              charge_history: list[tuple[float, Array]],
                              time: float,
                              efield: Array,
                              charge: Array,
                              order: int,
                              rank: int,
                              tolerance: float) -> None:
    if len(field_history) < order + 1:
        return
    e_pred = lagrange_predict(field_history, time, order)
    charge_pred = lagrange_predict(charge_history, time, order)
    append_memory_pair(memory,
                       efield - e_pred,
                       charge - charge_pred,
                       weight=grid.dx,
                       tolerance=tolerance,
                       max_rank=rank)


def l2_norm_x(grid: Grid, value: Array) -> float:
    return math.sqrt(max(grid.dx * to_scalar(np.sum(value * value)), 0.0))


def residual_minimizing_field_correction(grid: Grid,
                                         field_basis: list[Array],
                                         e_pred: Array,
                                         charge_stage: Array,
                                         ridge: float) -> Array:
    """Minimize the current stage field-equation residual in field subspace.

    The Vlasov-Poisson field equation is L E = q with L = d/dx.  Given a
    predicted field E_pred and stage charge q_stage, solve

        min_c || q_stage - L(E_pred + B c) ||_dx.

    This is a Galerkin/Petrov residual minimization.  It uses only operator
    applications L B_j, not a Poisson inverse.
    """
    if not field_basis:
        return np.zeros_like(e_pred)
    basis = orthonormalize(field_basis, weight=grid.dx, tolerance=1.0e-12)
    if basis is None:
        return np.zeros_like(e_pred)
    return residual_minimizing_correction(
        basis,
        e_pred,
        charge_stage,
        lambda vector: derivative_x_vector(grid, vector),
        weight=grid.dx,
        ridge=ridge,
    )


def generate_snapshot(grid: Grid,
                      alpha: float,
                      dt: float,
                      snapshot_time: float,
                      predictor: str,
                      rank: int,
                      basis_tolerance: float) -> SnapshotData:
    steps = round(snapshot_time / dt)
    if steps < 4:
        raise ValueError("snapshot_time must include at least four time steps")
    time = 0.0
    state = initial_distribution(grid, alpha)
    order = PREDICTOR_ORDER[predictor]
    memory = GalerkinMemory()
    field_history: list[tuple[float, Array]] = []
    charge_history: list[tuple[float, Array]] = []
    rhs_history: list[Array] = []

    efield, charge = poisson_field(grid, state)
    field_history.append((time, efield))
    charge_history.append((time, charge))
    rhs_history.append(rhs_with_field(grid, state, efield))

    for _step in range(steps):
        state = full_rk4_step(grid, time, state, dt)
        time += dt
        efield, charge = poisson_field(grid, state)
        append_endpoint_to_memory(grid, memory, field_history, charge_history,
                                  time, efield, charge, order, rank,
                                  basis_tolerance)
        field_history.append((time, efield))
        charge_history.append((time, charge))
        rhs_history.append(rhs_with_field(grid, state, efield))
        field_history = field_history[-(order + 1):]
        charge_history = charge_history[-(order + 1):]
        rhs_history = rhs_history[-4:]

    return SnapshotData(time=time,
                        state=state,
                        efield=efield,
                        charge=charge,
                        field_history=field_history,
                        charge_history=charge_history,
                        rhs_history=rhs_history,
                        memory=memory)


def dense_jacobian(step, base_state: Array, epsilon: float) -> Array:
    flat_base = base_state.reshape(-1)
    base_next = step(base_state).reshape(-1)
    dimension = flat_base.size
    matrix = np.empty((dimension, dimension), dtype=float)
    for column in range(dimension):
        perturb = np.zeros_like(flat_base)
        scale = epsilon * max(abs(to_scalar(flat_base[column])), 1.0)
        perturb[column] = scale
        perturbed_state = (flat_base + perturb).reshape(base_state.shape)
        matrix[:, column] = (step(perturbed_state).reshape(-1) - base_next) / scale
    return matrix


def spectrum_result(method: str,
                    snapshot_time: float,
                    dt: float,
                    matrix: Array) -> SpectrumResult:
    eigenvalues = np.linalg.eigvals(matrix)
    radii = np.abs(eigenvalues)
    eigenvalues_cpu = onp.asarray(asnumpy(eigenvalues))
    radii_cpu = onp.asarray(asnumpy(radii))
    return SpectrumResult(
        method=method,
        snapshot_time=float(snapshot_time),
        dt=float(dt),
        dimension=int(matrix.shape[0]),
        spectral_radius=float(onp.max(radii_cpu)),
        unstable_count=int(onp.count_nonzero(radii_cpu > 1.0 + 1.0e-10)),
        max_real_part=float(onp.max(eigenvalues_cpu.real)),
        max_imag_abs=float(onp.max(onp.abs(eigenvalues_cpu.imag))),
        eigenvalues=[(float(value.real), float(value.imag))
                     for value in eigenvalues_cpu],
    )


def run_spectra(args: argparse.Namespace) -> tuple[dict, str, str]:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax)
    snapshot = generate_snapshot(grid,
                                 args.alpha,
                                 args.dt,
                                 args.snapshot_time,
                                 args.predictor,
                                 args.subspace_rank,
                                 args.basis_tolerance)
    methods = [item.strip() for item in args.methods.split(",") if item.strip()]
    step_by_method = {
        "full": lambda state: one_step_full(grid, snapshot, args.dt, state),
        "cubic": lambda state: one_step_cubic(grid, snapshot, args.dt, state,
                                              args.predictor),
        "galerkin": lambda state: one_step_galerkin(
            grid,
            snapshot,
            args.dt,
            state,
            args.predictor,
            args.response_theta,
            args.response_ridge,
        ),
        "am4": lambda state: one_step_am4(grid, snapshot, args.dt, state),
    }
    results: list[SpectrumResult] = []
    for method in methods:
        matrix = dense_jacobian(step_by_method[method], snapshot.state,
                                args.epsilon)
        results.append(spectrum_result(method, snapshot.time, args.dt, matrix))

    payload = {
        "config": {
            "nx": args.nx,
            "nv": args.nv,
            "k_wave": args.k_wave,
            "vmax": args.vmax,
            "alpha": args.alpha,
            "dt": args.dt,
            "snapshot_time": snapshot.time,
            "predictor": args.predictor,
            "subspace_rank": args.subspace_rank,
            "actual_memory_rank": len(snapshot.memory.fields),
            "response_theta": args.response_theta,
            "response_ridge": args.response_ridge,
        },
        "results": [asdict(result) for result in results],
    }

    output = args.output or os.path.join(
        tempfile.gettempdir(), "nonlinear_landau_frozen_spectrum.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    plot = args.plot or os.path.join(
        tempfile.gettempdir(), "nonlinear_landau_frozen_spectrum.png")
    plot_spectra(results, plot)
    return payload, output, plot


def plot_spectra(results: list[SpectrumResult], path: str) -> None:
    import matplotlib.pyplot as plt

    cols = min(len(results), 4)
    rows = int(math.ceil(len(results) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.8 * cols, 3.6 * rows),
                             squeeze=False, constrained_layout=True)
    theta = onp.linspace(0.0, 2.0 * math.pi, 512)
    unit_x = onp.cos(theta)
    unit_y = onp.sin(theta)
    for axis, result in zip(axes.ravel(), results):
        eig = onp.asarray(result.eigenvalues)
        axis.plot(unit_x, unit_y, color="black", lw=0.9, ls="--")
        axis.scatter(eig[:, 0], eig[:, 1], s=11, alpha=0.72)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(
            f"{result.method}: rho={result.spectral_radius:.4f}, "
            f"unstable={result.unstable_count}")
        axis.set_xlabel(r"$\Re\lambda(G)$")
        axis.set_ylabel(r"$\Im\lambda(G)$")
        axis.grid(alpha=0.25)
    for axis in axes.ravel()[len(results):]:
        axis.axis("off")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Dense frozen-state spectra for nonlinear Landau damping.")
    parser.add_argument("--methods", default="full,cubic,galerkin,am4")
    parser.add_argument("--nx", type=int, default=8)
    parser.add_argument("--nv", type=int, default=12)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--alpha", type=float, default=0.3)
    parser.add_argument("--dt", type=float, default=0.05)
    parser.add_argument("--snapshot-time", type=float, default=1.0)
    parser.add_argument("--predictor", choices=list(PREDICTOR_ORDER),
                        default="cubic")
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--basis-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--response-theta", type=float, default=1.0)
    parser.add_argument("--response-ridge", type=float, default=1.0e-10)
    parser.add_argument("--epsilon", type=float, default=1.0e-7)
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None,
                        help=("Array backend for numerical kernels. Defaults "
                              "to KINETIC_TIME_SCHEMES_ARRAY_BACKEND or numpy."))
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload, output, plot = run_spectra(args)
    print(f"Wrote {output}")
    print(f"Wrote {plot}")
    print(f"actual_memory_rank={payload['config']['actual_memory_rank']}")
    for result in payload["results"]:
        print(
            f"{result['method']:8s} rho={result['spectral_radius']:.6e} "
            f"unstable={result['unstable_count']}/{result['dimension']}"
        )


if __name__ == "__main__":
    main()
