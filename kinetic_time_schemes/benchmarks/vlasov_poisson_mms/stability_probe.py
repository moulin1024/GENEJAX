"""Frozen-state matrix-free stability probe for the Vlasov-Poisson MMS.

The probe linearizes one time step around an MMS snapshot by finite
differences:

    G v ~= (Phi(U0 + eps v) - Phi(U0)) / eps.

Here Phi is one step of the selected time scheme with exact previous endpoint
history frozen around the snapshot.  The current endpoint field and current RHS
are recomputed from the perturbed state, so same-step field feedback is part of
the perturbation.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as np

from ...history import lagrange_predict
from ...mms.integrators import ab4_predict, am4_correct
from ...mms.vlasov_poisson.problem import (
    Array,
    FieldState,
    ModelParams,
    exact_distribution,
    exact_field,
    field_from_phi,
    field_solve,
    make_grid,
    relative_l2,
    rhs_with_field,
)
from .responses import (
    append_response_pair,
    efield_from_phi_correction,
    residual_minimizing_poisson_correction,
)
from .schemes import rk4_step_with_field_function
from .types import PREDICTOR_ORDER, ResponseBasis, RunConfig


@dataclass
class ProbeResult:
    method: str
    snapshot_time: float
    dt: float
    force_coupling: float
    perturbation_norm: float
    amplification: float
    iterations: int
    converged: bool


@dataclass
class DenseSpectrumResult:
    method: str
    snapshot_time: float
    dt: float
    force_coupling: float
    dimension: int
    spectral_radius: float
    max_real_part: float
    max_imag_abs: float
    unstable_count: int
    eigenvalues: list[tuple[float, float]]


def default_params(args: argparse.Namespace) -> ModelParams:
    return ModelParams(force_coupling=args.force_coupling,
                       density_amp=args.density_amp,
                       flow_amp=args.flow_amp,
                       temp_amp=args.temp_amp,
                       ripple_amp=args.ripple_amp)


def weighted_norm(grid, value: Array) -> float:
    return float(np.sqrt(max(grid.dx * grid.dv * np.vdot(value, value).real,
                             0.0)))


def normalize(grid, value: Array) -> Array:
    norm = weighted_norm(grid, value)
    if norm == 0.0:
        raise ValueError("zero perturbation")
    return value / norm


def exact_endpoint_histories(grid,
                             params: ModelParams,
                             snapshot_time: float,
                             dt: float,
                             order: int) -> dict[str, list[tuple[float, Array]]]:
    histories: dict[str, list[tuple[float, Array]]] = {
        "phi": [],
        "charge": [],
    }
    for offset in range(order, 0, -1):
        time = snapshot_time - offset * dt
        field = exact_field(grid, params, time)
        histories["phi"].append((time, field.phi))
        histories["charge"].append((time, field.charge))
    current = exact_field(grid, params, snapshot_time)
    histories["phi"].append((snapshot_time, current.phi))
    histories["charge"].append((snapshot_time, current.charge))
    return histories


def histories_with_current_field(histories: dict[str, list[tuple[float, Array]]],
                                 snapshot_time: float,
                                 current_field: FieldState
                                 ) -> dict[str, list[tuple[float, Array]]]:
    return {
        "phi": [*histories["phi"][:-1], (snapshot_time, current_field.phi)],
        "charge": [*histories["charge"][:-1],
                   (snapshot_time, current_field.charge)],
    }


def exact_rhs_history(grid,
                      params: ModelParams,
                      snapshot_time: float,
                      dt: float) -> list[Array]:
    history = []
    for offset in range(3, -1, -1):
        time = snapshot_time - offset * dt
        state = exact_distribution(grid, params, time)
        field = field_solve(grid, params, state)
        history.append(rhs_with_field(grid, params, time, state, field))
    return history


def build_response_basis(grid,
                         params: ModelParams,
                         config: RunConfig,
                         snapshot_time: float) -> ResponseBasis:
    """Build a frozen rank-limited Galerkin memory from exact endpoint defects."""
    order = PREDICTOR_ORDER[config.predictor]
    basis = ResponseBasis(fields=[], sources=[])
    times = [
        snapshot_time - (order - j) * config.dt
        for j in range(order + 1)
    ]
    if len(times) < order + 1:
        return basis

    previous_phi: list[tuple[float, Array]] = []
    previous_charge: list[tuple[float, Array]] = []
    for time in times:
        field = exact_field(grid, params, time)
        if len(previous_phi) >= order + 1:
            phi_pred = lagrange_predict(previous_phi, time, order)
            charge_pred = lagrange_predict(previous_charge, time, order)
            append_response_pair(grid,
                                 basis,
                                 field.phi - phi_pred,
                                 field.charge - charge_pred,
                                 config)
        previous_phi.append((time, field.phi))
        previous_charge.append((time, field.charge))
        previous_phi = previous_phi[-(order + 1):]
        previous_charge = previous_charge[-(order + 1):]

    # If exact time defects are too low rank, add recent endpoint increments.
    exact_fields = [exact_field(grid, params, time) for time in times]
    for left, right in zip(exact_fields[:-1], exact_fields[1:]):
        append_response_pair(grid,
                             basis,
                             right.phi - left.phi,
                             right.charge - left.charge,
                             config)
    return basis


def one_step_full(grid,
                  params: ModelParams,
                  time: float,
                  dt: float,
                  state: Array) -> Array:
    def full_field(_stage_time: float, stage_f: Array) -> FieldState:
        return field_solve(grid, params, stage_f)

    return rk4_step_with_field_function(grid, params, time, state, dt,
                                        full_field)


def one_step_cubic(grid,
                   params: ModelParams,
                   config: RunConfig,
                   time: float,
                   histories: dict[str, list[tuple[float, Array]]],
                   state: Array) -> Array:
    order = PREDICTOR_ORDER[config.predictor]
    current_field = field_solve(grid, params, state)
    local_histories = histories_with_current_field(histories,
                                                   time,
                                                   current_field)

    def predicted_field(stage_time: float, stage_f: Array) -> FieldState:
        phi = lagrange_predict(local_histories["phi"], stage_time, order)
        return field_from_phi(grid, stage_f, phi)

    return rk4_step_with_field_function(grid, params, time, state, config.dt,
                                        predicted_field)


def one_step_galerkin(grid,
                      params: ModelParams,
                      config: RunConfig,
                      time: float,
                      histories: dict[str, list[tuple[float, Array]]],
                      response_basis: ResponseBasis,
                      state: Array) -> Array:
    order = PREDICTOR_ORDER[config.predictor]
    current_field = field_solve(grid, params, state)
    local_histories = histories_with_current_field(histories,
                                                   time,
                                                   current_field)

    def corrected_field(stage_time: float, stage_f: Array) -> FieldState:
        phi_pred = lagrange_predict(local_histories["phi"], stage_time, order)
        predicted = field_from_phi(grid, stage_f, phi_pred)
        phi_correction = residual_minimizing_poisson_correction(
            grid,
            phi_pred,
            predicted.charge,
            response_basis,
            config,
        )
        phi = phi_pred + phi_correction
        efield = predicted.efield + efield_from_phi_correction(
            grid, phi_correction)
        return FieldState(phi=phi,
                          efield=efield,
                          density=predicted.density,
                          charge=predicted.charge)

    return rk4_step_with_field_function(grid, params, time, state, config.dt,
                                        corrected_field)


def one_step_am4(grid,
                 params: ModelParams,
                 time: float,
                 dt: float,
                 rhs_history: list[Array],
                 state: Array) -> Array:
    current_field = field_solve(grid, params, state)
    current_rhs = rhs_with_field(grid, params, time, state, current_field)
    local_history = [*rhs_history[:-1], current_rhs]
    pred = ab4_predict(state, dt, local_history)
    next_time = time + dt
    pred_field = field_solve(grid, params, pred)
    pred_rhs = rhs_with_field(grid, params, next_time, pred, pred_field)
    return am4_correct(state, dt, pred_rhs, local_history)


def make_stepper(method: str,
                 grid,
                 params: ModelParams,
                 config: RunConfig,
                 snapshot_time: float):
    histories = exact_endpoint_histories(grid,
                                         params,
                                         snapshot_time,
                                         config.dt,
                                         PREDICTOR_ORDER[config.predictor])
    response_basis = build_response_basis(grid, params, config, snapshot_time)
    rhs_history = exact_rhs_history(grid, params, snapshot_time, config.dt)
    if method == "full":
        return lambda state: one_step_full(grid, params, snapshot_time,
                                           config.dt, state)
    if method == "cubic":
        return lambda state: one_step_cubic(grid, params, config,
                                            snapshot_time, histories, state)
    if method in {"galerkin", "feedback"}:
        return lambda state: one_step_galerkin(grid, params, config,
                                               snapshot_time, histories,
                                               response_basis, state)
    if method == "am4":
        return lambda state: one_step_am4(grid, params, snapshot_time,
                                          config.dt, rhs_history, state)
    raise ValueError(f"unknown method: {method}")


def finite_difference_apply(stepper,
                            base_state: Array,
                            base_next: Array,
                            perturbation: Array,
                            epsilon: float) -> Array:
    return (stepper(base_state + epsilon * perturbation) - base_next) / epsilon


def estimate_amplification(grid,
                           stepper,
                           base_state: Array,
                           epsilon: float,
                           iterations: int,
                           seed: int,
                           tolerance: float) -> tuple[float, bool, float, int]:
    rng = np.random.default_rng(seed)
    vector = normalize(grid, rng.standard_normal(base_state.shape))
    base_next = stepper(base_state)
    previous = 0.0
    amplification = 0.0
    for iteration in range(1, iterations + 1):
        image = finite_difference_apply(stepper,
                                        base_state,
                                        base_next,
                                        vector,
                                        epsilon)
        amplification = weighted_norm(grid, image)
        if amplification == 0.0:
            return 0.0, True, weighted_norm(grid, vector), iteration
        vector = image / amplification
        if abs(amplification - previous) <= tolerance * max(amplification,
                                                            1.0):
            return amplification, True, weighted_norm(grid, vector), iteration
        previous = amplification
    return amplification, False, weighted_norm(grid, vector), iterations


def dense_linearized_matrix(stepper,
                            base_state: Array,
                            epsilon: float) -> Array:
    """Assemble the dense finite-difference one-step Jacobian."""
    shape = base_state.shape
    size = int(base_state.size)
    base_next = stepper(base_state)
    matrix = np.empty((size, size), dtype=float)
    perturbation = np.zeros(size, dtype=float)
    for column in range(size):
        perturbation[column] = 1.0
        image = finite_difference_apply(stepper,
                                        base_state,
                                        base_next,
                                        perturbation.reshape(shape),
                                        epsilon)
        matrix[:, column] = np.ravel(image)
        perturbation[column] = 0.0
    return matrix


def dense_spectrum_result(method: str,
                          snapshot_time: float,
                          dt: float,
                          force_coupling: float,
                          matrix: Array) -> DenseSpectrumResult:
    eigenvalues = np.linalg.eigvals(matrix)
    abs_values = np.abs(eigenvalues)
    return DenseSpectrumResult(
        method=method,
        snapshot_time=snapshot_time,
        dt=dt,
        force_coupling=force_coupling,
        dimension=matrix.shape[0],
        spectral_radius=float(np.max(abs_values)),
        max_real_part=float(np.max(np.real(eigenvalues))),
        max_imag_abs=float(np.max(np.abs(np.imag(eigenvalues)))),
        unstable_count=int(np.sum(abs_values > 1.0 + 1.0e-10)),
        eigenvalues=[
            (float(np.real(value)), float(np.imag(value)))
            for value in eigenvalues
        ],
    )


def configure_matplotlib() -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR",
        os.path.join(tempfile.gettempdir(), "kinetic_time_schemes_matplotlib"))
    import matplotlib
    matplotlib.use("Agg")


def plot_spectra(path: str, results: list[DenseSpectrumResult]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    count = len(results)
    ncols = min(2, count)
    nrows = int(np.ceil(count / ncols))
    fig, axes = plt.subplots(nrows,
                             ncols,
                             figsize=(5.1 * ncols, 4.6 * nrows),
                             squeeze=False,
                             constrained_layout=True)
    theta = np.linspace(0.0, 2.0 * np.pi, 512)
    unit_x = np.cos(theta)
    unit_y = np.sin(theta)
    for axis, result in zip(axes.ravel(), results):
        eigenvalues = np.asarray([
            real + 1j * imag for real, imag in result.eigenvalues
        ])
        abs_values = np.abs(eigenvalues)
        colors = np.where(abs_values > 1.0 + 1.0e-10, "#d62728", "#1f77b4")
        axis.scatter(np.real(eigenvalues),
                     np.imag(eigenvalues),
                     c=colors,
                     s=9,
                     alpha=0.72,
                     linewidths=0.0)
        axis.plot(unit_x, unit_y, color="black", linewidth=1.0)
        limit = max(1.05, float(np.max(abs_values)) * 1.05)
        axis.set_xlim(-limit, limit)
        axis.set_ylim(-limit, limit)
        axis.set_aspect("equal", adjustable="box")
        axis.grid(True, alpha=0.22)
        axis.set_title(
            f"{result.method}: rho={result.spectral_radius:.6f}, "
            f"unstable={result.unstable_count}")
        axis.set_xlabel(r"$\mathrm{Re}(\lambda_G)$")
        axis.set_ylabel(r"$\mathrm{Im}(\lambda_G)$")
    for axis in axes.ravel()[count:]:
        axis.axis("off")
    fig.savefig(path, dpi=190)


def run_probe(args: argparse.Namespace) -> list[ProbeResult]:
    grid = make_grid(args.nx, args.nv, args.vmax)
    params = default_params(args)
    config = RunConfig(dt=args.dt,
                       tfinal=args.dt,
                       predictor=args.predictor,
                       startup="exact",
                       subspace_rank=args.subspace_rank,
                       subspace_ridge=args.subspace_ridge,
                       subspace_tolerance=args.subspace_tolerance,
                       subspace_theta=args.subspace_theta)
    base_state = exact_distribution(grid, params, args.snapshot_time)
    results: list[ProbeResult] = []
    for method in [entry.strip() for entry in args.methods.split(",")
                   if entry.strip()]:
        stepper = make_stepper(method, grid, params, config,
                               args.snapshot_time)
        amplification, converged, perturbation_norm, iterations = estimate_amplification(
            grid,
            stepper,
            base_state,
            args.epsilon,
            args.power_iters,
            args.seed,
            args.tolerance)
        results.append(ProbeResult(method=method,
                                   snapshot_time=args.snapshot_time,
                                   dt=args.dt,
                                   force_coupling=args.force_coupling,
                                   perturbation_norm=perturbation_norm,
                                   amplification=amplification,
                                   iterations=iterations,
                                   converged=converged))
    return results


def run_dense_spectrum(args: argparse.Namespace) -> list[DenseSpectrumResult]:
    grid = make_grid(args.nx, args.nv, args.vmax)
    params = default_params(args)
    config = RunConfig(dt=args.dt,
                       tfinal=args.dt,
                       predictor=args.predictor,
                       startup="exact",
                       subspace_rank=args.subspace_rank,
                       subspace_ridge=args.subspace_ridge,
                       subspace_tolerance=args.subspace_tolerance,
                       subspace_theta=args.subspace_theta)
    base_state = exact_distribution(grid, params, args.snapshot_time)
    results: list[DenseSpectrumResult] = []
    for method in [entry.strip() for entry in args.methods.split(",")
                   if entry.strip()]:
        stepper = make_stepper(method, grid, params, config,
                               args.snapshot_time)
        matrix = dense_linearized_matrix(stepper, base_state, args.epsilon)
        results.append(dense_spectrum_result(method,
                                             args.snapshot_time,
                                             args.dt,
                                             args.force_coupling,
                                             matrix))
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=16)
    parser.add_argument("--nv", type=int, default=24)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--methods", type=str, default="full,am4,cubic,galerkin")
    parser.add_argument("--analysis", choices=("power", "dense"),
                        default="power")
    parser.add_argument("--snapshot-time", type=float, default=1.0)
    parser.add_argument("--dt", type=float, default=0.025)
    parser.add_argument("--epsilon", type=float, default=1.0e-7)
    parser.add_argument("--power-iters", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--tolerance", type=float, default=1.0e-8)
    parser.add_argument("--predictor",
                        choices=("constant", "linear", "quadratic", "cubic"),
                        default="cubic")
    parser.add_argument("--force-coupling", type=float, default=1.0)
    parser.add_argument("--density-amp", type=float, default=0.32)
    parser.add_argument("--flow-amp", type=float, default=0.42)
    parser.add_argument("--temp-amp", type=float, default=0.28)
    parser.add_argument("--ripple-amp", type=float, default=0.18)
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--subspace-ridge", type=float, default=1.0e-10)
    parser.add_argument("--subspace-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--subspace-theta", type=float, default=1.0)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--spectrum-plot", type=str, default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.analysis == "power":
        results = run_probe(args)
        for result in results:
            print(f"{result.method:10s} "
                  f"amplification={result.amplification:12.6e} "
                  f"converged={str(result.converged):5s} "
                  f"dt={result.dt:g} "
                  f"snapshot={result.snapshot_time:g}")
    else:
        results = run_dense_spectrum(args)
        for result in results:
            print(f"{result.method:10s} "
                  f"rho={result.spectral_radius:12.6e} "
                  f"unstable={result.unstable_count:4d} "
                  f"dim={result.dimension:d} "
                  f"dt={result.dt:g} "
                  f"snapshot={result.snapshot_time:g}")
        if args.spectrum_plot:
            plot_spectra(args.spectrum_plot, results)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump([asdict(result) for result in results], handle, indent=2)


if __name__ == "__main__":
    main()
