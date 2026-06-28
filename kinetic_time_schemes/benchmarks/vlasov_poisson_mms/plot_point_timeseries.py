"""Plot a single-point endpoint time series for Vlasov-Poisson MMS runs."""

from __future__ import annotations

import argparse
import os
import tempfile

import numpy as onp

from ...history import lagrange_predict
from ...mms.vlasov_poisson.problem import (
    FieldState,
    ModelParams,
    exact_distribution_and_dt,
    exact_field,
    field_from_phi,
    field_solve,
    make_grid,
)
from .responses import (
    append_response_pair,
    efield_from_phi_correction,
    residual_minimizing_poisson_correction,
)
from .schemes import append_histories, rk4_step_with_field_function
from .types import ResponseBasis, RunConfig


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=48)
    parser.add_argument("--nv", type=int, default=72)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.06)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--startup-steps", type=int, default=4)
    parser.add_argument("--x-index", type=int, default=-1)
    parser.add_argument("--x-value", type=float, default=onp.pi)
    parser.add_argument("--force-coupling", type=float, default=1.0)
    parser.add_argument("--density-amp", type=float, default=0.32)
    parser.add_argument("--flow-amp", type=float, default=0.42)
    parser.add_argument("--temp-amp", type=float, default=0.28)
    parser.add_argument("--ripple-amp", type=float, default=0.18)
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--subspace-ridge", type=float, default=1.0e-10)
    parser.add_argument("--subspace-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--subspace-theta", type=float, default=1.0)
    parser.add_argument(
        "--output",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "vlasov_poisson_phi_timeseries_dt006_steps100.png",
    )
    return parser


def default_params(args: argparse.Namespace) -> ModelParams:
    return ModelParams(
        force_coupling=args.force_coupling,
        density_amp=args.density_amp,
        flow_amp=args.flow_amp,
        temp_amp=args.temp_amp,
        ripple_amp=args.ripple_amp,
    )


def default_config(args: argparse.Namespace) -> RunConfig:
    return RunConfig(
        dt=args.dt,
        tfinal=args.steps * args.dt,
        predictor="cubic",
        startup="bootstrap",
        subspace_rank=args.subspace_rank,
        subspace_ridge=args.subspace_ridge,
        subspace_tolerance=args.subspace_tolerance,
        subspace_theta=args.subspace_theta,
    )


def select_x_index(grid, args: argparse.Namespace) -> int:
    if args.x_index >= 0:
        if args.x_index >= grid.nx:
            raise ValueError("--x-index is outside the grid")
        return args.x_index
    return int(onp.argmin(onp.abs(onp.asarray(grid.x) - args.x_value)))


def append_endpoint_response_if_possible(grid,
                                         histories,
                                         response_basis: ResponseBasis,
                                         time: float,
                                         endpoint: FieldState,
                                         config: RunConfig) -> None:
    if len(histories["phi"]) < 4:
        return
    phi_pred = lagrange_predict(histories["phi"], time, 3)
    charge_pred = lagrange_predict(histories["charge"], time, 3)
    append_response_pair(
        grid,
        response_basis,
        endpoint.phi - phi_pred,
        endpoint.charge - charge_pred,
        config,
    )


def run_full_series(grid, params: ModelParams, args: argparse.Namespace,
                    x_index: int):
    f, _ = exact_distribution_and_dt(grid, params, 0.0)
    time = 0.0
    times = [time]
    values = [field_solve(grid, params, f).phi[x_index]]

    def full_field(_stage_time, stage_f):
        return field_solve(grid, params, stage_f)

    for _step in range(args.steps):
        f = rk4_step_with_field_function(grid, params, time, f, args.dt, full_field)
        time += args.dt
        field = field_solve(grid, params, f)
        times.append(time)
        values.append(field.phi[x_index])
    return onp.asarray(times), onp.asarray(values)


def run_galerkin_series(grid, params: ModelParams, args: argparse.Namespace,
                        x_index: int):
    if args.startup_steps < 4:
        raise ValueError("--startup-steps must be at least 4 for cubic prediction")
    if args.startup_steps > args.steps:
        raise ValueError("--startup-steps must not exceed --steps")

    config = default_config(args)
    f, _ = exact_distribution_and_dt(grid, params, 0.0)
    time = 0.0
    histories = {"phi": [], "charge": []}
    response_basis = ResponseBasis(fields=[], sources=[])
    times = [time]
    endpoint = field_solve(grid, params, f)
    values = [endpoint.phi[x_index]]
    append_histories(histories, time, endpoint)

    def full_field(_stage_time, stage_f):
        return field_solve(grid, params, stage_f)

    for _step in range(1, args.startup_steps + 1):
        f = rk4_step_with_field_function(grid, params, time, f, args.dt, full_field)
        time += args.dt
        endpoint = field_solve(grid, params, f)
        append_endpoint_response_if_possible(
            grid, histories, response_basis, time, endpoint, config)
        append_histories(histories, time, endpoint)
        times.append(time)
        values.append(endpoint.phi[x_index])

    def corrected_field(stage_time, stage_f):
        phi_pred = lagrange_predict(histories["phi"], stage_time, 3)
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
        return FieldState(
            phi=phi,
            efield=efield,
            density=predicted.density,
            charge=predicted.charge,
        )

    for _step in range(args.startup_steps + 1, args.steps + 1):
        f = rk4_step_with_field_function(
            grid, params, time, f, args.dt, corrected_field)
        time += args.dt
        endpoint = field_solve(grid, params, f)
        append_endpoint_response_if_possible(
            grid, histories, response_basis, time, endpoint, config)
        append_histories(histories, time, endpoint)
        times.append(time)
        values.append(endpoint.phi[x_index])

    return onp.asarray(times), onp.asarray(values)


def exact_series(grid, params: ModelParams, times, x_index: int):
    return onp.asarray([
        exact_field(grid, params, float(time)).phi[x_index]
        for time in times
    ])


def write_plot(path: str, args: argparse.Namespace, data: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    times = data["times"]
    exact = data["exact"]
    full = data["full"]
    galerkin = data["galerkin"]
    full_error = full - exact
    galerkin_error = galerkin - exact

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.4),
                             constrained_layout=True,
                             sharex=True,
                             height_ratios=(1.7, 1.0))
    ax_value, ax_error = axes
    ax_value.plot(times, exact, color="#111111", linewidth=2.0, label="exact")
    ax_value.plot(times, full, "--", color="#4c78a8", linewidth=1.7,
                  label="full RK4")
    ax_value.plot(times, galerkin, ":", color="#f58518", linewidth=2.0,
                  label="RK-Galerkin")
    ax_value.axvline(args.startup_steps * args.dt, color="#777777",
                     linewidth=1.0, linestyle=":",
                     label="Galerkin starts")
    ax_value.set_title(
        f"Endpoint time series at x = {data['x_value']:.6f} "
        f"(index {data['x_index']})"
    )
    ax_value.set_ylabel("phi(x*, t)")
    ax_value.grid(True, alpha=0.25)
    ax_value.legend(fontsize="small")

    ax_error.plot(times, onp.abs(full_error), color="#4c78a8",
                  label="|full RK4 - exact|")
    ax_error.plot(times, onp.abs(galerkin_error), color="#f58518",
                  label="|RK-Galerkin - exact|")
    ax_error.set_yscale("log")
    ax_error.set_xlabel("time")
    ax_error.set_ylabel("absolute phi error")
    ax_error.grid(True, which="both", alpha=0.25)
    ax_error.legend(fontsize="small")

    fig.suptitle(
        f"Vlasov-Poisson MMS single-point endpoint history, "
        f"dt={args.dt}, steps={args.steps}"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    grid = make_grid(args.nx, args.nv, args.vmax)
    params = default_params(args)
    x_index = select_x_index(grid, args)
    times, full_values = run_full_series(grid, params, args, x_index)
    galerkin_times, galerkin_values = run_galerkin_series(
        grid, params, args, x_index)
    if not onp.allclose(times, galerkin_times):
        raise RuntimeError("full and Galerkin time grids differ")
    exact_values = exact_series(grid, params, times, x_index)
    data = {
        "times": times,
        "exact": exact_values,
        "full": full_values,
        "galerkin": galerkin_values,
        "x_index": x_index,
        "x_value": float(grid.x[x_index]),
    }
    write_plot(args.output, args, data)
    print(args.output)
    print(f"x_index={x_index} x={float(grid.x[x_index]):.12g}")
    print(f"max_abs_error_full={float(onp.max(onp.abs(full_values - exact_values))):.12e}")
    print(
        "max_abs_error_galerkin="
        f"{float(onp.max(onp.abs(galerkin_values - exact_values))):.12e}"
    )
    print(f"final_full={full_values[-1]:.12e}")
    print(f"final_galerkin={galerkin_values[-1]:.12e}")
    print(f"final_exact={exact_values[-1]:.12e}")


if __name__ == "__main__":
    main()
