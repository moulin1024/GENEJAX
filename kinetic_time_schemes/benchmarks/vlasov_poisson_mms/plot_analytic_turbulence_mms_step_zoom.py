"""Zoom into one RK4-Galerkin step for the analytic turbulence MMS."""

from __future__ import annotations

import argparse
import math
import os
import tempfile

import numpy as onp

from ...array_backend import np
from ...history import lagrange_predict
from ...mms.vlasov_poisson.problem import (
    FieldState,
    field_from_phi,
    make_grid,
    poisson_operator,
    relative_l2,
)
from .analytic_turbulence_mms import build_modes
from .responses import (
    append_response_pair,
    efield_from_phi_correction,
    residual_minimizing_poisson_correction,
)
from .run_analytic_turbulence_mms import (
    build_parser as build_run_parser,
    exact_distribution,
    exact_distribution_and_dt,
    mms_args,
    rhs_with_field,
    rk38_step,
    solve_field,
)
from .schemes import append_histories
from .types import ResponseBasis, RunConfig


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def build_parser() -> argparse.ArgumentParser:
    run_defaults = build_run_parser().parse_args([])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=run_defaults.nx)
    parser.add_argument("--nv", type=int, default=run_defaults.nv)
    parser.add_argument("--vmax", type=float, default=run_defaults.vmax)
    parser.add_argument("--dt", type=float, default=run_defaults.dt)
    parser.add_argument("--tfinal", type=float, default=run_defaults.tfinal)
    parser.add_argument("--kmax", type=int, default=run_defaults.kmax)
    parser.add_argument("--time-modes", type=int, default=run_defaults.time_modes)
    parser.add_argument("--spectral-slope", type=float, default=run_defaults.spectral_slope)
    parser.add_argument("--amp-mod", type=float, default=run_defaults.amp_mod)
    parser.add_argument("--phase-mod", type=float, default=run_defaults.phase_mod)
    parser.add_argument("--density-amp", type=float, default=run_defaults.density_amp)
    parser.add_argument("--flow-amp", type=float, default=run_defaults.flow_amp)
    parser.add_argument("--temp-amp", type=float, default=run_defaults.temp_amp)
    parser.add_argument("--ripple-amp", type=float, default=run_defaults.ripple_amp)
    parser.add_argument("--seed", type=int, default=run_defaults.seed)
    parser.add_argument("--force-coupling", type=float, default=run_defaults.force_coupling)
    parser.add_argument("--startup-steps", type=int, default=run_defaults.startup_steps)
    parser.add_argument("--subspace-rank", type=int, default=run_defaults.subspace_rank)
    parser.add_argument("--subspace-ridge", type=float, default=run_defaults.subspace_ridge)
    parser.add_argument("--subspace-tolerance", type=float, default=run_defaults.subspace_tolerance)
    parser.add_argument("--subspace-theta", type=float, default=run_defaults.subspace_theta)
    parser.add_argument("--source-dt", type=float, default=run_defaults.source_dt)
    parser.add_argument("--step", type=int, default=100)
    parser.add_argument("--x-value", type=float, default=math.pi)
    parser.add_argument(
        "--output",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "analytic_turbulence_mms_step100_zoom_nx128_k32_t20_dt002.png",
    )
    return parser


def field_residual(grid, charge, phi):
    rhs = charge - np.mean(charge)
    return rhs - poisson_operator(grid) @ phi


def norm_x(grid, value) -> float:
    return float(np.sqrt(max(grid.dx * np.vdot(value, value).real, 0.0)))


def nearest_index(values, target: float) -> int:
    return int(onp.argmin(onp.abs(onp.asarray(values) - target)))


def append_endpoint_response(grid,
                             histories,
                             response_basis: ResponseBasis,
                             time: float,
                             endpoint: FieldState,
                             config: RunConfig) -> None:
    if len(histories["phi"]) < 4:
        return
    phi_pred = lagrange_predict(histories["phi"], time, 3)
    charge_pred = lagrange_predict(histories["charge"], time, 3)
    append_response_pair(grid,
                         response_basis,
                         endpoint.phi - phi_pred,
                         endpoint.charge - charge_pred,
                         config)


def full_field(grid, stage_f):
    return solve_field(grid, stage_f)


def corrected_stage_record(grid,
                           config: RunConfig,
                           histories,
                           response_basis: ResponseBasis,
                           stage_time: float,
                           stage_f) -> dict:
    phi_pred = lagrange_predict(histories["phi"], stage_time, 3)
    predicted = field_from_phi(grid, stage_f, phi_pred)
    phi_delta = residual_minimizing_poisson_correction(
        grid,
        phi_pred,
        predicted.charge,
        response_basis,
        config,
    )
    phi = phi_pred + phi_delta
    efield = predicted.efield + efield_from_phi_correction(grid, phi_delta)
    field = FieldState(phi=phi,
                       efield=efield,
                       density=predicted.density,
                       charge=predicted.charge)
    return {
        "time": stage_time,
        "f": stage_f,
        "field": field,
        "phi_pred": phi_pred,
        "phi_delta": phi_delta,
        "pred_residual": field_residual(grid, predicted.charge, phi_pred),
        "corr_residual": field_residual(grid, predicted.charge, phi),
    }


def expand_step(grid,
                args: argparse.Namespace,
                modes,
                config: RunConfig,
                histories,
                response_basis: ResponseBasis,
                start_time: float,
                start_f):
    c = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
    stage_times = [start_time + item * args.dt for item in c]

    s1 = corrected_stage_record(grid, config, histories, response_basis,
                                stage_times[0], start_f)
    k1 = rhs_with_field(grid, args, modes, stage_times[0], start_f, s1["field"],
                        args.source_dt)
    f2 = start_f + (args.dt / 3.0) * k1

    s2 = corrected_stage_record(grid, config, histories, response_basis,
                                stage_times[1], f2)
    k2 = rhs_with_field(grid, args, modes, stage_times[1], f2, s2["field"],
                        args.source_dt)
    f3 = start_f + args.dt * ((-1.0 / 3.0) * k1 + k2)

    s3 = corrected_stage_record(grid, config, histories, response_basis,
                                stage_times[2], f3)
    k3 = rhs_with_field(grid, args, modes, stage_times[2], f3, s3["field"],
                        args.source_dt)
    f4 = start_f + args.dt * (k1 - k2 + k3)

    s4 = corrected_stage_record(grid, config, histories, response_basis,
                                stage_times[3], f4)
    k4 = rhs_with_field(grid, args, modes, stage_times[3], f4, s4["field"],
                        args.source_dt)
    endpoint_f = start_f + (args.dt / 8.0) * (k1 + 3.0 * k2 + 3.0 * k3 + k4)
    endpoint_field = solve_field(grid, endpoint_f)
    stages = [s1, s2, s3, s4]

    full_stages = []
    full_f = [start_f, f2, f3, f4]
    for stage_time, stage_f in zip(stage_times, full_f):
        full_stages.append({
            "time": stage_time,
            "field": full_field(grid, stage_f),
        })

    exact_stages = []
    for stage_time in stage_times:
        exact_f = exact_distribution(grid, args, modes, stage_time)
        exact_stages.append({
            "time": stage_time,
            "field": solve_field(grid, exact_f),
        })
    exact_endpoint_f = exact_distribution(grid, args, modes, start_time + args.dt)
    exact_endpoint = solve_field(grid, exact_endpoint_f)

    return {
        "stage_times": stage_times,
        "stages": stages,
        "full_stages": full_stages,
        "exact_stages": exact_stages,
        "endpoint_f": endpoint_f,
        "endpoint_field": endpoint_field,
        "exact_endpoint_f": exact_endpoint_f,
        "exact_endpoint": exact_endpoint,
    }


def generate_data(args: argparse.Namespace):
    if args.step <= args.startup_steps:
        raise ValueError("--step must be after startup-steps")
    grid = make_grid(args.nx, args.nv, args.vmax)
    exact_args = mms_args(args)
    modes = build_modes(exact_args)
    config = RunConfig(
        dt=args.dt,
        tfinal=args.tfinal,
        predictor="cubic",
        startup="bootstrap",
        subspace_rank=args.subspace_rank,
        subspace_ridge=args.subspace_ridge,
        subspace_tolerance=args.subspace_tolerance,
        subspace_theta=args.subspace_theta,
    )
    histories = {"phi": [], "charge": []}
    response_basis = ResponseBasis(fields=[], sources=[])
    f, _ = exact_distribution_and_dt(grid, args, modes, 0.0, args.source_dt)
    time = 0.0
    endpoint = solve_field(grid, f)
    append_histories(histories, time, endpoint)

    def startup_field(_stage_time, stage_f):
        return solve_field(grid, stage_f)

    for step in range(1, args.step):
        if step <= args.startup_steps:
            f = rk38_step(grid, args, modes, time, f, args.dt, startup_field,
                          args.source_dt)
        else:
            def corrected_field(stage_time, stage_f):
                record = corrected_stage_record(grid, config, histories,
                                                response_basis, stage_time, stage_f)
                return record["field"]

            f = rk38_step(grid, args, modes, time, f, args.dt, corrected_field,
                          args.source_dt)
        time += args.dt
        endpoint = solve_field(grid, f)
        append_endpoint_response(grid, histories, response_basis, time, endpoint,
                                 config)
        append_histories(histories, time, endpoint)

    zoom = expand_step(grid, args, modes, config, histories, response_basis, time, f)
    x_index = nearest_index(grid.x, args.x_value)
    history_times = onp.asarray([item[0] for item in histories["phi"][-4:]])
    history_phi = onp.asarray([item[1][x_index] for item in histories["phi"][-4:]])
    curve_times = onp.linspace(history_times[0], time + args.dt, 220)
    cubic_curve = onp.asarray([
        lagrange_predict(histories["phi"], float(sample_time), 3)[x_index]
        for sample_time in curve_times
    ])
    return {
        "grid": grid,
        "args": args,
        "step": args.step,
        "start_time": time,
        "endpoint_time": time + args.dt,
        "history_times": history_times,
        "history_phi": history_phi,
        "curve_times": curve_times,
        "cubic_curve": cubic_curve,
        "zoom": zoom,
        "x_index": x_index,
        "x_value": float(grid.x[x_index]),
        "basis_rank": len(response_basis.fields),
    }


def write_plot(path: str, data: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    args = data["args"]
    grid = data["grid"]
    x_index = data["x_index"]
    zoom = data["zoom"]
    stage_labels = ["c=0", "c=1/3", "c=2/3", "c=1"]
    stage_times = onp.asarray(zoom["stage_times"])
    stage_x = onp.arange(len(stage_labels))

    pred_values = onp.asarray([
        stage["phi_pred"][x_index] for stage in zoom["stages"]
    ])
    corr_values = onp.asarray([
        stage["field"].phi[x_index] for stage in zoom["stages"]
    ])
    full_values = onp.asarray([
        stage["field"].phi[x_index] for stage in zoom["full_stages"]
    ])
    exact_values = onp.asarray([
        stage["field"].phi[x_index] for stage in zoom["exact_stages"]
    ])

    pred_residual = onp.asarray([
        norm_x(grid, stage["pred_residual"]) for stage in zoom["stages"]
    ])
    corr_residual = onp.asarray([
        norm_x(grid, stage["corr_residual"]) for stage in zoom["stages"]
    ])
    delta_norm = onp.asarray([
        norm_x(grid, stage["phi_delta"]) for stage in zoom["stages"]
    ])
    endpoint_rel_f = relative_l2(
        zoom["endpoint_f"] - zoom["exact_endpoint_f"],
        zoom["exact_endpoint_f"],
        (grid.dx, grid.dv),
    )
    endpoint_rel_phi = relative_l2(
        zoom["endpoint_field"].phi - zoom["exact_endpoint"].phi,
        zoom["exact_endpoint"].phi,
        grid.dx,
    )

    fig, (ax_timeline, ax_norms) = plt.subplots(
        2, 1, figsize=(11.6, 8.2), constrained_layout=True
    )

    ax_timeline.plot(data["curve_times"], data["cubic_curve"], "--",
                     color="#f58518", linewidth=1.5, label="cubic predictor")
    ax_timeline.plot(data["history_times"], data["history_phi"], "o",
                     color="#555555", markersize=6, label="previous 4 endpoints")
    ax_timeline.plot(stage_times, pred_values, "o", color="#f58518",
                     markersize=5, label="predicted substep")
    ax_timeline.plot(stage_times, corr_values, "s-", color="#4c78a8",
                     linewidth=1.4, markersize=5, label="Galerkin corrected")
    ax_timeline.plot(stage_times, exact_values, "x-", color="#111111",
                     linewidth=1.1, markersize=6, label="analytical field")
    ax_timeline.plot(data["endpoint_time"], zoom["endpoint_field"].phi[x_index],
                     "D", color="#4c78a8", markersize=6,
                     label="Galerkin endpoint solve")
    ax_timeline.plot(data["endpoint_time"], zoom["exact_endpoint"].phi[x_index],
                     "*", color="#2ca02c", markersize=10,
                     label="analytical endpoint")
    ax_timeline.axvspan(data["start_time"], data["endpoint_time"],
                        color="#f6e6cc", alpha=0.34)
    for label, stage_time in zip(stage_labels, stage_times):
        ax_timeline.axvline(stage_time, color="#999999", alpha=0.28,
                            linewidth=0.8)
        ax_timeline.text(stage_time, 0.02, label,
                         transform=ax_timeline.get_xaxis_transform(),
                         ha="center", va="bottom", fontsize=9)
    ax_timeline.set_title(
        f"Step {data['step']} zoom at x*={data['x_value']:.3f}: "
        "previous endpoints plus RK 3/8 predict/correct substeps"
    )
    ax_timeline.set_xlabel("time")
    ax_timeline.set_ylabel("phi(x*)")
    ax_timeline.grid(True, alpha=0.25)
    ax_timeline.legend(fontsize="small", ncols=3)

    width = 0.26
    ax_norms.bar(stage_x - width, pred_residual, width,
                 color="#ffbf79", label="Poisson residual before correction")
    ax_norms.bar(stage_x, corr_residual, width,
                 color="#4c78a8", label="Poisson residual after correction")
    ax_norms.bar(stage_x + width, delta_norm, width,
                 color="#54a24b", label="||delta phi||")
    ax_norms.set_yscale("log")
    ax_norms.set_xticks(stage_x, stage_labels)
    ax_norms.set_xlabel("RK 3/8 substep")
    ax_norms.set_ylabel("weighted x-norm")
    ax_norms.set_title(
        f"Correction diagnostics, endpoint rel_f={endpoint_rel_f:.2e}, "
        f"endpoint rel_phi={endpoint_rel_phi:.2e}"
    )
    ax_norms.grid(True, which="both", axis="y", alpha=0.25)
    ax_norms.legend(fontsize="small")

    fig.suptitle(
        f"Analytic turbulence MMS, dt={args.dt}, rank={args.subspace_rank}, "
        f"basis size={data['basis_rank']}"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    data = generate_data(args)
    write_plot(args.output, data)
    print(args.output)
    print(f"step={data['step']} start_time={data['start_time']:.12g} "
          f"endpoint_time={data['endpoint_time']:.12g}")
    print(f"x_index={data['x_index']} x={data['x_value']:.12g}")
    print(f"basis_rank={data['basis_rank']}")


if __name__ == "__main__":
    main()
