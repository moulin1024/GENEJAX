"""Time-series diagnostics for analytic turbulence MMS RK comparisons."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import dataclass, field

import numpy as onp

from ...array_backend import np
from ...history import lagrange_predict
from ...mms.integrators import ab4_predict, am4_correct
from ...mms.vlasov_poisson.problem import (
    FieldState,
    field_from_phi,
    make_grid,
    relative_l2,
)
from .analytic_turbulence_mms import build_modes, moments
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
    rk38_step,
    solve_field,
)
from .schemes import append_histories
from .types import ResponseBasis, RunConfig


@dataclass
class TimeSeries:
    method: str
    field_solves: int = 0
    time: list[float] = field(default_factory=list)
    f_point: list[float] = field(default_factory=list)
    density_point: list[float] = field(default_factory=list)
    phi_point: list[float] = field(default_factory=list)
    efield_point: list[float] = field(default_factory=list)
    density_rms: list[float] = field(default_factory=list)
    electric_energy: list[float] = field(default_factory=list)
    rel_f: list[float] = field(default_factory=list)
    rel_density: list[float] = field(default_factory=list)
    rel_phi: list[float] = field(default_factory=list)
    rel_efield: list[float] = field(default_factory=list)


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
    parser.add_argument("--sample-every", type=int, default=1)
    parser.add_argument("--x-value", type=float, default=math.pi)
    parser.add_argument("--v-value", type=float, default=0.0)
    parser.add_argument(
        "--output",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "analytic_turbulence_mms_timeseries_nx128_k32_t20_dt002.json",
    )
    parser.add_argument(
        "--plot",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "analytic_turbulence_mms_timeseries_nx128_k32_t20_dt002.png",
    )
    return parser


def nearest_index(values, target: float) -> int:
    return int(onp.argmin(onp.abs(onp.asarray(values) - target)))


def electric_energy(grid, efield) -> float:
    return float(0.5 * grid.dx * np.sum(efield * efield))


def density_rms(density) -> float:
    fluctuation = density - np.mean(density)
    return float(np.sqrt(np.mean(fluctuation * fluctuation)))


def append_sample(series: TimeSeries,
                  grid,
                  args: argparse.Namespace,
                  modes,
                  time: float,
                  f,
                  x_index: int,
                  v_index: int) -> None:
    f_exact = exact_distribution(grid, args, modes, time)
    field = solve_field(grid, f)
    field_exact = solve_field(grid, f_exact)
    series.time.append(float(time))
    series.f_point.append(float(f[x_index, v_index]))
    series.density_point.append(float(field.density[x_index]))
    series.phi_point.append(float(field.phi[x_index]))
    series.efield_point.append(float(field.efield[x_index]))
    series.density_rms.append(density_rms(field.density))
    series.electric_energy.append(electric_energy(grid, field.efield))
    series.rel_f.append(float(relative_l2(f - f_exact, f_exact, (grid.dx, grid.dv))))
    series.rel_density.append(float(relative_l2(field.density - field_exact.density,
                                               field_exact.density,
                                               grid.dx)))
    series.rel_phi.append(float(relative_l2(field.phi - field_exact.phi,
                                           field_exact.phi,
                                           grid.dx)))
    series.rel_efield.append(float(relative_l2(field.efield - field_exact.efield,
                                              field_exact.efield,
                                              grid.dx)))


def exact_series(grid,
                 args: argparse.Namespace,
                 modes,
                 times: list[float],
                 x_index: int,
                 v_index: int) -> dict[str, list[float]]:
    values = {
        "time": [],
        "f_point": [],
        "density_point": [],
        "phi_point": [],
        "efield_point": [],
        "density_rms": [],
        "electric_energy": [],
    }
    for time in times:
        f = exact_distribution(grid, args, modes, time)
        field = solve_field(grid, f)
        values["time"].append(float(time))
        values["f_point"].append(float(f[x_index, v_index]))
        values["density_point"].append(float(field.density[x_index]))
        values["phi_point"].append(float(field.phi[x_index]))
        values["efield_point"].append(float(field.efield[x_index]))
        values["density_rms"].append(density_rms(field.density))
        values["electric_energy"].append(electric_energy(grid, field.efield))
    return values


def should_sample(step: int, steps: int, sample_every: int) -> bool:
    return step == 0 or step == steps or step % sample_every == 0


def run_full_series(grid,
                    args: argparse.Namespace,
                    modes,
                    x_index: int,
                    v_index: int) -> TimeSeries:
    steps = round(args.tfinal / args.dt)
    f, _ = exact_distribution_and_dt(grid, args, modes, 0.0, args.source_dt)
    series = TimeSeries(method="full-rk4")
    append_sample(series, grid, args, modes, 0.0, f, x_index, v_index)

    def full_field(_stage_time, stage_f):
        series.field_solves += 1
        return solve_field(grid, stage_f)

    time = 0.0
    for step in range(1, steps + 1):
        f = rk38_step(grid, args, modes, time, f, args.dt, full_field,
                      args.source_dt)
        time += args.dt
        if should_sample(step, steps, args.sample_every):
            append_sample(series, grid, args, modes, time, f, x_index, v_index)
    return series


def run_galerkin_series(grid,
                        args: argparse.Namespace,
                        modes,
                        x_index: int,
                        v_index: int) -> TimeSeries:
    steps = round(args.tfinal / args.dt)
    if args.startup_steps < 4:
        raise ValueError("--startup-steps must be at least 4")
    f, _ = exact_distribution_and_dt(grid, args, modes, 0.0, args.source_dt)
    series = TimeSeries(method=f"galerkin-rank{args.subspace_rank}")
    histories = {"phi": [], "charge": []}
    response_basis = ResponseBasis(fields=[], sources=[])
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

    time = 0.0
    endpoint = solve_field(grid, f)
    series.field_solves += 1
    append_histories(histories, time, endpoint)
    append_sample(series, grid, args, modes, time, f, x_index, v_index)

    def full_field(_stage_time, stage_f):
        series.field_solves += 1
        return solve_field(grid, stage_f)

    startup_steps = min(args.startup_steps, steps)
    for step in range(1, startup_steps + 1):
        f = rk38_step(grid, args, modes, time, f, args.dt, full_field,
                      args.source_dt)
        time += args.dt
        endpoint = solve_field(grid, f)
        series.field_solves += 1
        if len(histories["phi"]) >= 4:
            phi_pred = lagrange_predict(histories["phi"], time, 3)
            charge_pred = lagrange_predict(histories["charge"], time, 3)
            append_response_pair(grid,
                                 response_basis,
                                 endpoint.phi - phi_pred,
                                 endpoint.charge - charge_pred,
                                 config)
        append_histories(histories, time, endpoint)
        if should_sample(step, steps, args.sample_every):
            append_sample(series, grid, args, modes, time, f, x_index, v_index)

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
        return FieldState(phi=phi,
                          efield=efield,
                          density=predicted.density,
                          charge=predicted.charge)

    for step in range(startup_steps + 1, steps + 1):
        f = rk38_step(grid, args, modes, time, f, args.dt, corrected_field,
                      args.source_dt)
        time += args.dt
        endpoint = solve_field(grid, f)
        series.field_solves += 1
        phi_pred = lagrange_predict(histories["phi"], time, 3)
        charge_pred = lagrange_predict(histories["charge"], time, 3)
        append_response_pair(grid,
                             response_basis,
                             endpoint.phi - phi_pred,
                             endpoint.charge - charge_pred,
                             config)
        append_histories(histories, time, endpoint)
        if should_sample(step, steps, args.sample_every):
            append_sample(series, grid, args, modes, time, f, x_index, v_index)
    return series


def run_cubic_series(grid,
                     args: argparse.Namespace,
                     modes,
                     x_index: int,
                     v_index: int) -> TimeSeries:
    steps = round(args.tfinal / args.dt)
    if args.startup_steps < 4:
        raise ValueError("--startup-steps must be at least 4")
    f, _ = exact_distribution_and_dt(grid, args, modes, 0.0, args.source_dt)
    series = TimeSeries(method="cubic-predictor")
    histories = {"phi": [], "charge": []}

    time = 0.0
    endpoint = solve_field(grid, f)
    series.field_solves += 1
    append_histories(histories, time, endpoint)
    append_sample(series, grid, args, modes, time, f, x_index, v_index)

    def full_field(_stage_time, stage_f):
        series.field_solves += 1
        return solve_field(grid, stage_f)

    startup_steps = min(args.startup_steps, steps)
    for step in range(1, startup_steps + 1):
        f = rk38_step(grid, args, modes, time, f, args.dt, full_field,
                      args.source_dt)
        time += args.dt
        endpoint = solve_field(grid, f)
        series.field_solves += 1
        append_histories(histories, time, endpoint)
        if should_sample(step, steps, args.sample_every):
            append_sample(series, grid, args, modes, time, f, x_index, v_index)

    def predicted_field(stage_time, stage_f):
        phi_pred = lagrange_predict(histories["phi"], stage_time, 3)
        return field_from_phi(grid, stage_f, phi_pred)

    for step in range(startup_steps + 1, steps + 1):
        f = rk38_step(grid, args, modes, time, f, args.dt, predicted_field,
                      args.source_dt)
        time += args.dt
        endpoint = solve_field(grid, f)
        series.field_solves += 1
        append_histories(histories, time, endpoint)
        if should_sample(step, steps, args.sample_every):
            append_sample(series, grid, args, modes, time, f, x_index, v_index)
    return series


def run_am4_pece_series(grid,
                        args: argparse.Namespace,
                        modes,
                        x_index: int,
                        v_index: int) -> TimeSeries:
    steps = round(args.tfinal / args.dt)
    f, _ = exact_distribution_and_dt(grid, args, modes, 0.0, args.source_dt)
    series = TimeSeries(method="am4-pece")
    rhs_history = []
    time = 0.0
    endpoint = solve_field(grid, f)
    series.field_solves += 1
    rhs_history.append(rhs_with_current_field(grid, args, modes, time, f,
                                              endpoint))
    append_sample(series, grid, args, modes, time, f, x_index, v_index)

    def full_field(_stage_time, stage_f):
        series.field_solves += 1
        return solve_field(grid, stage_f)

    startup_steps = min(3, steps)
    for step in range(1, startup_steps + 1):
        f = rk38_step(grid, args, modes, time, f, args.dt, full_field,
                      args.source_dt)
        time += args.dt
        endpoint = solve_field(grid, f)
        series.field_solves += 1
        rhs_history.append(rhs_with_current_field(grid, args, modes, time, f,
                                                  endpoint))
        if should_sample(step, steps, args.sample_every):
            append_sample(series, grid, args, modes, time, f, x_index, v_index)

    for step in range(startup_steps + 1, steps + 1):
        f_pred = ab4_predict(f, args.dt, rhs_history)
        t_next = time + args.dt
        pred_field = solve_field(grid, f_pred)
        series.field_solves += 1
        rhs_pred = rhs_with_current_field(grid, args, modes, t_next, f_pred,
                                          pred_field)
        f = am4_correct(f, args.dt, rhs_pred, rhs_history)
        endpoint = solve_field(grid, f)
        series.field_solves += 1
        rhs_history.append(rhs_with_current_field(grid, args, modes, t_next, f,
                                                  endpoint))
        rhs_history = rhs_history[-4:]
        time = t_next
        if should_sample(step, steps, args.sample_every):
            append_sample(series, grid, args, modes, time, f, x_index, v_index)
    return series


def rhs_with_current_field(grid,
                           args: argparse.Namespace,
                           modes,
                           time: float,
                           f,
                           field: FieldState):
    from .run_analytic_turbulence_mms import rhs_with_field

    return rhs_with_field(grid, args, modes, time, f, field, args.source_dt)


def series_to_json(series: TimeSeries) -> dict:
    data = {"method": series.method, "field_solves": series.field_solves}
    for key in (
        "time",
        "f_point",
        "density_point",
        "phi_point",
        "efield_point",
        "density_rms",
        "electric_energy",
        "rel_f",
        "rel_density",
        "rel_phi",
        "rel_efield",
    ):
        data[key] = list(getattr(series, key))
    return data


def write_plot(path: str,
               args: argparse.Namespace,
               exact: dict[str, list[float]],
               series_list: list[TimeSeries],
               x_value: float,
               v_value: float) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    colors = {
        "exact": "#111111",
        "full-rk4": "#4c78a8",
        "galerkin-rank4": "#f58518",
        "cubic-predictor": "#54a24b",
        "am4-pece": "#b279a2",
    }
    labels = {
        "full-rk4": "full RK4",
        "galerkin-rank4": f"RK4-Galerkin rank {args.subspace_rank}",
        "cubic-predictor": "cubic predictor",
        "am4-pece": "AM4 PECE",
    }
    line_styles = {
        "full-rk4": "-",
        "galerkin-rank4": "--",
        "cubic-predictor": ":",
        "am4-pece": "-.",
    }
    fig = plt.figure(figsize=(14.2, 10.8), constrained_layout=True)
    spec = fig.add_gridspec(4, 2, height_ratios=(1.0, 1.0, 1.0, 1.08))
    axes = [fig.add_subplot(spec[row, col]) for row in range(4) for col in range(2)]

    quantity_specs = [
        ("f_point", f"f(x*,v*), x*={x_value:.3f}, v*={v_value:.3f}"),
        ("density_point", f"n(x*), x*={x_value:.3f}"),
        ("phi_point", f"phi(x*), x*={x_value:.3f}"),
        ("efield_point", f"E(x*), x*={x_value:.3f}"),
        ("density_rms", "density rms fluctuation"),
        ("electric_energy", "electric energy"),
    ]

    for axis, (key, title) in zip(axes[:6], quantity_specs):
        axis.plot(exact["time"], exact[key], color=colors["exact"],
                  linewidth=1.45, label="analytical")
        for series in series_list:
            axis.plot(series.time, getattr(series, key),
                      line_styles.get(series.method, "-"),
                      color=colors.get(series.method, "#777777"),
                      linewidth=1.15,
                      label=labels.get(series.method, series.method))
        axis.set_title(title)
        axis.set_xlabel("time")
        axis.grid(True, alpha=0.25)

    error_axis = axes[6]
    for series in series_list:
        error_axis.plot(series.time, series.rel_f,
                        linestyle=line_styles.get(series.method, "-"),
                        color=colors.get(series.method, "#777777"),
                        linewidth=1.35,
                        label=f"{series.method} rel_f")
        error_axis.plot(series.time, series.rel_density,
                        linestyle=line_styles.get(series.method, "-"),
                        color=colors.get(series.method, "#777777"),
                        linewidth=1.0, alpha=0.58,
                        label=f"{series.method} rel_n")
    error_axis.set_yscale("log")
    error_axis.set_title("distribution and density relative errors")
    error_axis.set_xlabel("time")
    error_axis.grid(True, which="both", alpha=0.25)

    field_error_axis = axes[7]
    for series in series_list:
        field_error_axis.plot(series.time, series.rel_phi,
                              linestyle=line_styles.get(series.method, "-"),
                              color=colors.get(series.method, "#777777"),
                              linewidth=1.35,
                              label=f"{series.method} rel_phi")
        field_error_axis.plot(series.time, series.rel_efield,
                              linestyle=line_styles.get(series.method, "-"),
                              color=colors.get(series.method, "#777777"),
                              linewidth=1.0,
                              alpha=0.72, label=f"{series.method} rel_E")
    field_error_axis.set_yscale("log")
    field_error_axis.set_title("field relative errors")
    field_error_axis.set_xlabel("time")
    field_error_axis.grid(True, which="both", alpha=0.25)

    for axis in axes:
        axis.legend(fontsize="x-small", loc="best")
    fig.suptitle(
        "Analytic turbulence MMS: long-time accuracy comparison",
        fontsize=14,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    steps = round(args.tfinal / args.dt)
    if abs(steps * args.dt - args.tfinal) > 1.0e-12:
        raise ValueError("--tfinal must be an integer multiple of --dt")
    if args.sample_every < 1:
        raise ValueError("--sample-every must be positive")

    grid = make_grid(args.nx, args.nv, args.vmax)
    exact_args = mms_args(args)
    modes = build_modes(exact_args)
    x_index = nearest_index(grid.x, args.x_value)
    v_index = nearest_index(grid.v, args.v_value)
    x_value = float(grid.x[x_index])
    v_value = float(grid.v[v_index])

    series_list = []
    for label, runner in (
        ("full RK4", run_full_series),
        ("RK4-Galerkin", run_galerkin_series),
        ("cubic predictor", run_cubic_series),
        ("AM4 PECE", run_am4_pece_series),
    ):
        print(f"running {label}", flush=True)
        series_list.append(runner(grid, args, modes, x_index, v_index))
    exact = exact_series(grid, args, modes, series_list[0].time, x_index, v_index)

    metadata = {
        "nx": args.nx,
        "nv": args.nv,
        "kmax": args.kmax,
        "dt": args.dt,
        "tfinal": args.tfinal,
        "steps": steps,
        "sample_every": args.sample_every,
        "x_index": x_index,
        "v_index": v_index,
        "x_value": x_value,
        "v_value": v_value,
        "field_solves": {
            series.method: series.field_solves
            for series in series_list
        },
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump({
                "metadata": metadata,
                "analytical": exact,
                "methods": [series_to_json(series) for series in series_list],
            }, handle, indent=2)
    if args.plot:
        write_plot(args.plot, args, exact, series_list, x_value, v_value)

    print("method              final_rel_f  final_rel_n  final_rel_phi final_rel_E  solves")
    print("-------------------------------------------------------------------------------")
    for series in series_list:
        print(f"{series.method:18s} "
              f"{series.rel_f[-1]:11.3e} "
              f"{series.rel_density[-1]:11.3e} "
              f"{series.rel_phi[-1]:11.3e} "
              f"{series.rel_efield[-1]:11.3e} "
              f"{series.field_solves:7d}")
    if args.output:
        print(args.output)
    if args.plot:
        print(args.plot)


if __name__ == "__main__":
    main()
