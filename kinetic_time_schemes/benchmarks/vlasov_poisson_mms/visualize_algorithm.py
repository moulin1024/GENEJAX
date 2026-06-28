"""Visualize cubic prediction and Galerkin correction at one RK 3/8 stage."""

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
    poisson_operator,
    rhs_with_field,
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
    parser.add_argument("--force-coupling", type=float, default=1.0)
    parser.add_argument("--density-amp", type=float, default=0.32)
    parser.add_argument("--flow-amp", type=float, default=0.42)
    parser.add_argument("--temp-amp", type=float, default=0.28)
    parser.add_argument("--ripple-amp", type=float, default=0.18)
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--subspace-ridge", type=float, default=1.0e-10)
    parser.add_argument("--subspace-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--subspace-theta", type=float, default=1.0)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--plot-last", type=int, default=1)
    parser.add_argument(
        "--output",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "vlasov_poisson_algorithm_20step_last.png",
    )
    return parser


def weighted_norm_x(grid, value) -> float:
    return float(onp.sqrt(max(grid.dx * onp.vdot(value, value).real, 0.0)))


def weighted_norm_phase(grid, value) -> float:
    return float(onp.sqrt(max(grid.dx * grid.dv * onp.vdot(value, value).real, 0.0)))


def field_residual(grid, charge, phi):
    rhs = charge - onp.mean(charge)
    return rhs - poisson_operator(grid) @ phi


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


def corrected_stage_field(grid,
                          params: ModelParams,
                          config: RunConfig,
                          histories,
                          response_basis: ResponseBasis,
                          stage_time: float,
                          stage_f) -> FieldState:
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
    efield = predicted.efield + efield_from_phi_correction(grid, phi_correction)
    return FieldState(
        phi=phi,
        efield=efield,
        density=predicted.density,
        charge=predicted.charge,
    )


def generate_data(args: argparse.Namespace):
    if args.steps < 5:
        raise ValueError("--steps must be at least 5")
    if args.plot_last < 1 or args.plot_last > args.steps - 4:
        raise ValueError("--plot-last must be between 1 and steps - 4")

    grid = make_grid(args.nx, args.nv, args.vmax)
    params = ModelParams(
        force_coupling=args.force_coupling,
        density_amp=args.density_amp,
        flow_amp=args.flow_amp,
        temp_amp=args.temp_amp,
        ripple_amp=args.ripple_amp,
    )
    config = RunConfig(
        dt=args.dt,
        tfinal=0.0,
        predictor="cubic",
        startup="bootstrap",
        subspace_rank=args.subspace_rank,
        subspace_ridge=args.subspace_ridge,
        subspace_tolerance=args.subspace_tolerance,
        subspace_theta=args.subspace_theta,
    )

    f, _ = exact_distribution_and_dt(grid, params, 0.0)
    time = 0.0
    histories = {"phi": [], "charge": []}
    response_basis = ResponseBasis(fields=[], sources=[])
    endpoint_fields: list[FieldState] = []
    endpoint_times: list[float] = []

    endpoint = field_solve(grid, params, f)
    append_histories(histories, time, endpoint)
    endpoint_times.append(time)
    endpoint_fields.append(endpoint)

    def full_field(_stage_time, stage_f):
        return field_solve(grid, params, stage_f)

    for _step in range(1, 5):
        f = rk4_step_with_field_function(grid, params, time, f, args.dt, full_field)
        time += args.dt
        endpoint = field_solve(grid, params, f)
        append_endpoint_response_if_possible(
            grid, histories, response_basis, time, endpoint, config)
        append_histories(histories, time, endpoint)
        endpoint_times.append(time)
        endpoint_fields.append(endpoint)

    first_plotted_step = args.steps - args.plot_last + 1
    for _step in range(5, first_plotted_step):
        def corrected_field(stage_time, stage_f):
            return corrected_stage_field(
                grid,
                params,
                config,
                histories,
                response_basis,
                stage_time,
                stage_f,
            )

        f = rk4_step_with_field_function(
            grid, params, time, f, args.dt, corrected_field)
        time += args.dt
        endpoint = field_solve(grid, params, f)
        append_endpoint_response_if_possible(
            grid, histories, response_basis, time, endpoint, config)
        append_histories(histories, time, endpoint)
        endpoint_times.append(time)
        endpoint_fields.append(endpoint)

    stage_c = onp.asarray([0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])

    def expand_step(step_number: int, step_start_time: float, step_start_f):
        step_histories = {
            "phi": list(histories["phi"]),
            "charge": list(histories["charge"]),
        }

        def algorithm_stage(stage_time, stage_f):
            phi_pred = lagrange_predict(step_histories["phi"], stage_time, 3)
            predicted = field_from_phi(grid, stage_f, phi_pred)
            phi_delta = residual_minimizing_poisson_correction(
                grid,
                phi_pred,
                predicted.charge,
                response_basis,
                config,
            )
            phi_corr = phi_pred + phi_delta
            efield = predicted.efield + efield_from_phi_correction(grid, phi_delta)
            field = FieldState(
                phi=phi_corr,
                efield=efield,
                density=predicted.density,
                charge=predicted.charge,
            )
            return {
                "time": stage_time,
                "state": stage_f,
                "field": field,
                "phi_pred": phi_pred,
                "phi_delta": phi_delta,
                "residual_pred": field_residual(grid, predicted.charge, phi_pred),
                "residual_corr": field_residual(grid, predicted.charge, phi_corr),
            }

        alg_stage1 = algorithm_stage(step_start_time, step_start_f)
        alg_k1 = rhs_with_field(grid, params, step_start_time, step_start_f,
                                alg_stage1["field"])
        alg_f2 = step_start_f + (args.dt / 3.0) * alg_k1
        alg_stage2_time = step_start_time + args.dt / 3.0
        alg_stage2 = algorithm_stage(alg_stage2_time, alg_f2)
        alg_k2 = rhs_with_field(grid, params, alg_stage2_time, alg_f2,
                                alg_stage2["field"])
        alg_f3 = step_start_f + args.dt * ((-1.0 / 3.0) * alg_k1 + alg_k2)
        alg_stage3_time = step_start_time + 2.0 * args.dt / 3.0
        alg_stage3 = algorithm_stage(alg_stage3_time, alg_f3)
        alg_k3 = rhs_with_field(grid, params, alg_stage3_time, alg_f3,
                                alg_stage3["field"])
        alg_f4 = step_start_f + args.dt * (alg_k1 - alg_k2 + alg_k3)
        alg_stage4_time = step_start_time + args.dt
        alg_stage4 = algorithm_stage(alg_stage4_time, alg_f4)
        alg_k4 = rhs_with_field(grid, params, alg_stage4_time, alg_f4,
                                alg_stage4["field"])
        alg_endpoint_f = step_start_f + (args.dt / 8.0) * (
            alg_k1 + 3.0 * alg_k2 + 3.0 * alg_k3 + alg_k4)
        alg_endpoint = field_solve(grid, params, alg_endpoint_f)
        alg_stages = [alg_stage1, alg_stage2, alg_stage3, alg_stage4]

        def full_stage(stage_time, stage_f):
            return {
                "time": stage_time,
                "state": stage_f,
                "field": field_solve(grid, params, stage_f),
            }

        full_stage1 = full_stage(step_start_time, step_start_f)
        full_k1 = rhs_with_field(grid, params, step_start_time, step_start_f,
                                 full_stage1["field"])
        full_f2 = step_start_f + (args.dt / 3.0) * full_k1
        full_stage2 = full_stage(alg_stage2_time, full_f2)
        full_k2 = rhs_with_field(grid, params, alg_stage2_time, full_f2,
                                 full_stage2["field"])
        full_f3 = step_start_f + args.dt * ((-1.0 / 3.0) * full_k1 + full_k2)
        full_stage3 = full_stage(alg_stage3_time, full_f3)
        full_k3 = rhs_with_field(grid, params, alg_stage3_time, full_f3,
                                 full_stage3["field"])
        full_f4 = step_start_f + args.dt * (full_k1 - full_k2 + full_k3)
        full_stage4 = full_stage(alg_stage4_time, full_f4)
        full_k4 = rhs_with_field(grid, params, alg_stage4_time, full_f4,
                                 full_stage4["field"])
        full_endpoint_f = step_start_f + (args.dt / 8.0) * (
            full_k1 + 3.0 * full_k2 + 3.0 * full_k3 + full_k4)
        full_endpoint = field_solve(grid, params, full_endpoint_f)
        full_stages = [full_stage1, full_stage2, full_stage3, full_stage4]

        exact_endpoint = exact_field(grid, params, step_start_time + args.dt)
        endpoint_phi_diff = alg_endpoint.phi - full_endpoint.phi
        return {
            "step": step_number,
            "histories": step_histories,
            "start_time": step_start_time,
            "endpoint_time": step_start_time + args.dt,
            "alg_stages": alg_stages,
            "full_stages": full_stages,
            "alg_endpoint_f": alg_endpoint_f,
            "full_endpoint_f": full_endpoint_f,
            "alg_endpoint": alg_endpoint,
            "full_endpoint": full_endpoint,
            "exact_endpoint": exact_endpoint,
            "endpoint_phi_diff": endpoint_phi_diff,
            "endpoint_rel_f": (
                weighted_norm_phase(grid, alg_endpoint_f - full_endpoint_f)
                / max(weighted_norm_phase(grid, full_endpoint_f), 1.0e-300)
            ),
            "endpoint_rel_phi": (
                weighted_norm_x(grid, endpoint_phi_diff)
                / max(weighted_norm_x(grid, full_endpoint.phi), 1.0e-300)
            ),
            "stage_pred_norms": onp.asarray([
                weighted_norm_x(grid, stage["residual_pred"])
                for stage in alg_stages
            ]),
            "stage_corr_norms": onp.asarray([
                weighted_norm_x(grid, stage["residual_corr"])
                for stage in alg_stages
            ]),
        }

    plotted_steps = []
    for step_number in range(first_plotted_step, args.steps + 1):
        step_record = expand_step(step_number, time, f)
        plotted_steps.append(step_record)
        f = step_record["alg_endpoint_f"]
        time = step_record["endpoint_time"]
        endpoint = step_record["alg_endpoint"]
        append_endpoint_response_if_possible(
            grid, histories, response_basis, time, endpoint, config)
        append_histories(histories, time, endpoint)
        endpoint_times.append(time)
        endpoint_fields.append(endpoint)

    max_profile = onp.zeros(grid.nx)
    for record in plotted_steps:
        for alg_stage, full_stage in zip(record["alg_stages"], record["full_stages"]):
            max_profile = onp.maximum(
                max_profile,
                onp.abs(alg_stage["field"].phi - full_stage["field"].phi),
            )
        max_profile = onp.maximum(max_profile, onp.abs(record["endpoint_phi_diff"]))
    x_index = int(onp.argmax(max_profile))

    for record in plotted_steps:
        record["alg_stage_phi_pred_at_x"] = onp.asarray([
            stage["phi_pred"][x_index] for stage in record["alg_stages"]
        ])
        record["alg_stage_phi_corr_at_x"] = onp.asarray([
            stage["field"].phi[x_index] for stage in record["alg_stages"]
        ])
        record["full_stage_phi_at_x"] = onp.asarray([
            stage["field"].phi[x_index] for stage in record["full_stages"]
        ])
        record["alg_endpoint_phi_at_x"] = record["alg_endpoint"].phi[x_index]
        record["full_endpoint_phi_at_x"] = record["full_endpoint"].phi[x_index]
        record["exact_endpoint_phi_at_x"] = record["exact_endpoint"].phi[x_index]
        curve_times = onp.linspace(record["start_time"], record["endpoint_time"], 80)
        record["cubic_times"] = curve_times
        record["cubic_values"] = onp.asarray([
            lagrange_predict(record["histories"]["phi"], float(sample_time), 3)[x_index]
            for sample_time in curve_times
        ])

    return {
        "grid": grid,
        "dt": args.dt,
        "endpoint_times": onp.asarray(endpoint_times),
        "endpoint_phi_at_x": onp.asarray([
            field.phi[x_index] for field in endpoint_fields
        ]),
        "x_index": x_index,
        "x_value": float(grid.x[x_index]),
        "stage_c": stage_c,
        "plotted_steps": plotted_steps,
        "steps": args.steps,
        "plot_last": args.plot_last,
        "first_plotted_step": first_plotted_step,
        "basis_rank": len(response_basis.fields),
    }


def write_plot(path: str, data) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    grid = data["grid"]
    x = onp.asarray(grid.x)
    x_index = data["x_index"]
    x_value = data["x_value"]
    plotted_steps = data["plotted_steps"]

    fig = plt.figure(figsize=(13.2, 12.8), constrained_layout=True)
    grid_spec = fig.add_gridspec(4, 2, height_ratios=(1.0, 1.05, 0.9, 0.9))
    ax_time = fig.add_subplot(grid_spec[0, :])
    ax_step_fields = fig.add_subplot(grid_spec[1, 0])
    ax_step_point = fig.add_subplot(grid_spec[1, 1])
    ax_comp_shape = fig.add_subplot(grid_spec[2, 0])
    ax_comp_size = fig.add_subplot(grid_spec[2, 1])
    ax_endpoint = fig.add_subplot(grid_spec[3, 0])
    ax_residual = fig.add_subplot(grid_spec[3, 1])

    endpoint_times = data["endpoint_times"]
    endpoint_phi = data["endpoint_phi_at_x"]
    ax_time.axvspan(endpoint_times[0], endpoint_times[4], color="#d9d9d9",
                    alpha=0.35, label="full RK startup")
    plot_start_index = data["first_plotted_step"] - 1
    ax_time.axvspan(endpoint_times[4], endpoint_times[plot_start_index],
                    color="#dbe9f6",
                    alpha=0.45, label="Galerkin RK endpoints")
    ax_time.axvspan(endpoint_times[plot_start_index], endpoint_times[-1],
                    color="#f6e6cc",
                    alpha=0.50, label="plotted substeps")
    ax_time.plot(endpoint_times[:5], endpoint_phi[:5], "o", color="#4d4d4d")
    ax_time.plot(endpoint_times[4:plot_start_index + 1], endpoint_phi[4:plot_start_index + 1],
                 "o", color="#1f77b4")
    ax_time.plot(endpoint_times[plot_start_index:], endpoint_phi[plot_start_index:],
                 "s", color="#1f77b4",
                 label="Galerkin endpoints")
    for record in plotted_steps:
        ax_time.plot(record["cubic_times"], record["cubic_values"], "--",
                     color="#ff7f0e", linewidth=1.6,
                     label=("cubic extrapolation"
                            if record is plotted_steps[0] else None))
        ax_time.plot([stage["time"] for stage in record["alg_stages"]],
                     record["alg_stage_phi_corr_at_x"], "o",
                     color="#1f77b4", markersize=5,
                     label=("Galerkin substeps"
                            if record is plotted_steps[0] else None))
        ax_time.plot([stage["time"] for stage in record["full_stages"]],
                     record["full_stage_phi_at_x"], "x",
                     color="#111111", markersize=5,
                     label=("full RK substeps"
                            if record is plotted_steps[0] else None))
        ax_time.plot(record["endpoint_time"], record["full_endpoint_phi_at_x"], "s",
                     markerfacecolor="white", markeredgecolor="#111111",
                     markersize=6,
                     label=("full RK endpoint"
                            if record is plotted_steps[0] else None))
        ax_time.plot(record["endpoint_time"], record["exact_endpoint_phi_at_x"], "*",
                     color="#2ca02c", markersize=9,
                     label=("exact endpoint"
                            if record is plotted_steps[0] else None))
    ax_time.set_title(
        f"Single-point timeline through {data['steps']} steps, "
        f"x = {x_value:.3f}"
    )
    ax_time.set_xlabel("time")
    ax_time.set_ylabel("phi(x*, t)")
    ax_time.grid(True, alpha=0.25)
    ax_time.legend(fontsize="small", ncol=4)

    stage_colors = ["#4c78a8", "#f58518", "#54a24b", "#b279a2"]
    stage_labels = ["c=0", "c=1/3", "c=2/3", "c=1"]
    final_record = plotted_steps[-1]
    for index, stage in enumerate(final_record["alg_stages"]):
        ax_step_fields.plot(x, stage["field"].phi, color=stage_colors[index],
                            linewidth=1.5, label=f"Galerkin {stage_labels[index]}")
    ax_step_fields.plot(x, final_record["alg_endpoint"].phi, color="#1f77b4",
                        linewidth=2.2, label="Galerkin endpoint")
    ax_step_fields.plot(x, final_record["full_endpoint"].phi, "--", color="#111111",
                        linewidth=1.6, label="full RK endpoint")
    ax_step_fields.axvline(x_value, color="#777777", linewidth=1.0, linestyle=":")
    ax_step_fields.set_title(
        f"Step {final_record['step']} intermediate field states, "
        f"t={final_record['start_time']:.3f}->{final_record['endpoint_time']:.3f}"
    )
    ax_step_fields.set_xlabel("x")
    ax_step_fields.set_ylabel("phi")
    ax_step_fields.grid(True, alpha=0.25)
    ax_step_fields.legend(fontsize="x-small", ncol=2)

    stage_x = onp.arange(5)
    ax_step_point.plot(stage_x[:4], final_record["alg_stage_phi_pred_at_x"],
                       "o--", color="#ff7f0e", label="cubic predicted")
    ax_step_point.plot(stage_x[:4], final_record["alg_stage_phi_corr_at_x"],
                       "o-", color="#1f77b4", label="Galerkin corrected")
    ax_step_point.plot(stage_x[:4], final_record["full_stage_phi_at_x"],
                       "x-", color="#111111", label="full RK")
    ax_step_point.plot(stage_x[4], final_record["alg_endpoint_phi_at_x"], "s",
                       color="#1f77b4", markersize=7)
    ax_step_point.plot(stage_x[4], final_record["full_endpoint_phi_at_x"], "s",
                       markerfacecolor="white", markeredgecolor="#111111",
                       markersize=7)
    ax_step_point.plot(stage_x[4], final_record["exact_endpoint_phi_at_x"], "*",
                       color="#2ca02c", markersize=10, label="exact endpoint")
    ax_step_point.set_xticks(stage_x, [*stage_labels, "end"])
    ax_step_point.set_title(f"Step {final_record['step']} at x*")
    ax_step_point.set_ylabel("phi(x*)")
    ax_step_point.grid(True, alpha=0.25)
    ax_step_point.legend(fontsize="small")

    comp_max = max(
        float(onp.max(onp.abs(stage["phi_delta"])))
        for stage in final_record["alg_stages"]
    )
    comp_scale = comp_max if comp_max > 0.0 else 1.0
    for index, stage in enumerate(final_record["alg_stages"]):
        delta = stage["phi_delta"]
        axis_label = (
            f"{stage_labels[index]} "
            f"(max={onp.max(onp.abs(delta)):.2e})"
        )
        ax_comp_shape.plot(x, delta / comp_scale, color=stage_colors[index],
                           linewidth=1.6, label=axis_label)
    ax_comp_shape.axhline(0.0, color="#333333", linewidth=0.8)
    ax_comp_shape.axvline(x_value, color="#777777", linewidth=1.0,
                          linestyle=":")
    ax_comp_shape.set_title(
        f"Galerkin compensation shape, scaled by max |delta phi| = {comp_scale:.2e}"
    )
    ax_comp_shape.set_xlabel("x")
    ax_comp_shape.set_ylabel("delta_phi / max|delta_phi|")
    ax_comp_shape.grid(True, alpha=0.25)
    ax_comp_shape.legend(fontsize="x-small", ncol=2)

    magnification = 50.0
    for index, stage in enumerate(final_record["alg_stages"]):
        ax_comp_size.plot(x,
                          stage["phi_pred"] + magnification * stage["phi_delta"],
                          color=stage_colors[index],
                          linewidth=1.5,
                          label=f"{stage_labels[index]} pred + {magnification:g} delta")
    ax_comp_size.plot(x,
                      final_record["alg_stages"][-1]["phi_pred"],
                      "--",
                      color="#777777",
                      linewidth=1.3,
                      label="c=1 predicted phi")
    ax_comp_size.axvline(x_value, color="#777777", linewidth=1.0,
                         linestyle=":")
    ax_comp_size.set_title("Compensation overlaid with artificial magnification")
    ax_comp_size.set_xlabel("x")
    ax_comp_size.set_ylabel("phi_pred + scale * delta_phi")
    ax_comp_size.grid(True, alpha=0.25)
    ax_comp_size.legend(fontsize="x-small", ncol=2)

    ax_endpoint.plot(x, final_record["alg_endpoint"].phi, color="#1f77b4",
                     linewidth=1.8, label="Galerkin endpoint")
    ax_endpoint.plot(x, final_record["full_endpoint"].phi, color="#111111",
                     linewidth=1.8, label="full RK endpoint")
    ax_endpoint.plot(x, final_record["exact_endpoint"].phi, "--", color="#2ca02c",
                     linewidth=1.6, label="exact endpoint")
    ax_endpoint.axvline(x_value, color="#777777", linewidth=1.0, linestyle=":")
    ax_endpoint.set_title(
        f"Final endpoint t = {final_record['endpoint_time']:.3f}, "
        f"rel_f={final_record['endpoint_rel_f']:.2e}, "
        f"rel_phi={final_record['endpoint_rel_phi']:.2e}"
    )
    ax_endpoint.set_xlabel("x")
    ax_endpoint.set_ylabel("phi")
    ax_endpoint.grid(True, alpha=0.25)
    ax_endpoint.legend(fontsize="small")

    bar_width = 0.38
    labels = []
    pred_values = []
    corr_values = []
    for record in plotted_steps:
        for index, label in enumerate(stage_labels):
            labels.append(f"{record['step']}:{label}")
            pred_values.append(record["stage_pred_norms"][index])
            corr_values.append(record["stage_corr_norms"][index])
    bar_x = onp.arange(len(labels))
    ax_residual.bar(bar_x - 0.5 * bar_width, pred_values, bar_width,
                    color="#ffbf79", label="before correction")
    ax_residual.bar(bar_x + 0.5 * bar_width, corr_values, bar_width,
                    color="#1f77b4", label="after correction")
    ax_residual.set_yscale("log")
    ax_residual.set_xticks(bar_x, labels, rotation=30, ha="right")
    ax_residual.set_title("Poisson residual norms at plotted substeps")
    ax_residual.set_ylabel("||q_stage - L phi||_x")
    ax_residual.grid(True, axis="y", which="both", alpha=0.25)
    ax_residual.legend(fontsize="small")

    fig.suptitle(
        f"Vlasov-Poisson MMS: {data['steps']} steps, "
        f"last {data['plot_last']} step(s) expanded "
        f"(dt={data['dt']}, response rank={data['basis_rank']})"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    data = generate_data(args)
    write_plot(args.output, data)
    print(args.output)
    print(f"x_index={data['x_index']} x={data['x_value']:.12g}")
    print(f"response_rank={data['basis_rank']}")
    for record in data["plotted_steps"]:
        print(f"step={record['step']} start_time={record['start_time']:.12g} "
              f"endpoint_time={record['endpoint_time']:.12g}")
        print("  residual_pred="
              + ",".join(f"{value:.6e}" for value in record["stage_pred_norms"]))
        print("  residual_corr="
              + ",".join(f"{value:.6e}" for value in record["stage_corr_norms"]))
        print(f"  endpoint_rel_f_vs_full={record['endpoint_rel_f']:.12e}")
        print(f"  endpoint_rel_phi_vs_full={record['endpoint_rel_phi']:.12e}")


if __name__ == "__main__":
    main()
