"""Plot endpoint full-RK, RK-Galerkin, and exact Vlasov-Poisson MMS states."""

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
    relative_l2,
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
        "vlasov_poisson_endpoint_comparison_dt006_steps100.png",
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


def run_full(grid, params: ModelParams, args: argparse.Namespace):
    f, _ = exact_distribution_and_dt(grid, params, 0.0)
    time = 0.0

    def full_field(_stage_time, stage_f):
        return field_solve(grid, params, stage_f)

    for _step in range(args.steps):
        f = rk4_step_with_field_function(grid, params, time, f, args.dt, full_field)
        time += args.dt
    return f, field_solve(grid, params, f)


def run_galerkin_with_full_startup(grid, params: ModelParams, args: argparse.Namespace):
    if args.startup_steps < 4:
        raise ValueError("--startup-steps must be at least 4 for cubic prediction")
    if args.startup_steps > args.steps:
        raise ValueError("--startup-steps must not exceed --steps")

    config = default_config(args)
    f, _ = exact_distribution_and_dt(grid, params, 0.0)
    time = 0.0
    histories = {"phi": [], "charge": []}
    response_basis = ResponseBasis(fields=[], sources=[])

    endpoint = field_solve(grid, params, f)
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

    return f, field_solve(grid, params, f)


def diagnostics(grid, f, field, f_exact, field_exact) -> dict[str, float]:
    return {
        "rel_f": relative_l2(f - f_exact, f_exact, (grid.dx, grid.dv)),
        "rel_density": relative_l2(
            field.density - field_exact.density, field_exact.density, grid.dx),
        "rel_phi": relative_l2(field.phi - field_exact.phi,
                               field_exact.phi,
                               grid.dx),
        "rel_efield": relative_l2(field.efield - field_exact.efield,
                                  field_exact.efield,
                                  grid.dx),
    }


def write_plot(path: str, args: argparse.Namespace, data: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    grid = data["grid"]
    x = onp.asarray(grid.x)
    extent = (0.0, 2.0 * onp.pi, -args.vmax, args.vmax)
    f_values = [data["f_exact"], data["f_full"], data["f_galerkin"]]
    f_min = min(float(onp.min(value)) for value in f_values)
    f_max = max(float(onp.max(value)) for value in f_values)
    err_full = data["f_full"] - data["f_exact"]
    err_galerkin = data["f_galerkin"] - data["f_exact"]
    err_abs = max(float(onp.max(onp.abs(err_full))),
                  float(onp.max(onp.abs(err_galerkin))),
                  1.0e-16)

    fig = plt.figure(figsize=(13.2, 8.8), constrained_layout=True)
    grid_spec = fig.add_gridspec(2, 3, height_ratios=(1.0, 0.95))
    ax_exact = fig.add_subplot(grid_spec[0, 0])
    ax_full = fig.add_subplot(grid_spec[0, 1])
    ax_galerkin = fig.add_subplot(grid_spec[0, 2])
    ax_full_err = fig.add_subplot(grid_spec[1, 0])
    ax_galerkin_err = fig.add_subplot(grid_spec[1, 1])
    ax_phi = fig.add_subplot(grid_spec[1, 2])

    image = ax_exact.imshow(data["f_exact"].T,
                            origin="lower",
                            aspect="auto",
                            extent=extent,
                            vmin=f_min,
                            vmax=f_max,
                            cmap="magma")
    ax_full.imshow(data["f_full"].T,
                   origin="lower",
                   aspect="auto",
                   extent=extent,
                   vmin=f_min,
                   vmax=f_max,
                   cmap="magma")
    ax_galerkin.imshow(data["f_galerkin"].T,
                       origin="lower",
                       aspect="auto",
                       extent=extent,
                       vmin=f_min,
                       vmax=f_max,
                       cmap="magma")
    fig.colorbar(image, ax=[ax_exact, ax_full, ax_galerkin],
                 shrink=0.86,
                 label="f(x,v)")

    err_image = ax_full_err.imshow(err_full.T,
                                   origin="lower",
                                   aspect="auto",
                                   extent=extent,
                                   vmin=-err_abs,
                                   vmax=err_abs,
                                   cmap="coolwarm")
    ax_galerkin_err.imshow(err_galerkin.T,
                           origin="lower",
                           aspect="auto",
                           extent=extent,
                           vmin=-err_abs,
                           vmax=err_abs,
                           cmap="coolwarm")
    fig.colorbar(err_image, ax=[ax_full_err, ax_galerkin_err],
                 shrink=0.86,
                 label="f error")

    ax_exact.set_title("MMS exact f")
    ax_full.set_title(
        f"full RK4 f\nrel_f={data['full_diag']['rel_f']:.2e}")
    ax_galerkin.set_title(
        f"RK-Galerkin f\nrel_f={data['galerkin_diag']['rel_f']:.2e}")
    ax_full_err.set_title(
        f"full RK4 - exact\nrel_phi={data['full_diag']['rel_phi']:.2e}")
    ax_galerkin_err.set_title(
        "RK-Galerkin - exact\n"
        f"rel_phi={data['galerkin_diag']['rel_phi']:.2e}")

    for axis in (ax_exact, ax_full, ax_galerkin, ax_full_err, ax_galerkin_err):
        axis.set_xlabel("x")
        axis.set_ylabel("v")

    ax_phi.plot(x, data["field_exact"].phi, color="#111111", label="exact")
    ax_phi.plot(x, data["field_full"].phi, "--", color="#4c78a8",
                label="full RK4")
    ax_phi.plot(x, data["field_galerkin"].phi, ":", color="#f58518",
                linewidth=2.0, label="RK-Galerkin")
    ax_phi.set_title("Potential phi(x) at endpoint")
    ax_phi.set_xlabel("x")
    ax_phi.set_ylabel("phi")
    ax_phi.grid(True, alpha=0.25)
    ax_phi.legend(fontsize="small")

    fig.suptitle(
        f"Vlasov-Poisson MMS endpoint comparison, "
        f"dt={args.dt}, steps={args.steps}, t={args.dt * args.steps:.3f}"
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    grid = make_grid(args.nx, args.nv, args.vmax)
    params = default_params(args)
    final_time = args.steps * args.dt
    f_exact, _ = exact_distribution_and_dt(grid, params, final_time)
    field_exact = exact_field(grid, params, final_time)
    f_full, field_full = run_full(grid, params, args)
    f_galerkin, field_galerkin = run_galerkin_with_full_startup(
        grid, params, args)
    data = {
        "grid": grid,
        "f_exact": f_exact,
        "field_exact": field_exact,
        "f_full": f_full,
        "field_full": field_full,
        "f_galerkin": f_galerkin,
        "field_galerkin": field_galerkin,
        "full_diag": diagnostics(grid, f_full, field_full, f_exact, field_exact),
        "galerkin_diag": diagnostics(
            grid, f_galerkin, field_galerkin, f_exact, field_exact),
    }
    write_plot(args.output, args, data)
    print(args.output)
    for method, diag in (("full", data["full_diag"]),
                         ("galerkin", data["galerkin_diag"])):
        print(
            f"{method} rel_f={diag['rel_f']:.12e} "
            f"rel_density={diag['rel_density']:.12e} "
            f"rel_phi={diag['rel_phi']:.12e} "
            f"rel_efield={diag['rel_efield']:.12e}"
        )


if __name__ == "__main__":
    main()
