"""Run full RK4 and rank-limited RK-Galerkin on the analytic turbulence MMS."""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as onp

from ...array_backend import np
from ...history import lagrange_predict
from ...mms.vlasov_poisson.problem import (
    FieldState,
    derivative_v,
    derivative_x,
    density,
    field_from_phi,
    make_grid,
    poisson_solve,
    relative_l2,
)
from .analytic_turbulence_mms import (
    build_modes,
    build_parser as build_mms_parser,
    distribution,
)
from .responses import (
    append_response_pair,
    efield_from_phi_correction,
    residual_minimizing_poisson_correction,
)
from .schemes import append_histories, rk4_step_with_field_function
from .types import ResponseBasis, RunConfig


@dataclass
class MethodResult:
    method: str
    dt: float
    steps: int
    field_solves: int
    rel_f: float
    rel_density: float
    rel_phi: float
    rel_efield: float


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def build_parser() -> argparse.ArgumentParser:
    mms_defaults = build_mms_parser().parse_args([])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=64)
    parser.add_argument("--nv", type=int, default=64)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--dt", type=float, default=0.006)
    parser.add_argument("--tfinal", type=float, default=0.3)
    parser.add_argument("--kmax", type=int, default=16)
    parser.add_argument("--time-modes", type=int, default=mms_defaults.time_modes)
    parser.add_argument("--spectral-slope", type=float, default=mms_defaults.spectral_slope)
    parser.add_argument("--amp-mod", type=float, default=mms_defaults.amp_mod)
    parser.add_argument("--phase-mod", type=float, default=mms_defaults.phase_mod)
    parser.add_argument("--density-amp", type=float, default=mms_defaults.density_amp)
    parser.add_argument("--flow-amp", type=float, default=mms_defaults.flow_amp)
    parser.add_argument("--temp-amp", type=float, default=mms_defaults.temp_amp)
    parser.add_argument("--ripple-amp", type=float, default=mms_defaults.ripple_amp)
    parser.add_argument("--seed", type=int, default=mms_defaults.seed)
    parser.add_argument("--force-coupling", type=float, default=1.0)
    parser.add_argument("--methods", type=str, default="full,galerkin")
    parser.add_argument("--startup-steps", type=int, default=4)
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--subspace-ridge", type=float, default=1.0e-10)
    parser.add_argument("--subspace-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--subspace-theta", type=float, default=1.0)
    parser.add_argument("--source-dt", type=float, default=1.0e-5)
    parser.add_argument(
        "--output",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "analytic_turbulence_mms_rk_results.json",
    )
    parser.add_argument(
        "--plot",
        type=str,
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "analytic_turbulence_mms_rk_errors.png",
    )
    return parser


def mms_args(args: argparse.Namespace) -> argparse.Namespace:
    base = build_mms_parser().parse_args([])
    for name in (
        "nx",
        "nv",
        "vmax",
        "kmax",
        "time_modes",
        "spectral_slope",
        "amp_mod",
        "phase_mod",
        "density_amp",
        "flow_amp",
        "temp_amp",
        "ripple_amp",
        "seed",
    ):
        setattr(base, name, getattr(args, name))
    return base


def exact_distribution(grid, args: argparse.Namespace, modes, time: float):
    return distribution(grid, time, args, modes)


def exact_distribution_and_dt(grid,
                              args: argparse.Namespace,
                              modes,
                              time: float,
                              source_dt: float):
    step = source_dt
    f_m2 = exact_distribution(grid, args, modes, time - 2.0 * step)
    f_m1 = exact_distribution(grid, args, modes, time - step)
    f_p1 = exact_distribution(grid, args, modes, time + step)
    f_p2 = exact_distribution(grid, args, modes, time + 2.0 * step)
    f = exact_distribution(grid, args, modes, time)
    f_t = (f_m2 - 8.0 * f_m1 + 8.0 * f_p1 - f_p2) / (12.0 * step)
    return f, f_t


def solve_field(grid, f) -> FieldState:
    rho = density(grid, f)
    charge = rho - np.mean(rho)
    phi = poisson_solve(grid, charge)
    efield = -derivative_x(grid, phi)
    return FieldState(phi=phi, efield=efield, density=rho, charge=charge)


def exact_field(grid, args: argparse.Namespace, modes, time: float) -> FieldState:
    return solve_field(grid, exact_distribution(grid, args, modes, time))


def mms_source(grid,
               args: argparse.Namespace,
               modes,
               time: float,
               source_dt: float):
    f, f_t = exact_distribution_and_dt(grid, args, modes, time, source_dt)
    field = solve_field(grid, f)
    return (
        f_t
        + grid.v[None, :] * derivative_x(grid, f)
        + args.force_coupling * field.efield[:, None] * derivative_v(grid, f)
    )


def rhs_with_field(grid,
                   args: argparse.Namespace,
                   modes,
                   time: float,
                   f,
                   field: FieldState,
                   source_dt: float):
    return (
        -grid.v[None, :] * derivative_x(grid, f)
        -args.force_coupling * field.efield[:, None] * derivative_v(grid, f)
        + mms_source(grid, args, modes, time, source_dt)
    )


def rk38_step(grid,
              args: argparse.Namespace,
              modes,
              time: float,
              f,
              dt: float,
              field_at,
              source_dt: float):
    field1 = field_at(time, f)
    k1 = rhs_with_field(grid, args, modes, time, f, field1, source_dt)
    t2 = time + dt / 3.0
    f2 = f + (dt / 3.0) * k1
    field2 = field_at(t2, f2)
    k2 = rhs_with_field(grid, args, modes, t2, f2, field2, source_dt)
    t3 = time + 2.0 * dt / 3.0
    f3 = f + dt * ((-1.0 / 3.0) * k1 + k2)
    field3 = field_at(t3, f3)
    k3 = rhs_with_field(grid, args, modes, t3, f3, field3, source_dt)
    t4 = time + dt
    f4 = f + dt * (k1 - k2 + k3)
    field4 = field_at(t4, f4)
    k4 = rhs_with_field(grid, args, modes, t4, f4, field4, source_dt)
    return f + (dt / 8.0) * (k1 + 3.0 * k2 + 3.0 * k3 + k4)


def result(grid,
           args: argparse.Namespace,
           modes,
           method: str,
           steps: int,
           f,
           field_solves: int) -> MethodResult:
    final_time = args.dt * steps
    f_exact = exact_distribution(grid, args, modes, final_time)
    field_exact = solve_field(grid, f_exact)
    field = solve_field(grid, f)
    return MethodResult(
        method=method,
        dt=args.dt,
        steps=steps,
        field_solves=field_solves,
        rel_f=relative_l2(f - f_exact, f_exact, (grid.dx, grid.dv)),
        rel_density=relative_l2(field.density - field_exact.density,
                                field_exact.density,
                                grid.dx),
        rel_phi=relative_l2(field.phi - field_exact.phi,
                            field_exact.phi,
                            grid.dx),
        rel_efield=relative_l2(field.efield - field_exact.efield,
                               field_exact.efield,
                               grid.dx),
    )


def run_full(grid, args: argparse.Namespace, modes) -> MethodResult:
    steps = round(args.tfinal / args.dt)
    f, _ = exact_distribution_and_dt(grid, args, modes, 0.0, args.source_dt)
    field_solves = 0

    def full_field(_stage_time, stage_f):
        nonlocal field_solves
        field_solves += 1
        return solve_field(grid, stage_f)

    time = 0.0
    for _step in range(steps):
        f = rk38_step(grid, args, modes, time, f, args.dt, full_field,
                      args.source_dt)
        time += args.dt
    return result(grid, args, modes, "full-rk4", steps, f, field_solves)


def run_galerkin(grid, args: argparse.Namespace, modes) -> MethodResult:
    steps = round(args.tfinal / args.dt)
    if args.startup_steps < 4:
        raise ValueError("--startup-steps must be at least 4")
    f, _ = exact_distribution_and_dt(grid, args, modes, 0.0, args.source_dt)
    time = 0.0
    field_solves = 0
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

    endpoint = solve_field(grid, f)
    field_solves += 1
    append_histories(histories, time, endpoint)

    def full_field(_stage_time, stage_f):
        nonlocal field_solves
        field_solves += 1
        return solve_field(grid, stage_f)

    for _step in range(1, min(args.startup_steps, steps) + 1):
        f = rk38_step(grid, args, modes, time, f, args.dt, full_field,
                      args.source_dt)
        time += args.dt
        endpoint = solve_field(grid, f)
        field_solves += 1
        if len(histories["phi"]) >= 4:
            phi_pred = lagrange_predict(histories["phi"], time, 3)
            charge_pred = lagrange_predict(histories["charge"], time, 3)
            append_response_pair(grid,
                                 response_basis,
                                 endpoint.phi - phi_pred,
                                 endpoint.charge - charge_pred,
                                 config)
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
        return FieldState(phi=phi,
                          efield=efield,
                          density=predicted.density,
                          charge=predicted.charge)

    for _step in range(args.startup_steps + 1, steps + 1):
        f = rk38_step(grid, args, modes, time, f, args.dt, corrected_field,
                      args.source_dt)
        time += args.dt
        endpoint = solve_field(grid, f)
        field_solves += 1
        phi_pred = lagrange_predict(histories["phi"], time, 3)
        charge_pred = lagrange_predict(histories["charge"], time, 3)
        append_response_pair(grid,
                             response_basis,
                             endpoint.phi - phi_pred,
                             endpoint.charge - charge_pred,
                             config)
        append_histories(histories, time, endpoint)

    return result(grid,
                  args,
                  modes,
                  f"galerkin-rank{args.subspace_rank}",
                  steps,
                  f,
                  field_solves)


def write_plot(path: str, results: list[MethodResult]) -> None:
    if not path:
        return
    configure_matplotlib()
    import matplotlib.pyplot as plt

    labels = [item.method for item in results]
    metrics = ["rel_f", "rel_density", "rel_phi", "rel_efield"]
    values = onp.asarray([[getattr(item, metric) for item in results]
                          for metric in metrics])
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.1), constrained_layout=True)
    x = onp.arange(len(labels))
    width = 0.18
    for index, metric in enumerate(metrics):
        axes[0].bar(x + (index - 1.5) * width,
                    values[index],
                    width,
                    label=metric)
    axes[0].set_yscale("log")
    axes[0].set_xticks(x, labels)
    axes[0].set_ylabel("relative endpoint error")
    axes[0].grid(True, axis="y", which="both", alpha=0.25)
    axes[0].legend(fontsize="small")
    axes[1].bar(labels, [item.field_solves for item in results], color="#4c78a8")
    axes[1].set_ylabel("Poisson solves")
    axes[1].grid(True, axis="y", alpha=0.25)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    steps = round(args.tfinal / args.dt)
    if abs(steps * args.dt - args.tfinal) > 1.0e-12:
        raise ValueError("--tfinal must be an integer multiple of --dt")
    grid = make_grid(args.nx, args.nv, args.vmax)
    exact_args = mms_args(args)
    modes = build_modes(exact_args)
    runners = {
        "full": run_full,
        "galerkin": run_galerkin,
    }
    results = []
    for method in args.methods.split(","):
        method = method.strip()
        if not method:
            continue
        if method not in runners:
            raise ValueError(f"unknown method: {method}")
        results.append(runners[method](grid, args, modes))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump([asdict(item) for item in results], handle, indent=2)
    write_plot(args.plot, results)
    print("method              rel_f        rel_n        rel_phi      rel_E        solves")
    print("-------------------------------------------------------------------------------")
    for item in results:
        print(f"{item.method:18s} "
              f"{item.rel_f:11.3e} "
              f"{item.rel_density:11.3e} "
              f"{item.rel_phi:11.3e} "
              f"{item.rel_efield:11.3e} "
              f"{item.field_solves:7d}")
    if args.output:
        print(args.output)
    if args.plot:
        print(args.plot)


if __name__ == "__main__":
    main()
