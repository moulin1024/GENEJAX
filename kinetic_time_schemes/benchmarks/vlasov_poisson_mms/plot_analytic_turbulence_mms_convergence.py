"""Convergence plot for analytic turbulence MMS RK4 comparisons."""

from __future__ import annotations

import argparse
import copy
import json
from dataclasses import asdict

import numpy as onp

from ...mms.vlasov_poisson.problem import make_grid
from .analytic_turbulence_mms import build_modes
from .run_analytic_turbulence_mms import (
    MethodResult,
    build_parser as build_run_parser,
    configure_matplotlib,
    mms_args,
    run_full,
    run_galerkin,
)


def build_parser() -> argparse.ArgumentParser:
    defaults = build_run_parser().parse_args([])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=128)
    parser.add_argument("--nv", type=int, default=64)
    parser.add_argument("--vmax", type=float, default=defaults.vmax)
    parser.add_argument("--tfinal", type=float, default=2.0)
    parser.add_argument("--kmax", type=int, default=32)
    parser.add_argument("--time-modes", type=int, default=defaults.time_modes)
    parser.add_argument("--spectral-slope", type=float, default=defaults.spectral_slope)
    parser.add_argument("--amp-mod", type=float, default=defaults.amp_mod)
    parser.add_argument("--phase-mod", type=float, default=defaults.phase_mod)
    parser.add_argument("--density-amp", type=float, default=defaults.density_amp)
    parser.add_argument("--flow-amp", type=float, default=defaults.flow_amp)
    parser.add_argument("--temp-amp", type=float, default=defaults.temp_amp)
    parser.add_argument("--ripple-amp", type=float, default=defaults.ripple_amp)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--force-coupling", type=float, default=defaults.force_coupling)
    parser.add_argument("--dt-values", type=str, default="0.08,0.04,0.02,0.01")
    parser.add_argument("--startup-steps", type=int, default=defaults.startup_steps)
    parser.add_argument("--subspace-rank", type=int, default=defaults.subspace_rank)
    parser.add_argument("--subspace-ridge", type=float, default=defaults.subspace_ridge)
    parser.add_argument("--subspace-tolerance", type=float,
                        default=defaults.subspace_tolerance)
    parser.add_argument("--subspace-theta", type=float, default=defaults.subspace_theta)
    parser.add_argument("--source-dt", type=float, default=defaults.source_dt)
    parser.add_argument(
        "--output",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "analytic_turbulence_mms_convergence_nx128_k32_t2.json",
    )
    parser.add_argument(
        "--plot",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "analytic_turbulence_mms_convergence_nx128_k32_t2.png",
    )
    return parser


def parse_dt_values(value: str) -> list[float]:
    dts = [float(item.strip()) for item in value.split(",") if item.strip()]
    if not dts:
        raise ValueError("--dt-values must contain at least one value")
    return sorted(dts, reverse=True)


def validate_steps(tfinal: float, dt: float) -> int:
    steps = round(tfinal / dt)
    if abs(steps * dt - tfinal) > 1.0e-11:
        raise ValueError(f"tfinal={tfinal} is not an integer multiple of dt={dt}")
    return steps


def run_one_dt(grid, base_args: argparse.Namespace, modes, dt: float
               ) -> list[MethodResult]:
    args = copy.copy(base_args)
    args.dt = dt
    validate_steps(args.tfinal, args.dt)
    print(f"dt={dt:g}: running full RK4", flush=True)
    full = run_full(grid, args, modes)
    print(f"dt={dt:g}: running RK4-Galerkin rank {args.subspace_rank}",
          flush=True)
    galerkin = run_galerkin(grid, args, modes)
    return [full, galerkin]


def estimate_order(records: list[dict], method: str, metric: str) -> float:
    subset = [record for record in records if record["method"] == method]
    subset = sorted(subset, key=lambda item: item["dt"])
    dts = onp.asarray([item["dt"] for item in subset], dtype=float)
    errors = onp.asarray([item[metric] for item in subset], dtype=float)
    valid = onp.isfinite(errors) & (errors > 0.0)
    if onp.count_nonzero(valid) < 2:
        return float("nan")
    return float(onp.polyfit(onp.log(dts[valid]), onp.log(errors[valid]), 1)[0])


def add_order_reference(axis, dts, errors, order: float, label: str) -> None:
    valid = onp.isfinite(errors) & (errors > 0.0)
    if onp.count_nonzero(valid) == 0:
        return
    anchor_dt = onp.min(dts[valid])
    anchor_error = errors[valid][onp.argmin(dts[valid])]
    reference = anchor_error * (dts / anchor_dt) ** order
    axis.loglog(dts, reference, ":", color="#777777", linewidth=1.2,
                label=label)


def write_plot(path: str, records: list[dict], args: argparse.Namespace) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    methods = ["full-rk4", f"galerkin-rank{args.subspace_rank}"]
    colors = {
        "full-rk4": "#4c78a8",
        f"galerkin-rank{args.subspace_rank}": "#f58518",
    }
    labels = {
        "full-rk4": "full RK4",
        f"galerkin-rank{args.subspace_rank}": f"RK4-Galerkin rank {args.subspace_rank}",
    }

    fig, axes = plt.subplots(2, 1, figsize=(8.6, 9.4), constrained_layout=True)
    metric_sets = [
        (axes[0], [("rel_f", r"$f$"), ("rel_density", r"$n$")],
         "Distribution and density errors"),
        (axes[1], [("rel_phi", r"$\phi$"), ("rel_efield", r"$E$")],
         "Field errors"),
    ]

    for axis, metrics, title in metric_sets:
        for method in methods:
            subset = sorted(
                [record for record in records if record["method"] == method],
                key=lambda item: item["dt"],
                reverse=True,
            )
            dts = onp.asarray([record["dt"] for record in subset], dtype=float)
            for metric, metric_label in metrics:
                errors = onp.asarray([record[metric] for record in subset],
                                     dtype=float)
                linestyle = "-" if metric == metrics[0][0] else "--"
                axis.loglog(dts, errors, "o" + linestyle,
                            color=colors[method], linewidth=1.5,
                            label=f"{labels[method]} {metric_label}")
        full_subset = sorted(
            [record for record in records if record["method"] == "full-rk4"],
            key=lambda item: item["dt"],
            reverse=True,
        )
        dts = onp.asarray([record["dt"] for record in full_subset], dtype=float)
        errors = onp.asarray([record[metrics[0][0]] for record in full_subset],
                             dtype=float)
        add_order_reference(axis, dts, errors, 4.0, r"$O(\Delta t^4)$")
        axis.invert_xaxis()
        axis.set_xlabel(r"$\Delta t$")
        axis.set_ylabel("relative endpoint error")
        axis.set_title(title)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize="small")

    orders = []
    for method in methods:
        orders.append(
            f"{labels[method]}: "
            f"p_f={estimate_order(records, method, 'rel_f'):.2f}, "
            f"p_phi={estimate_order(records, method, 'rel_phi'):.2f}"
        )
    fig.suptitle(
        "Analytic turbulence MMS convergence\n"
        + rf"$N_x={args.nx}$, $N_v={args.nv}$, $k_{{max}}={args.kmax}$, "
        + rf"$T={args.tfinal}$"
        + "\n"
        + " | ".join(orders),
        fontsize=11,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = build_parser().parse_args()
    dt_values = parse_dt_values(args.dt_values)
    for dt in dt_values:
        validate_steps(args.tfinal, dt)

    grid = make_grid(args.nx, args.nv, args.vmax)
    exact_args = mms_args(args)
    modes = build_modes(exact_args)

    records = []
    for index, dt in enumerate(dt_values, start=1):
        print(f"[{index}/{len(dt_values)}] dt={dt:g}", flush=True)
        for result in run_one_dt(grid, args, modes, dt):
            record = asdict(result)
            records.append(record)
            print(
                f"    {result.method:16s} rel_f={result.rel_f:.3e} "
                f"rel_phi={result.rel_phi:.3e} solves={result.field_solves}",
                flush=True,
            )

    payload = {
        "config": {
            "nx": args.nx,
            "nv": args.nv,
            "vmax": args.vmax,
            "tfinal": args.tfinal,
            "kmax": args.kmax,
            "dt_values": dt_values,
            "subspace_rank": args.subspace_rank,
            "source_dt": args.source_dt,
        },
        "records": records,
    }
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
    if args.plot:
        write_plot(args.plot, records, args)

    print(args.output)
    print(args.plot)


if __name__ == "__main__":
    main()
