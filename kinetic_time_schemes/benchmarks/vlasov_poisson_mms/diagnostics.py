"""Convergence and long-time diagnostics for the Vlasov-Poisson MMS."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict
from types import SimpleNamespace

import numpy as np

from .schemes import run_case


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib
    matplotlib.use("Agg")


def parse_float_list(value: str) -> list[float]:
    return [float(item) for item in value.split(",") if item.strip()]


def case_args(args: argparse.Namespace, dt: float, tfinal: float) -> SimpleNamespace:
    return SimpleNamespace(
        nx=args.nx,
        nv=args.nv,
        vmax=args.vmax,
        dt=dt,
        tfinal=tfinal,
        predictor=args.predictor,
        startup=args.startup,
        methods=args.methods,
        force_coupling=args.force_coupling,
        density_amp=args.density_amp,
        flow_amp=args.flow_amp,
        temp_amp=args.temp_amp,
        ripple_amp=args.ripple_amp,
        subspace_rank=args.subspace_rank,
        subspace_ridge=args.subspace_ridge,
        subspace_tolerance=args.subspace_tolerance,
        subspace_theta=args.subspace_theta,
        stable_rel_max=args.stable_rel_max,
    )


def convergence_scan(args: argparse.Namespace) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for dt in parse_float_list(args.dts):
        results = run_case(case_args(args, dt, args.tfinal))
        for result in results:
            records.append({"dt": dt, **asdict(result)})
    return records


def long_time_scan(args: argparse.Namespace) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    steps = round(args.long_tfinal / args.long_dt)
    if abs(steps * args.long_dt - args.long_tfinal) > 1.0e-12:
        raise ValueError("long-tfinal must be an integer multiple of long-dt")
    stride = max(1, args.record_every)
    output_steps = list(range(stride, steps + 1, stride))
    if output_steps[-1] != steps:
        output_steps.append(steps)
    for step in output_steps:
        time = step * args.long_dt
        results = run_case(case_args(args, args.long_dt, time))
        for result in results:
            records.append({"time": time, **asdict(result)})
    return records


def plot_convergence(path: str, records: list[dict[str, object]]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    methods = list(dict.fromkeys(str(record["method"]) for record in records))
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), constrained_layout=True)
    slope_text = [[], []]
    for method_index, method in enumerate(methods):
        subset = [record for record in records if record["method"] == method]
        subset = sorted(subset, key=lambda record: float(record["dt"]))
        dts = np.asarray([record["dt"] for record in subset], dtype=float)
        rel_f = np.asarray([record["rel_f"] for record in subset], dtype=float)
        rel_e = np.asarray([record["rel_efield"] for record in subset], dtype=float)
        axes[0].loglog(dts, rel_f, "o-", label=method)
        axes[1].loglog(dts, rel_e, "o-", label=method)

        valid = (rel_f > 0.0) & np.isfinite(rel_f)
        if int(np.sum(valid)) >= 2:
            slope = np.polyfit(np.log(dts[valid]), np.log(rel_f[valid]), 1)[0]
            slope_text[0].append(f"{method}: {slope:.2f}")
        valid = (rel_e > 0.0) & np.isfinite(rel_e)
        if int(np.sum(valid)) >= 2:
            slope = np.polyfit(np.log(dts[valid]), np.log(rel_e[valid]), 1)[0]
            slope_text[1].append(f"{method}: {slope:.2f}")

    for axis, text in zip(axes, slope_text):
        axis.text(0.03, 0.04,
                  "order\n" + "\n".join(text),
                  transform=axis.transAxes,
                  fontsize=8,
                  va="bottom",
                  ha="left",
                  bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.85})

    for axis, ylabel in zip(axes, ("relative f error", "relative E error")):
        axis.invert_xaxis()
        axis.set_xlabel("dt")
        axis.set_ylabel(ylabel)
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize="small")
    fig.savefig(path, dpi=180)


def plot_long_time(path: str, records: list[dict[str, object]]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    methods = list(dict.fromkeys(str(record["method"]) for record in records))
    fig, axes = plt.subplots(2, 1, figsize=(9.5, 6.6), sharex=True,
                             constrained_layout=True)
    for method in methods:
        subset = [record for record in records if record["method"] == method]
        subset = sorted(subset, key=lambda record: float(record["time"]))
        times = np.asarray([record["time"] for record in subset], dtype=float)
        rel_f = np.asarray([
            record["rel_f"] if record["stable"] else np.nan
            for record in subset
        ], dtype=float)
        rel_e = np.asarray([
            record["rel_efield"] if record["stable"] else np.nan
            for record in subset
        ], dtype=float)
        axes[0].semilogy(times, rel_f, "o-", label=method, markersize=3)
        axes[1].semilogy(times, rel_e, "o-", label=method, markersize=3)
    axes[0].set_ylabel("relative f error")
    axes[1].set_ylabel("relative E error")
    axes[1].set_xlabel("time")
    for axis in axes:
        axis.grid(True, which="both", alpha=0.25)
        axis.legend(fontsize="small")
    fig.savefig(path, dpi=180)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=24)
    parser.add_argument("--nv", type=int, default=36)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--methods", type=str, default="galerkin,full,cubic,am4")
    parser.add_argument("--predictor", choices=("constant", "linear", "quadratic", "cubic"),
                        default="cubic")
    parser.add_argument("--startup", choices=("exact", "bootstrap"), default="exact")
    parser.add_argument("--force-coupling", type=float, default=1.0)
    parser.add_argument("--density-amp", type=float, default=0.32)
    parser.add_argument("--flow-amp", type=float, default=0.42)
    parser.add_argument("--temp-amp", type=float, default=0.28)
    parser.add_argument("--ripple-amp", type=float, default=0.18)
    parser.add_argument("--subspace-rank", type=int, default=4)
    parser.add_argument("--subspace-ridge", type=float, default=1.0e-10)
    parser.add_argument("--subspace-tolerance", type=float, default=1.0e-12)
    parser.add_argument("--subspace-theta", type=float, default=1.0)
    parser.add_argument("--stable-rel-max", type=float, default=1.0e2)
    parser.add_argument("--dts", type=str, default="0.096,0.048,0.024,0.012")
    parser.add_argument("--tfinal", type=float, default=0.384)
    parser.add_argument("--long-dt", type=float, default=0.024)
    parser.add_argument("--long-tfinal", type=float, default=10.0)
    parser.add_argument("--record-every", type=int, default=25)
    parser.add_argument("--output", type=str, default="")
    parser.add_argument("--convergence-plot", type=str, default="")
    parser.add_argument("--long-time-plot", type=str, default="")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    convergence = convergence_scan(args)
    long_time = long_time_scan(args)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump({"convergence": convergence, "long_time": long_time},
                      handle,
                      indent=2)
    if args.convergence_plot:
        plot_convergence(args.convergence_plot, convergence)
    if args.long_time_plot:
        plot_long_time(args.long_time_plot, long_time)
    print(f"convergence records: {len(convergence)}")
    print(f"long-time records: {len(long_time)}")


if __name__ == "__main__":
    main()
