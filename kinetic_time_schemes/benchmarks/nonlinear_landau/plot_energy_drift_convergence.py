"""Plot energy-drift convergence from nonlinear Landau run outputs."""

from __future__ import annotations

import argparse
import json
import os
import tempfile

import numpy as onp


METHOD_LABELS = {
    "full_rk4": "full RK4",
    "pure_prediction": "pure prediction",
    "rk4_galerkin": "RK4-Galerkin",
}


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def load_result(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def energy_drift(records: list[dict], metric: str) -> float | None:
    if not records:
        return None
    energies = onp.asarray([item["total_energy"] for item in records],
                           dtype=float)
    drift = onp.abs(energies - energies[0])
    if metric == "final":
        return float(drift[-1])
    if metric == "max":
        return float(onp.max(drift))
    raise ValueError(f"unsupported metric: {metric}")


def collect(inputs: list[str], methods: list[str], metric: str) -> dict:
    rows = []
    for path in inputs:
        payload = load_result(path)
        config = payload["config"]
        row = {
            "path": path,
            "dt": float(config["dt"]),
            "tfinal": float(config["tfinal"]),
        }
        for method in methods:
            row[method] = energy_drift(payload.get(method, []), metric)
        rows.append(row)
    rows.sort(key=lambda item: item["dt"])
    return {"methods": methods, "rows": rows}


def fit_order(dt: onp.ndarray, error: onp.ndarray) -> float | None:
    mask = (dt > 0.0) & (error > 0.0) & onp.isfinite(error)
    if int(onp.sum(mask)) < 2:
        return None
    slope, _intercept = onp.polyfit(onp.log(dt[mask]), onp.log(error[mask]), 1)
    return float(slope)


def write_csv(path: str, data: dict) -> None:
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    methods = data["methods"]
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("dt,tfinal," + ",".join(methods) + "\n")
        for row in data["rows"]:
            values = [
                f"{row['dt']:.16e}",
                f"{row['tfinal']:.16e}",
            ]
            for method in methods:
                value = row[method]
                values.append("" if value is None else f"{value:.16e}")
            handle.write(",".join(values) + "\n")


def write_plot(path: str, data: dict, metric: str) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    methods = data["methods"]
    rows = data["rows"]
    dt = onp.asarray([row["dt"] for row in rows], dtype=float)
    fig, ax = plt.subplots(figsize=(4.8, 3.5), constrained_layout=True)

    for method in methods:
        values = onp.asarray([
            onp.nan if row[method] is None else row[method]
            for row in rows
        ], dtype=float)
        order = fit_order(dt, values)
        label = METHOD_LABELS.get(method, method)
        if order is not None:
            label = f"{label}, slope {order:.2f}"
        ax.loglog(dt, onp.maximum(values, 1.0e-300), "o-", label=label)

    finite_values = [
        row[method]
        for row in rows
        for method in methods
        if row[method] is not None and row[method] > 0.0
    ]
    if finite_values:
        reference_dt = onp.asarray([dt[0], dt[-1]])
        reference_start = min(finite_values)
        reference = reference_start * (reference_dt / reference_dt[0]) ** 4
        ax.loglog(reference_dt, reference, "k--", linewidth=1.0,
                  label="fourth-order guide")

    ax.set_xlabel(r"$\Delta t$")
    ylabel = "final energy drift" if metric == "final" else "max energy drift"
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=8)
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--csv", default=None)
    parser.add_argument("--metric", choices=("final", "max"), default="final")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["full_rk4", "pure_prediction", "rk4_galerkin"],
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    data = collect(args.inputs, args.methods, args.metric)
    if args.csv is not None:
        write_csv(args.csv, data)
        print(args.csv)
    write_plot(args.output, data, args.metric)
    print(args.output)
    for method in data["methods"]:
        dt = onp.asarray([row["dt"] for row in data["rows"]], dtype=float)
        values = onp.asarray([
            onp.nan if row[method] is None else row[method]
            for row in data["rows"]
        ], dtype=float)
        order = fit_order(dt, values)
        if order is not None:
            print(f"{method} slope={order:.6g}")


if __name__ == "__main__":
    main()
