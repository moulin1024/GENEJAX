"""Post-process nonlinear Landau RK4/Galerkin comparison data."""

from __future__ import annotations

import argparse
import json
import os
import tempfile

import numpy as onp

from ...array_backend import asnumpy, np
from .frozen_spectrum import make_grid, reconstruct_hermite_distribution


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def load_payload(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    base_dir = os.path.dirname(path) or "."
    final_state_file = payload.get("final_state_file")
    if final_state_file is not None:
        final_state_path = os.path.join(base_dir, final_state_file)
        with onp.load(final_state_path) as data:
            payload["final_state"] = {key: data[key] for key in data.files}
    return payload


def _series(records: list[dict], key: str) -> tuple[onp.ndarray, onp.ndarray]:
    return (
        onp.asarray([item["time"] for item in records]),
        onp.asarray([item[key] for item in records]),
    )


def _values(records: list[dict], key: str) -> onp.ndarray:
    if not records:
        return onp.asarray([], dtype=float)
    return onp.asarray([item[key] for item in records], dtype=float)


def _energy_drift(records: list[dict]) -> tuple[onp.ndarray, onp.ndarray]:
    times, energy = _series(records, "total_energy")
    return times, onp.abs(energy - energy[0])


def _energy_drift_values(records: list[dict]) -> onp.ndarray:
    if not records:
        return onp.asarray([], dtype=float)
    _times, drift = _energy_drift(records)
    return drift


def _positive_max(arrays: list[onp.ndarray]) -> float | None:
    values = [
        array[onp.isfinite(array) & (array > 0.0)]
        for array in arrays
        if array.size
    ]
    values = [array for array in values if array.size]
    if not values:
        return None
    return float(max(onp.max(array) for array in values))


def _set_log_ylim_from_data(ax, arrays: list[onp.ndarray]) -> None:
    bottom = 1.0e-12
    value_max = _positive_max(arrays)
    if value_max is None:
        ax.set_ylim(bottom=bottom)
        return
    ax.set_ylim(bottom=bottom, top=max(value_max * 1.0e2, bottom * 1.01))


def _plot_records(ax, records: list[dict], *, key: str, label: str,
                  style: str = "-") -> None:
    if not records:
        return
    times, values = _series(records, key)
    ax.semilogy(times, onp.maximum(values, 1.0e-300), style, label=label)


def _plot_energy(ax, records: list[dict], *, label: str,
                 style: str = "-") -> None:
    if not records:
        return
    times, values = _energy_drift(records)
    ax.semilogy(times, onp.maximum(values, 1.0e-300), style, label=label)


def _plot_comparison(ax, records: list[dict], *, key: str, label: str,
                     style: str) -> None:
    if not records:
        return
    times, values = _series(records, key)
    ax.semilogy(times, onp.maximum(values, 1.0e-300), style, label=label)


def _phase_space(payload: dict) -> tuple[onp.ndarray, onp.ndarray, onp.ndarray]:
    final_state = payload["final_state"]
    x = onp.asarray(final_state["x"])
    final_f = onp.asarray(final_state["rk4_galerkin"])
    if payload["config"].get("velocity_space") == "hermite":
        config = payload["config"]
        grid = make_grid(
            config["nx"],
            config["nv"],
            config["k_wave"],
            config["vmax"],
            "hermite",
        )
        v, final_f = reconstruct_hermite_distribution(grid, np.asarray(final_f))
        return x, onp.asarray(asnumpy(v)), onp.asarray(asnumpy(final_f))
    return x, onp.asarray(final_state["v"]), final_f


def write_summary_plot(path: str, payload: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    full = payload.get("full_rk4", [])
    prediction = payload.get("pure_prediction", [])
    galerkin = payload.get("rk4_galerkin", [])
    prediction_comparison = payload.get("pure_prediction_comparison", [])
    galerkin_comparison = payload.get("rk4_galerkin_comparison", [])

    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.8), constrained_layout=True)

    _plot_records(axes[0, 0], full, key="electric_l2", label="full RK4")
    _plot_records(axes[0, 0], prediction, key="electric_l2",
                  label="pure prediction", style=":")
    _plot_records(axes[0, 0], galerkin, key="electric_l2",
                  label="RK4-Galerkin", style="--")
    axes[0, 0].set_title("Electric field L2")
    axes[0, 0].set_xlabel("time")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.25)

    _plot_comparison(axes[0, 1], prediction_comparison, key="rel_f",
                     label=r"prediction $f$", style=":")
    _plot_comparison(axes[0, 1], prediction_comparison, key="rel_efield",
                     label=r"prediction $E$", style=":")
    _plot_comparison(axes[0, 1], galerkin_comparison, key="rel_f",
                     label=r"Galerkin $f$", style="--")
    _plot_comparison(axes[0, 1], galerkin_comparison, key="rel_efield",
                     label=r"Galerkin $E$", style="--")
    axes[0, 1].set_title("Error vs full RK4")
    axes[0, 1].set_xlabel("time")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.25)
    _set_log_ylim_from_data(axes[0, 1], [
        _values(prediction_comparison, "rel_f"),
        _values(prediction_comparison, "rel_efield"),
        _values(galerkin_comparison, "rel_f"),
        _values(galerkin_comparison, "rel_efield"),
    ])

    x, v, final_f = _phase_space(payload)
    image = axes[1, 0].pcolormesh(
        x,
        v,
        final_f.T,
        shading="auto",
        cmap="viridis",
    )
    axes[1, 0].set_title(r"Final phase-space $f(x,v)$, RK4-Galerkin")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("v")
    fig.colorbar(image, ax=axes[1, 0], label="f")

    _plot_energy(axes[1, 1], full, label="full energy")
    _plot_energy(axes[1, 1], prediction, label="prediction energy", style=":")
    _plot_energy(axes[1, 1], galerkin, label="Galerkin energy", style="--")
    axes[1, 1].set_title("Energy drift")
    axes[1, 1].set_xlabel("time")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.25)
    _set_log_ylim_from_data(axes[1, 1], [
        _energy_drift_values(full),
        _energy_drift_values(prediction),
        _energy_drift_values(galerkin),
    ])

    config = payload["config"]
    problem_title = (
        "Two-stream instability"
        if config.get("initial_condition") == "two-stream"
        else "Strong nonlinear Landau damping"
    )
    stream_parameters = ""
    if config.get("initial_condition") == "two-stream":
        stream_parameters = (
            rf"$u_0={config['stream_velocity']}$, "
            rf"$v_{{th}}={config['thermal_speed']}$, "
        )
    fig.suptitle(
        problem_title + ": prediction vs Galerkin\n"
        + rf"$\alpha={config['alpha']}$, $k={config['k_wave']}$, "
        + stream_parameters
        + rf"$N_x={config['nx']}$, $N_v={config['nv']}$, "
        + rf"$\Delta t={config['dt']}$",
        fontsize=13,
    )
    output_dir = os.path.dirname(path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="Simulation JSON output.")
    parser.add_argument("--output", required=True, help="Figure output path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    payload = load_payload(args.input)
    write_summary_plot(args.output, payload)
    print(args.output)


if __name__ == "__main__":
    main()
