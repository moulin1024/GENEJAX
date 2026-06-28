"""Pure field-predictor stability regions for normalized split scalar model.

The scalar test equation is normalized by the full coupled eigenvalue,

    y' = lambda_tot y,        z = lambda_tot dt.

Only the field-coupled fraction chi is predicted from endpoint history:

    K_s = (1 - chi) z y_s + chi z q_s,

where q_s is the cubic extrapolation from [y_n, y_{n-1}, y_{n-2}, y_{n-3}]
at the 3/8 RK4 stage c_s in {0, 1/3, 2/3, 1}.  Thus chi=0 gives full RK4
and chi=1 gives AB4.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Config:
    real_min: float
    real_max: float
    imag_min: float
    imag_max: float
    grid: int
    chis: tuple[float, ...]


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def lagrange_weights(stage: float) -> np.ndarray:
    nodes = np.asarray([0.0, -1.0, -2.0, -3.0], dtype=complex)
    weights = np.ones(4, dtype=complex)
    for i, node_i in enumerate(nodes):
        for j, node_j in enumerate(nodes):
            if i != j:
                weights[i] *= (stage - node_j) / (node_i - node_j)
    return weights


def batched_radius(z_grid: np.ndarray, chi: float) -> np.ndarray:
    """Spectral radius of the 4-history companion matrix over a complex grid."""
    f0 = np.zeros(z_grid.shape + (4,), dtype=complex)
    f0[..., 0] = 1.0
    q1 = lagrange_weights(0.0)
    q2 = lagrange_weights(1.0 / 3.0)
    q3 = lagrange_weights(2.0 / 3.0)
    q4 = lagrange_weights(1.0)
    stage_coeff = (1.0 - chi) * z_grid
    predictor_coeff = chi * z_grid

    def rhs(stage_state, predicted_state):
        return (
            stage_coeff[..., None] * stage_state
            + predictor_coeff[..., None] * predicted_state
        )

    k1 = rhs(f0, q1)
    f2 = f0 + k1 / 3.0
    k2 = rhs(f2, q2)
    f3 = f0 - k1 / 3.0 + k2
    k3 = rhs(f3, q3)
    f4 = f0 + k1 - k2 + k3
    k4 = rhs(f4, q4)
    first_row = f0 + (k1 + 3.0 * k2 + 3.0 * k3 + k4) / 8.0

    matrices = np.zeros(z_grid.shape + (4, 4), dtype=complex)
    matrices[..., 0, :] = first_row
    matrices[..., 1, 0] = 1.0
    matrices[..., 2, 1] = 1.0
    matrices[..., 3, 2] = 1.0
    eigenvalues = np.linalg.eigvals(matrices)
    return np.max(np.abs(eigenvalues), axis=-1)


def stable_area(radius: np.ndarray, config: Config) -> float:
    dx = (config.real_max - config.real_min) / max(config.grid - 1, 1)
    dy = (config.imag_max - config.imag_min) / max(config.grid - 1, 1)
    return float(np.count_nonzero(radius <= 1.0) * dx * dy)


def axis_interval(chi: float, axis: str, limit: float = 10.0, n: int = 30001) -> float:
    values = np.linspace(0.0, limit, n)
    if axis == "negative_real":
        z = -values
    elif axis == "imaginary":
        z = 1j * values
    else:
        raise ValueError(f"unknown axis: {axis}")
    radius = batched_radius(z, chi)
    stable = radius <= 1.0 + 1.0e-10
    if not stable[0]:
        return 0.0
    last = 0
    for index, is_stable in enumerate(stable):
        if is_stable:
            last = index
        else:
            break
    return float(values[last])


def scan(config: Config) -> dict[str, object]:
    real = np.linspace(config.real_min, config.real_max, config.grid)
    imag = np.linspace(config.imag_min, config.imag_max, config.grid)
    x, y = np.meshgrid(real, imag)
    z_grid = x + 1j * y
    radii = {}
    summary = {}
    for chi in config.chis:
        radius = batched_radius(z_grid, chi)
        key = f"{chi:g}"
        radii[key] = radius
        summary[key] = {
            "stable_area": stable_area(radius, config),
            "max_radius": float(np.max(radius)),
            "negative_real_interval": axis_interval(chi, "negative_real"),
            "imaginary_interval": axis_interval(chi, "imaginary"),
        }
    return {"x": x, "y": y, "radii": radii, "summary": summary}


def write_json(path: str, config: Config, data: dict[str, object]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({
            "model": {
                "equation": "y' = lambda_tot y, z = lambda_tot dt",
                "stage": "K_s = (1-chi) z y_s + chi z q_s",
                "rk": "3/8 RK4 stages 0, 1/3, 2/3, 1",
                "limits": {
                    "chi=0": "full RK4",
                    "chi=1": "AB4",
                },
            },
            "config": asdict(config),
            "summary": data["summary"],
        }, handle, indent=2)


def plot(path: str, config: Config, data: dict[str, object]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    n = len(config.chis)
    rows = 2 if n > 3 else 1
    cols = int(np.ceil(n / rows))
    fig, axes = plt.subplots(rows, cols, figsize=(4.25 * cols, 3.85 * rows),
                             squeeze=False, constrained_layout=True)
    stable_cmap = ListedColormap(["white", "#b7f0b1"])
    x = data["x"]
    y = data["y"]
    for axis, chi in zip(axes.ravel(), config.chis):
        key = f"{chi:g}"
        radius = data["radii"][key]
        axis.imshow(
            (radius <= 1.0).astype(float),
            origin="lower",
            extent=(config.real_min, config.real_max,
                    config.imag_min, config.imag_max),
            aspect="auto",
            cmap=stable_cmap,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        contour = axis.contour(x, y, radius, levels=[1.0],
                               colors="black", linewidths=1.15)
        axis.clabel(contour, fmt={1.0: r"$\rho=1$"}, fontsize=8)
        interval = data["summary"][key]["negative_real_interval"]
        imag = data["summary"][key]["imaginary_interval"]
        axis.set_title(rf"$\chi={chi:g}$")
        axis.set_xlabel(r"$\mathrm{Re}\,z$")
        axis.set_ylabel(r"$\mathrm{Im}\,z$")
        axis.axhline(0.0, color="0.55", linewidth=0.7)
        axis.axvline(0.0, color="0.55", linewidth=0.7)
        axis.grid(alpha=0.22)
        axis.text(
            0.03,
            0.04,
            rf"$x_-\approx{interval:.3g}$, $y_i\approx{imag:.3g}$",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=8.5,
            bbox={
                "facecolor": "white",
                "edgecolor": "0.8",
                "alpha": 0.86,
                "pad": 2.5,
            },
        )
    for axis in axes.ravel()[n:]:
        axis.axis("off")
    fig.suptitle(
        "Pure field-predictor stability for normalized split scalar model",
        fontsize=12,
    )
    fig.savefig(path, dpi=190)
    plt.close(fig)


def plot_overlay(path: str, config: Config, data: dict[str, object]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    x = data["x"]
    y = data["y"]
    colors = plt.cm.viridis(np.linspace(0.05, 0.95, len(config.chis)))
    fig, axis = plt.subplots(figsize=(7.2, 5.8), constrained_layout=True)
    legend_handles = []
    for color, chi in zip(colors, config.chis):
        key = f"{chi:g}"
        radius = data["radii"][key]
        axis.contour(x, y, radius, levels=[1.0],
                     colors=[color], linewidths=1.8)
        legend_handles.append(Line2D([0], [0],
                                     color=color,
                                     linewidth=1.8,
                                     label=rf"$\chi={chi:g}$"))
    axis.axhline(0.0, color="0.55", linewidth=0.75)
    axis.axvline(0.0, color="0.55", linewidth=0.75)
    axis.set_xlim(config.real_min, config.real_max)
    axis.set_ylim(config.imag_min, config.imag_max)
    axis.set_xlabel(r"$\mathrm{Re}\,z$")
    axis.set_ylabel(r"$\mathrm{Im}\,z$")
    axis.set_title(
        r"Pure field-predictor stability boundaries, "
        + r"$K_s=(1-\chi)z y_s+\chi z q_s$",
    )
    axis.grid(alpha=0.22)
    axis.legend(handles=legend_handles, loc="upper right", framealpha=0.9)
    fig.savefig(path, dpi=210)
    plt.close(fig)


def parse_chis(value: str) -> tuple[float, ...]:
    chis = tuple(float(item.strip()) for item in value.split(",")
                 if item.strip())
    if not chis:
        raise ValueError("--chis must contain at least one value")
    return chis


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-min", type=float, default=-4.0)
    parser.add_argument("--real-max", type=float, default=2.0)
    parser.add_argument("--imag-min", type=float, default=-3.0)
    parser.add_argument("--imag-max", type=float, default=3.0)
    parser.add_argument("--grid", type=int, default=500)
    parser.add_argument("--chis", default="0,0.05,0.1,0.2,0.5,1")
    parser.add_argument(
        "--output",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "scalar_split_predictor_chi_stability.json",
    )
    parser.add_argument(
        "--plot",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "scalar_split_predictor_chi_stability.png",
    )
    parser.add_argument(
        "--overlay-plot",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "scalar_split_predictor_chi_stability_overlay.png",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = Config(real_min=args.real_min,
                    real_max=args.real_max,
                    imag_min=args.imag_min,
                    imag_max=args.imag_max,
                    grid=max(args.grid, 2),
                    chis=parse_chis(args.chis))
    data = scan(config)
    write_json(args.output, config, data)
    plot(args.plot, config, data)
    plot_overlay(args.overlay_plot, config, data)
    print(args.output)
    print(args.plot)
    print(args.overlay_plot)
    for chi in config.chis:
        key = f"{chi:g}"
        summary = data["summary"][key]
        print(f"chi={chi:g} "
              f"area={summary['stable_area']:.6g} "
              f"x-={summary['negative_real_interval']:.6g} "
              f"yi={summary['imaginary_interval']:.6g}")


if __name__ == "__main__":
    main()
