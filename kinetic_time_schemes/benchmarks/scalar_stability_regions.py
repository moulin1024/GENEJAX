"""Scalar complex-plane stability regions for RK and multistep schemes.

The test equation is

    y' = lambda y,        z = lambda dt.

For full RK4, the amplification factor is the analytic fourth-order stability
polynomial.  AB4, AM4 PECE, and the 3/8-RK4+cubic-predictor scalar model are
four-history companion matrices, and stability is rho(G(z)) <= 1.

In the scalar pure-predictor model, 3/8-RK4 with cubic endpoint prediction is
identical to AB4 because the 3/8 quadrature integrates the cubic extrapolated
derivative exactly over one time step.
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


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def rk4_radius(z_grid: np.ndarray) -> np.ndarray:
    r = 1.0 + z_grid + 0.5 * z_grid**2 + z_grid**3 / 6.0 + z_grid**4 / 24.0
    return np.abs(r)


def lagrange_weights(stage: float) -> np.ndarray:
    nodes = np.asarray([0.0, -1.0, -2.0, -3.0], dtype=complex)
    weights = np.ones(4, dtype=complex)
    for i, node_i in enumerate(nodes):
        for j, node_j in enumerate(nodes):
            if i != j:
                weights[i] *= (stage - node_j) / (node_i - node_j)
    return weights


def rk4_cubic_predictor_ab_weights() -> np.ndarray:
    """First derivative-history weights for 3/8 RK4 + cubic prediction."""
    stages = (0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0)
    rk_weights = (1.0 / 8.0, 3.0 / 8.0, 3.0 / 8.0, 1.0 / 8.0)
    weights = np.zeros(4, dtype=complex)
    for rk_weight, stage in zip(rk_weights, stages):
        weights += rk_weight * lagrange_weights(stage)
    return weights


def companion_radius_from_first_row(first_row: np.ndarray) -> float:
    matrix = np.asarray([
        first_row,
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=complex)
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def batched_companion_radius(first_rows: np.ndarray) -> np.ndarray:
    matrices = np.zeros(first_rows.shape[:-1] + (4, 4), dtype=complex)
    matrices[..., 0, :] = first_rows
    matrices[..., 1, 0] = 1.0
    matrices[..., 2, 1] = 1.0
    matrices[..., 3, 2] = 1.0
    eigenvalues = np.linalg.eigvals(matrices)
    return np.max(np.abs(eigenvalues), axis=-1)


def ab4_radius(z_grid: np.ndarray) -> np.ndarray:
    first_rows = np.stack([
        1.0 + 55.0 * z_grid / 24.0,
        -59.0 * z_grid / 24.0,
        37.0 * z_grid / 24.0,
        -9.0 * z_grid / 24.0,
    ], axis=-1)
    return batched_companion_radius(first_rows)


def rk4_cubic_predictor_radius(z_grid: np.ndarray) -> np.ndarray:
    weights = rk4_cubic_predictor_ab_weights()
    first_rows = np.zeros(z_grid.shape + (4,), dtype=complex)
    first_rows[..., 0] = 1.0
    first_rows += z_grid[..., None] * weights
    return batched_companion_radius(first_rows)


def am4_pece_radius(z_grid: np.ndarray) -> np.ndarray:
    predicted = np.stack([
        1.0 + 55.0 * z_grid / 24.0,
        -59.0 * z_grid / 24.0,
        37.0 * z_grid / 24.0,
        -9.0 * z_grid / 24.0,
    ], axis=-1)
    first_rows = np.stack([
        1.0 + 19.0 * z_grid / 24.0,
        -5.0 * z_grid / 24.0,
        z_grid / 24.0,
        np.zeros_like(z_grid),
    ], axis=-1)
    first_rows += (9.0 * z_grid[..., None] / 24.0) * predicted
    return batched_companion_radius(first_rows)


def scan(config: Config) -> dict[str, np.ndarray]:
    real = np.linspace(config.real_min, config.real_max, config.grid)
    imag = np.linspace(config.imag_min, config.imag_max, config.grid)
    x, y = np.meshgrid(real, imag)
    z_grid = x + 1j * y
    return {
        "x": x,
        "y": y,
        "rk4": rk4_radius(z_grid),
        "rk4_cubic": rk4_cubic_predictor_radius(z_grid),
        "ab4": ab4_radius(z_grid),
        "am4_pece": am4_pece_radius(z_grid),
    }


def stable_area(radius: np.ndarray, config: Config) -> float:
    dx = (config.real_max - config.real_min) / max(config.grid - 1, 1)
    dy = (config.imag_max - config.imag_min) / max(config.grid - 1, 1)
    return float(np.count_nonzero(radius <= 1.0) * dx * dy)


def write_json(path: str, config: Config, data: dict[str, np.ndarray]) -> None:
    methods = ("rk4", "rk4_cubic", "ab4", "am4_pece")
    predictor_weights = rk4_cubic_predictor_ab_weights()
    ab4_weights = np.asarray([55.0, -59.0, 37.0, -9.0], dtype=complex) / 24.0
    summary = {
        method: {
            "stable_area": stable_area(data[method], config),
            "max_radius": float(np.max(data[method])),
            "min_radius": float(np.min(data[method])),
        }
        for method in methods
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({
            "equation": "y' = lambda y, z = lambda dt",
            "config": asdict(config),
            "rk4_cubic_predictor_weights": [
                [float(value.real), float(value.imag)]
                for value in predictor_weights
            ],
            "ab4_weights": [
                [float(value.real), float(value.imag)]
                for value in ab4_weights
            ],
            "rk4_cubic_equals_ab4": bool(
                np.allclose(predictor_weights, ab4_weights)),
            "summary": summary,
        }, handle, indent=2)


def plot(path: str, config: Config, data: dict[str, np.ndarray]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    methods = [
        ("rk4", "RK4: analytic $|R(z)|$"),
        ("rk4_cubic", "3/8 RK4 + cubic predictor"),
        ("ab4", "AB4"),
        ("am4_pece", "AM4 PECE"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.4, 8.0),
                             constrained_layout=True)
    stable_cmap = ListedColormap(["white", "#b7f0b1"])
    for axis, (key, title) in zip(axes.ravel(), methods):
        radius = data[key]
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
        contour = axis.contour(data["x"], data["y"], radius,
                               levels=[1.0], colors="black",
                               linewidths=1.2)
        axis.clabel(contour, fmt={1.0: r"$\rho=1$"}, fontsize=8)
        axis.axhline(0.0, color="0.55", linewidth=0.7)
        axis.axvline(0.0, color="0.55", linewidth=0.7)
        axis.set_title(title)
        axis.set_xlabel(r"$\mathrm{Re}\,z$")
        axis.set_ylabel(r"$\mathrm{Im}\,z$")
        axis.grid(alpha=0.22)
        axis.text(
            0.03,
            0.04,
            rf"area$\approx${stable_area(radius, config):.3g}",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=9,
            bbox={
                "facecolor": "white",
                "edgecolor": "0.8",
                "alpha": 0.86,
                "pad": 2.5,
            },
        )
    fig.suptitle(r"Scalar absolute stability for $y'=\lambda y$, $z=\lambda\Delta t$",
                 fontsize=12)
    fig.savefig(path, dpi=190)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-min", type=float, default=-4.0)
    parser.add_argument("--real-max", type=float, default=2.0)
    parser.add_argument("--imag-min", type=float, default=-3.0)
    parser.add_argument("--imag-max", type=float, default=3.0)
    parser.add_argument("--grid", type=int, default=600)
    parser.add_argument(
        "--output",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "scalar_stability_regions_rk4_predictor_ab4_am4.json",
    )
    parser.add_argument(
        "--plot",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "scalar_stability_regions_rk4_predictor_ab4_am4.png",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = Config(real_min=args.real_min,
                    real_max=args.real_max,
                    imag_min=args.imag_min,
                    imag_max=args.imag_max,
                    grid=max(args.grid, 2))
    data = scan(config)
    write_json(args.output, config, data)
    plot(args.plot, config, data)
    print(args.output)
    print(args.plot)
    for method in ("rk4", "rk4_cubic", "ab4", "am4_pece"):
        print(f"{method:10s} stable_area={stable_area(data[method], config):.6g} "
              f"max_rho={np.max(data[method]):.6e}")
    weights = rk4_cubic_predictor_ab_weights()
    print("rk4_cubic_weights="
          + ",".join(f"{value.real:.12g}" for value in weights))


if __name__ == "__main__":
    main()
