"""Complex-plane stability for the minimal field-coupled RK4 model.

The model is

    f' = a f + b E,        E = c f,

with dimensionless parameters alpha = a dt and beta = b c dt.  For plotting a
single complex plane, alpha=(1-gamma) z and beta=gamma z.  Full RK4 uses the
exact field at every stage and therefore has the scalar RK4 stability
polynomial R(z).  Cubic prediction and Galerkin-style partial correction use a
four-value endpoint history and are analyzed through a 4x4 companion matrix.

The RK tableau is the 3/8 RK4 rule with stages 0, 1/3, 2/3, 1.
"""

from __future__ import annotations

import argparse
import json
import math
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
    gamma: float
    theta: float


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def rk4_stability_polynomial(z):
    """Scalar stability polynomial for any explicit four-stage fourth-order RK."""
    return 1.0 + z + 0.5 * z * z + z**3 / 6.0 + z**4 / 24.0


def lagrange_weights(stage: float) -> np.ndarray:
    """Cubic endpoint-history weights at nodes 0, -1, -2, -3."""
    nodes = np.asarray([0.0, -1.0, -2.0, -3.0], dtype=complex)
    weights = np.ones(4, dtype=complex)
    for i, node_i in enumerate(nodes):
        for j, node_j in enumerate(nodes):
            if i != j:
                weights[i] *= (stage - node_j) / (node_i - node_j)
    return weights


def predicted_history_row(stage: float) -> np.ndarray:
    return lagrange_weights(stage)[None, :]


def step_38_history_row(alpha: complex,
                        beta: complex,
                        theta: float) -> np.ndarray:
    """First row mapping history [f_n, f_{n-1}, f_{n-2}, f_{n-3}] to f_{n+1}.

    The stage field surrogate is

        E_s/c = theta f_s + (1-theta) q_s,

    where q_s is the cubic endpoint-history prediction.  theta=0 is pure
    cubic prediction and theta=1 is exact stage field recovery.
    """
    f0 = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=complex)
    q1 = predicted_history_row(0.0)
    q2 = predicted_history_row(1.0 / 3.0)
    q3 = predicted_history_row(2.0 / 3.0)
    q4 = predicted_history_row(1.0)

    implicit_stage = alpha + theta * beta
    predicted_stage = (1.0 - theta) * beta

    def rhs(stage_state: np.ndarray, predicted_state: np.ndarray) -> np.ndarray:
        return implicit_stage * stage_state + predicted_stage * predicted_state

    k1 = rhs(f0, q1)
    f2 = f0 + k1 / 3.0
    k2 = rhs(f2, q2)
    f3 = f0 - k1 / 3.0 + k2
    k3 = rhs(f3, q3)
    f4 = f0 + k1 - k2 + k3
    k4 = rhs(f4, q4)
    return f0 + (k1 + 3.0 * k2 + 3.0 * k3 + k4) / 8.0


def companion_matrix(alpha: complex,
                     beta: complex,
                     theta: float) -> np.ndarray:
    matrix = np.zeros((4, 4), dtype=complex)
    matrix[0, :] = step_38_history_row(alpha, beta, theta)
    matrix[1, 0] = 1.0
    matrix[2, 1] = 1.0
    matrix[3, 2] = 1.0
    return matrix


def companion_spectral_radius(z: complex, gamma: float, theta: float) -> float:
    alpha = (1.0 - gamma) * z
    beta = gamma * z
    eigenvalues = np.linalg.eigvals(companion_matrix(alpha, beta, theta))
    return float(np.max(np.abs(eigenvalues)))


def scan(config: Config) -> dict[str, np.ndarray]:
    real = np.linspace(config.real_min, config.real_max, config.grid)
    imag = np.linspace(config.imag_min, config.imag_max, config.grid)
    x, y = np.meshgrid(real, imag)
    z = x + 1j * y
    full = np.abs(rk4_stability_polynomial(z))
    cubic = np.empty_like(full, dtype=float)
    galerkin = np.empty_like(full, dtype=float)
    for index, value in enumerate(z.ravel()):
        row = index // config.grid
        col = index % config.grid
        cubic[row, col] = companion_spectral_radius(
            value, config.gamma, theta=0.0)
        galerkin[row, col] = companion_spectral_radius(
            value, config.gamma, theta=config.theta)
    return {
        "x": x,
        "y": y,
        "full": full,
        "cubic": cubic,
        "galerkin": galerkin,
    }


def stable_area(radius: np.ndarray, config: Config) -> float:
    dx = (config.real_max - config.real_min) / max(config.grid - 1, 1)
    dy = (config.imag_max - config.imag_min) / max(config.grid - 1, 1)
    return float(np.count_nonzero(radius <= 1.0) * dx * dy)


def write_json(path: str, config: Config, data: dict[str, np.ndarray]) -> None:
    summary = {
        method: {
            "stable_area": stable_area(data[method], config),
            "max_radius": float(np.max(data[method])),
            "min_radius": float(np.min(data[method])),
        }
        for method in ("full", "cubic", "galerkin")
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({
            "model": {
                "equations": ["f' = a f + b E", "E = c f"],
                "parameters": [
                    "alpha = a dt = (1-gamma) z",
                    "beta = b c dt = gamma z",
                    "stage_field/c = theta f_stage + (1-theta) q_stage",
                ],
                "rk": "3/8 RK4",
            },
            "config": asdict(config),
            "summary": summary,
        }, handle, indent=2)


def plot(path: str, config: Config, data: dict[str, np.ndarray]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    methods = [
        ("full", "full RK4: analytic $|R(z)|$"),
        ("cubic", "RK4 + cubic prediction"),
        ("galerkin", rf"RK4-Galerkin surrogate, $\theta={config.theta:g}$"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.25),
                             constrained_layout=True)
    stable_cmap = ListedColormap(["white", "#b7f0b1"])
    for axis, (key, title) in zip(axes, methods):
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
                               linewidths=1.25)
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
    fig.suptitle(
        "Minimal coupled model stability: "
        + r"$f'=af+bE,\ E=cf,\ "
        + rf"\alpha=(1-\gamma)z,\ \beta=\gamma z,\ \gamma={config.gamma:g}$",
        fontsize=12,
    )
    fig.savefig(path, dpi=190)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-min", type=float, default=-4.0)
    parser.add_argument("--real-max", type=float, default=2.0)
    parser.add_argument("--imag-min", type=float, default=-3.0)
    parser.add_argument("--imag-max", type=float, default=3.0)
    parser.add_argument("--grid", type=int, default=500)
    parser.add_argument("--gamma", type=float, default=0.5,
                        help="Field-coupling fraction beta=gamma*z.")
    parser.add_argument("--theta", type=float, default=0.8,
                        help="Galerkin correction strength.")
    parser.add_argument(
        "--output",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "minimal_coupled_38rk4_stability.json",
    )
    parser.add_argument(
        "--plot",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "minimal_coupled_38rk4_stability.png",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = Config(real_min=args.real_min,
                    real_max=args.real_max,
                    imag_min=args.imag_min,
                    imag_max=args.imag_max,
                    grid=max(args.grid, 2),
                    gamma=args.gamma,
                    theta=args.theta)
    data = scan(config)
    write_json(args.output, config, data)
    plot(args.plot, config, data)
    print(args.output)
    print(args.plot)
    for method in ("full", "cubic", "galerkin"):
        print(f"{method:8s} stable_area={stable_area(data[method], config):.6g} "
              f"max_rho={np.max(data[method]):.6e}")


if __name__ == "__main__":
    main()
