"""Complex-plane stability for a vector low-rank field-coupled RK4 model.

The normalized modal model is

    f_j' = a_j f_j + b_j E_j,        E_j = c_j f_j,

with

    alpha_j = a_j dt = (1 - chi w_j) z,
    beta_j  = b_j c_j dt = chi w_j z,

so the full field solve has the same total scalar variable

    alpha_j + beta_j = z

for every mode.  The modal weights w_j are deterministic Poisson-like field
response weights, w_j = 1/(j+1), normalized by w_0=1.

For cubic prediction, every stage field is extrapolated from endpoint history.
For rank-r Galerkin, the first r strongest field-response modes use the exact
stage field and the remaining modes use cubic prediction:

    E_stage = P_r C f_stage + (I - P_r) E_pred.

The RK tableau is the 3/8 RK4 rule with stages 0, 1/3, 2/3, 1.  Because this
canonical projection diagonalizes the modal model, the vector spectral radius
is the maximum of small 4x4 companion radii over modes.  This keeps the model
analytic and avoids any trajectory/frozen-data dependence.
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
    dimension: int
    rank: int
    field_coupling: float
    projection: str
    correlation_length: float
    chunk_size: int


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def rk4_stability_polynomial(z):
    return 1.0 + z + 0.5 * z * z + z**3 / 6.0 + z**4 / 24.0


def am4_pece_radius(z_grid: np.ndarray) -> np.ndarray:
    """Spectral radius for AB4 predictor + one AM4 corrector on y'=lambda y."""
    values = z_grid
    predicted = np.stack([
        1.0 + 55.0 * values / 24.0,
        -59.0 * values / 24.0,
        37.0 * values / 24.0,
        -9.0 * values / 24.0,
    ], axis=-1)
    first_row = np.stack([
        1.0 + 19.0 * values / 24.0,
        -5.0 * values / 24.0,
        values / 24.0,
        np.zeros_like(values),
    ], axis=-1)
    matrices = np.zeros(values.shape + (4, 4), dtype=complex)
    matrices[..., 0, :] = first_row + (9.0 * values[..., None] / 24.0) * predicted
    matrices[..., 1, 0] = 1.0
    matrices[..., 2, 1] = 1.0
    matrices[..., 3, 2] = 1.0
    eigenvalues = np.linalg.eigvals(matrices)
    return np.max(np.abs(eigenvalues), axis=-1)


def modal_weights(dimension: int) -> np.ndarray:
    modes = np.arange(dimension, dtype=float)
    return 1.0 / (modes + 1.0)


def projection_matrix(config: Config, weights: np.ndarray) -> np.ndarray:
    """Return the rank-r field correction projector."""
    dimension = config.dimension
    rank = min(max(config.rank, 0), dimension)
    if rank == 0:
        return np.zeros((dimension, dimension), dtype=complex)
    if rank == dimension:
        return np.eye(dimension, dtype=complex)
    if config.projection == "canonical":
        projector = np.zeros((dimension, dimension), dtype=complex)
        projector[:rank, :rank] = np.eye(rank, dtype=complex)
        return projector
    if config.projection == "error_aligned":
        indices = np.arange(dimension)
        distance = np.abs(indices[:, None] - indices[None, :])
        length = max(config.correlation_length, 1.0e-12)
        covariance = (
            np.sqrt(weights[:, None] * weights[None, :])
            * np.exp(-distance / length)
        )
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        order = np.argsort(eigenvalues)[::-1]
        basis = eigenvectors[:, order[:rank]]
        return basis @ basis.conj().T
    raise ValueError(f"unknown projection: {config.projection}")


def lagrange_weights(stage: float) -> np.ndarray:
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
                        corrected: bool) -> np.ndarray:
    """Map scalar history to f_{n+1} for one mode.

    corrected=True gives exact stage field for this mode.  corrected=False
    gives cubic-predicted stage field for this mode.
    """
    f0 = np.asarray([[1.0, 0.0, 0.0, 0.0]], dtype=complex)
    q1 = predicted_history_row(0.0)
    q2 = predicted_history_row(1.0 / 3.0)
    q3 = predicted_history_row(2.0 / 3.0)
    q4 = predicted_history_row(1.0)

    if corrected:
        exact_stage = alpha + beta
        predicted_stage = 0.0
    else:
        exact_stage = alpha
        predicted_stage = beta

    def rhs(stage_state: np.ndarray, predicted_state: np.ndarray) -> np.ndarray:
        return exact_stage * stage_state + predicted_stage * predicted_state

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
                     corrected: bool) -> np.ndarray:
    matrix = np.zeros((4, 4), dtype=complex)
    matrix[0, :] = step_38_history_row(alpha, beta, corrected)
    matrix[1, 0] = 1.0
    matrix[2, 1] = 1.0
    matrix[3, 2] = 1.0
    return matrix


def scalar_companion_radius(alpha: complex,
                            beta: complex,
                            corrected: bool) -> float:
    eigenvalues = np.linalg.eigvals(companion_matrix(alpha, beta, corrected))
    return float(np.max(np.abs(eigenvalues)))


def batched_companion_radius(alpha,
                             beta,
                             corrected: bool) -> np.ndarray:
    """Spectral radius of one modal companion matrix over a complex grid."""
    f0 = np.zeros(alpha.shape + (4,), dtype=complex)
    f0[..., 0] = 1.0
    q1 = lagrange_weights(0.0)
    q2 = lagrange_weights(1.0 / 3.0)
    q3 = lagrange_weights(2.0 / 3.0)
    q4 = lagrange_weights(1.0)
    if corrected:
        exact_stage = alpha + beta
        predicted_stage = np.zeros_like(beta)
    else:
        exact_stage = alpha
        predicted_stage = beta

    def rhs(stage_state, predicted_state):
        return (
            exact_stage[..., None] * stage_state
            + predicted_stage[..., None] * predicted_state
        )

    k1 = rhs(f0, q1)
    f2 = f0 + k1 / 3.0
    k2 = rhs(f2, q2)
    f3 = f0 - k1 / 3.0 + k2
    k3 = rhs(f3, q3)
    f4 = f0 + k1 - k2 + k3
    k4 = rhs(f4, q4)
    first_row = f0 + (k1 + 3.0 * k2 + 3.0 * k3 + k4) / 8.0

    matrices = np.zeros(alpha.shape + (4, 4), dtype=complex)
    matrices[..., 0, :] = first_row
    matrices[..., 1, 0] = 1.0
    matrices[..., 2, 1] = 1.0
    matrices[..., 3, 2] = 1.0
    eigenvalues = np.linalg.eigvals(matrices)
    return np.max(np.abs(eigenvalues), axis=-1)


def history_prediction_matrix(stage: float, dimension: int) -> np.ndarray:
    weights = lagrange_weights(stage)
    identity = np.eye(dimension, dtype=complex)
    return np.concatenate([weight * identity for weight in weights], axis=1)


def block_companion_matrices(z_values: np.ndarray,
                             config: Config,
                             weights: np.ndarray,
                             projector: np.ndarray) -> np.ndarray:
    """Build batched 4m x 4m companions for non-coordinate Galerkin projection."""
    z_values = np.asarray(z_values, dtype=complex)
    dimension = config.dimension
    total = 4 * dimension
    identity = np.eye(dimension, dtype=complex)
    zero = np.zeros((dimension, 3 * dimension), dtype=complex)
    f0 = np.concatenate([identity, zero], axis=1)
    q1 = history_prediction_matrix(0.0, dimension)
    q2 = history_prediction_matrix(1.0 / 3.0, dimension)
    q3 = history_prediction_matrix(2.0 / 3.0, dimension)
    q4 = history_prediction_matrix(1.0, dimension)

    beta0 = np.diag(config.field_coupling * weights)
    alpha0 = np.eye(dimension, dtype=complex) - beta0
    exact0 = alpha0 + projector @ beta0
    predicted0 = (np.eye(dimension, dtype=complex) - projector) @ beta0
    exact = z_values[:, None, None] * exact0[None, :, :]
    predicted = z_values[:, None, None] * predicted0[None, :, :]

    def rhs(stage_state: np.ndarray, predicted_state: np.ndarray) -> np.ndarray:
        return (
            np.matmul(exact, stage_state[None, :, :])
            + np.matmul(predicted, predicted_state[None, :, :])
        )

    k1 = rhs(f0, q1)
    f2 = f0[None, :, :] + k1 / 3.0
    k2 = rhs(f2, q2)
    f3 = f0[None, :, :] - k1 / 3.0 + k2
    k3 = rhs(f3, q3)
    f4 = f0[None, :, :] + k1 - k2 + k3
    k4 = rhs(f4, q4)
    first = f0[None, :, :] + (k1 + 3.0 * k2 + 3.0 * k3 + k4) / 8.0

    matrices = np.zeros((z_values.size, total, total), dtype=complex)
    matrices[:, :dimension, :] = first
    matrices[:, dimension:2 * dimension, :dimension] = identity
    matrices[:, 2 * dimension:3 * dimension, dimension:2 * dimension] = identity
    matrices[:, 3 * dimension:4 * dimension, 2 * dimension:3 * dimension] = identity
    return matrices


def projected_galerkin_radius(z_grid: np.ndarray,
                              config: Config,
                              weights: np.ndarray,
                              projector: np.ndarray) -> np.ndarray:
    flat = z_grid.ravel()
    radius = np.empty(flat.shape, dtype=float)
    chunk_size = max(config.chunk_size, 1)
    for start in range(0, flat.size, chunk_size):
        values = flat[start:start + chunk_size]
        matrices = block_companion_matrices(values, config, weights, projector)
        eigenvalues = np.linalg.eigvals(matrices)
        radius[start:start + values.size] = np.max(np.abs(eigenvalues), axis=1)
    return radius.reshape(z_grid.shape)


def scan(config: Config) -> dict[str, np.ndarray]:
    real = np.linspace(config.real_min, config.real_max, config.grid)
    imag = np.linspace(config.imag_min, config.imag_max, config.grid)
    x, y = np.meshgrid(real, imag)
    z_grid = x + 1j * y
    weights = modal_weights(config.dimension)
    projector = projection_matrix(config, weights)
    cubic = np.zeros_like(x, dtype=float)
    for mode, weight in enumerate(weights):
        beta = config.field_coupling * weight * z_grid
        alpha = z_grid - beta
        cubic = np.maximum(cubic, batched_companion_radius(
            alpha, beta, corrected=False))
    if config.projection == "canonical":
        galerkin = np.zeros_like(x, dtype=float)
        for mode, weight in enumerate(weights):
            beta = config.field_coupling * weight * z_grid
            alpha = z_grid - beta
            galerkin = np.maximum(galerkin, batched_companion_radius(
                alpha, beta, corrected=mode < config.rank))
    else:
        galerkin = projected_galerkin_radius(z_grid, config, weights, projector)
    data = {
        "x": x,
        "y": y,
        "full": np.abs(rk4_stability_polynomial(z_grid)),
        "am4_pece": am4_pece_radius(z_grid),
        "cubic": cubic,
        "galerkin": galerkin,
        "weights": weights,
        "projector_eigenvalues": np.linalg.eigvalsh(projector),
    }
    return data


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
        for method in ("full", "am4_pece", "cubic", "galerkin")
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump({
            "model": {
                "equations": ["f_j' = a_j f_j + b_j E_j", "E_j = c_j f_j"],
                "parameters": [
                    "alpha_j = a_j dt = (1 - chi w_j) z",
                    "beta_j = b_j c_j dt = chi w_j z",
                    "w_j = 1/(j+1)",
                    "canonical rank-r Galerkin: exact stage field on the first r modes",
                    "error_aligned rank-r Galerkin: P_r from the leading eigenvectors of a smooth weighted error covariance",
                ],
                "rk": "3/8 RK4",
            },
            "config": asdict(config),
            "modal_weights": data["weights"].tolist(),
            "projector_eigenvalues": data["projector_eigenvalues"].tolist(),
            "summary": summary,
        }, handle, indent=2)


def plot(path: str, config: Config, data: dict[str, np.ndarray]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    methods = [
        ("full", "full RK4: analytic $|R(z)|$"),
        ("am4_pece", "AM4 PECE"),
        ("cubic", "RK4 + cubic prediction"),
        ("galerkin", rf"rank-{config.rank} Galerkin correction"),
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
        "Vector low-rank coupled model stability: "
        + rf"$m={config.dimension}$, $r={config.rank}$, "
        + rf"$\chi={config.field_coupling:g}$, "
        + rf"{config.projection.replace('_', '-')}, "
        + r"$w_j=1/(j+1)$",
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
    parser.add_argument("--grid", type=int, default=420)
    parser.add_argument("--dimension", type=int, default=16)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--field-coupling", type=float, default=1.0,
                        help="Overall field-coupling strength chi.")
    parser.add_argument("--projection",
                        choices=("canonical", "error_aligned"),
                        default="canonical")
    parser.add_argument("--correlation-length", type=float, default=4.0)
    parser.add_argument("--chunk-size", type=int, default=512)
    parser.add_argument(
        "--output",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "minimal_coupled_lowrank_38rk4_stability.json",
    )
    parser.add_argument(
        "--plot",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "minimal_coupled_lowrank_38rk4_stability.png",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    dimension = max(args.dimension, 1)
    config = Config(real_min=args.real_min,
                    real_max=args.real_max,
                    imag_min=args.imag_min,
                    imag_max=args.imag_max,
                    grid=max(args.grid, 2),
                    dimension=dimension,
                    rank=min(max(args.rank, 0), dimension),
                    field_coupling=args.field_coupling,
                    projection=args.projection,
                    correlation_length=args.correlation_length,
                    chunk_size=max(args.chunk_size, 1))
    data = scan(config)
    write_json(args.output, config, data)
    plot(args.plot, config, data)
    print(args.output)
    print(args.plot)
    for method in ("full", "am4_pece", "cubic", "galerkin"):
        print(f"{method:8s} stable_area={stable_area(data[method], config):.6g} "
              f"max_rho={np.max(data[method]):.6e}")


if __name__ == "__main__":
    main()
