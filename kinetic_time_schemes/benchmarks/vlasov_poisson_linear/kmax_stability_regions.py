"""Stability regions for linearized 1D1V Vlasov-Poisson versus kmax.

For each nonzero Fourier mode k, the linearized Maxwellian Vlasov-Poisson
equation is discretized in velocity as

    h_t = -i k v h + (i g / k) F0'(v) int h dv.

The script compares full RK4 against the 3/8 RK4 path where the Poisson field
feedback is supplied only by cubic endpoint-history prediction.  The plot is
not a nonlinear data-driven probe: it is the spectral radius of the structured
linear VP mode operator and its history companion map.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as np


Array = np.ndarray


@dataclass(frozen=True)
class Config:
    nv: int
    vmax: float
    kmax: int
    dt_min: float
    dt_max: float
    num_dt: int
    dt_power: float
    coupling: float
    stability_tol: float


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = os.path.join(tempfile.gettempdir(), "genex_matplotlib")
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = cache_dir
    import matplotlib

    matplotlib.use("Agg")


def velocity_grid(nv: int, vmax: float) -> tuple[Array, Array]:
    if nv < 3:
        raise ValueError("nv must be at least 3")
    v = np.linspace(-vmax, vmax, nv)
    dv = v[1] - v[0]
    weights = np.full(nv, dv)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    return v, weights


def maxwellian(v: Array) -> Array:
    return np.exp(-0.5 * v * v) / math.sqrt(2.0 * math.pi)


def maxwellian_prime(v: Array) -> Array:
    return -v * maxwellian(v)


def lagrange_weights(stage: float) -> Array:
    nodes = np.asarray([0.0, -1.0, -2.0, -3.0])
    weights = np.ones(4, dtype=float)
    for i, node_i in enumerate(nodes):
        for j, node_j in enumerate(nodes):
            if i != j:
                weights[i] *= (stage - node_j) / (node_i - node_j)
    return weights


def history_map(n: int, stage: float) -> Array:
    mapping = np.zeros((n, 4 * n), dtype=complex)
    identity = np.eye(n, dtype=complex)
    for i, weight in enumerate(lagrange_weights(stage)):
        mapping[:, i * n:(i + 1) * n] = weight * identity
    return mapping


def current_map(n: int) -> Array:
    mapping = np.zeros((n, 4 * n), dtype=complex)
    mapping[:, :n] = np.eye(n, dtype=complex)
    return mapping


def linearized_blocks(
    k: int,
    v: Array,
    weights: Array,
    coupling: float,
) -> tuple[Array, Array, Array, Array]:
    k_float = float(k)
    streaming = -1j * k_float * np.diag(v)
    moment = weights.reshape(1, -1).astype(complex)
    response = (1j * coupling / k_float) * maxwellian_prime(v).reshape(-1, 1)
    operator = streaming + response @ moment
    return operator, streaming, response, moment


def dt_grid(config: Config) -> Array:
    if config.num_dt < 2:
        return np.asarray([config.dt_min], dtype=float)
    if config.dt_power <= 0.0:
        raise ValueError("dt_power must be positive")
    s = np.linspace(0.0, 1.0, config.num_dt)
    return config.dt_min + (config.dt_max - config.dt_min) * s ** config.dt_power


def rk4_radius_from_eigenvalues(eigenvalues: Array, dt_values: Array) -> Array:
    z = dt_values[:, None] * eigenvalues[None, :]
    polynomial = 1.0 + z + 0.5 * z * z + z ** 3 / 6.0 + z ** 4 / 24.0
    return np.max(np.abs(polynomial), axis=1)


def pure_predictor_companion(
    streaming: Array,
    response: Array,
    moment: Array,
    dt: float,
) -> Array:
    """3/8 RK4 with cubic endpoint-history prediction for Poisson density."""
    n = streaming.shape[0]
    y0 = current_map(n)
    pred0 = history_map(n, 0.0)
    pred1 = history_map(n, 1.0 / 3.0)
    pred2 = history_map(n, 2.0 / 3.0)
    pred3 = history_map(n, 1.0)

    def rhs(stage_state: Array, predicted_state: Array) -> Array:
        return streaming @ stage_state + response @ (moment @ predicted_state)

    k1 = rhs(y0, pred0)
    y2 = y0 + (dt / 3.0) * k1
    k2 = rhs(y2, pred1)
    y3 = y0 + dt * (-k1 / 3.0 + k2)
    k3 = rhs(y3, pred2)
    y4 = y0 + dt * (k1 - k2 + k3)
    k4 = rhs(y4, pred3)
    ynext = y0 + (dt / 8.0) * (k1 + 3.0 * k2 + 3.0 * k3 + k4)

    matrix = np.zeros((4 * n, 4 * n), dtype=complex)
    matrix[:n, :] = ynext
    matrix[n:2 * n, :n] = np.eye(n, dtype=complex)
    matrix[2 * n:3 * n, n:2 * n] = np.eye(n, dtype=complex)
    matrix[3 * n:4 * n, 2 * n:3 * n] = np.eye(n, dtype=complex)
    return matrix


def pure_predictor_radius(
    streaming: Array,
    response: Array,
    moment: Array,
    dt: float,
) -> float:
    matrix = pure_predictor_companion(streaming, response, moment, dt)
    values = np.linalg.eigvals(matrix)
    return float(np.max(np.abs(values)))


def scan(config: Config) -> dict[str, Array]:
    v, weights = velocity_grid(config.nv, config.vmax)
    k_values = np.arange(1, config.kmax + 1)
    dt_values = dt_grid(config)
    full = np.empty((config.num_dt, config.kmax), dtype=float)
    predictor = np.empty_like(full)

    for column, k in enumerate(k_values):
        print(f"[{column + 1:03d}/{config.kmax:03d}] k={int(k)}", flush=True)
        operator, streaming, response, moment = linearized_blocks(
            int(k), v, weights, config.coupling)
        full[:, column] = rk4_radius_from_eigenvalues(
            np.linalg.eigvals(operator), dt_values)
        for row, dt in enumerate(dt_values):
            predictor[row, column] = pure_predictor_radius(
                streaming, response, moment, float(dt))
        print(
            f"    stable dt: full={largest_stable_dt(full[:, column], dt_values, config.stability_tol):.6g}, "
            f"predictor={largest_stable_dt(predictor[:, column], dt_values, config.stability_tol):.6g}",
            flush=True,
        )

    return {
        "k": k_values,
        "dt": dt_values,
        "full": full,
        "predictor": predictor,
    }


def largest_stable_dt(radius: Array, dt_values: Array, tol: float) -> float:
    stable = radius <= 1.0 + tol
    if not np.any(stable):
        return 0.0
    return float(np.max(dt_values[stable]))


def global_stable_dt(radius: Array, dt_values: Array, tol: float) -> Array:
    values = np.empty(radius.shape[1], dtype=float)
    for kmax in range(1, radius.shape[1] + 1):
        worst = np.max(radius[:, :kmax], axis=1)
        values[kmax - 1] = largest_stable_dt(worst, dt_values, tol)
    return values


def write_json(path: str, config: Config, data: dict[str, Array]) -> None:
    dt = data["dt"]
    full_global = global_stable_dt(data["full"], dt, config.stability_tol)
    predictor_global = global_stable_dt(
        data["predictor"], dt, config.stability_tol)
    payload = {
        "model": {
            "equation": "h_t = -i k v h + (i g / k) F0'(v) int h dv",
            "full": "RK4 polynomial on the full linear VP operator",
            "predictor": "3/8 RK4 with cubic endpoint-history predicted Poisson feedback",
        },
        "config": asdict(config),
        "k": data["k"].tolist(),
        "dt": dt.tolist(),
        "summary": {
            "full_global_stable_dt": full_global.tolist(),
            "predictor_global_stable_dt": predictor_global.tolist(),
            "rk4_streaming_cfl_dt": (
                math.sqrt(8.0) / (config.vmax * data["k"])
            ).tolist(),
        },
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def plot(path: str, config: Config, data: dict[str, Array]) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    k = data["k"]
    dt = data["dt"]
    full = data["full"]
    predictor = data["predictor"]
    full_global = global_stable_dt(full, dt, config.stability_tol)
    predictor_global = global_stable_dt(
        predictor, dt, config.stability_tol)
    cfl = math.sqrt(8.0) / (config.vmax * k)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 8.7),
                             constrained_layout=True)
    stable_cmap = ListedColormap(["#ffffff", "#b7e4b0"])

    for axis, radius, title in (
        (axes[0, 0], full, "full RK4"),
        (axes[0, 1], predictor, "pure cubic field predictor"),
    ):
        stable = radius <= 1.0 + config.stability_tol
        image = axis.imshow(
            stable.astype(float),
            origin="lower",
            aspect="auto",
            extent=[1, config.kmax, config.dt_min, config.dt_max],
            cmap=stable_cmap,
            vmin=0.0,
            vmax=1.0,
            interpolation="nearest",
        )
        axis.contour(k, dt, radius, levels=[1.0 + config.stability_tol],
                     colors="#d62728", linewidths=1.1)
        axis.plot(k, cfl, ":", color="#444444", linewidth=1.4,
                  label=r"$\sqrt{8}/(k v_{max})$")
        axis.set_title(title)
        axis.set_xlabel("Fourier mode k")
        axis.set_ylabel(r"$\Delta t$")
        axis.grid(alpha=0.22)
        axis.legend(fontsize="small", loc="upper right")
        colorbar = fig.colorbar(image, ax=axis, ticks=[0, 1])
        colorbar.ax.set_yticklabels(["unstable", "stable"])

    axes[1, 0].plot(k, full_global, color="#111111", linewidth=2.0,
                    label="full RK4")
    axes[1, 0].plot(k, predictor_global, color="#4c78a8", linewidth=2.0,
                    label="pure predictor")
    axes[1, 0].plot(k, cfl, ":", color="#555555", linewidth=1.5,
                    label=r"$\sqrt{8}/(k v_{max})$")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_xlabel(r"$K=k_{max}$")
    axes[1, 0].set_ylabel("largest dt stable for all modes 1..K")
    axes[1, 0].set_title("Global stability limit vs included mode range")
    axes[1, 0].grid(True, which="both", alpha=0.25)
    axes[1, 0].legend(fontsize="small")

    axes[1, 1].plot(k, full_global * k * config.vmax,
                    color="#111111", linewidth=2.0, label="full RK4")
    axes[1, 1].plot(k, predictor_global * k * config.vmax,
                    color="#4c78a8", linewidth=2.0, label="pure predictor")
    axes[1, 1].axhline(math.sqrt(8.0), color="#555555", linestyle=":",
                       linewidth=1.5, label=r"$\sqrt{8}$")
    axes[1, 1].set_xlabel(r"$K=k_{max}$")
    axes[1, 1].set_ylabel(r"$\Delta t\,K\,v_{max}$")
    axes[1, 1].set_title("CFL-scaled global limit")
    axes[1, 1].grid(alpha=0.25)
    axes[1, 1].legend(fontsize="small")

    fig.suptitle(
        "Linearized 1D1V Vlasov-Poisson stability regions\n"
        + rf"$N_v={config.nv}$, $v_{{max}}={config.vmax:g}$, "
        + rf"$g={config.coupling:g}$, Maxwellian background",
        fontsize=13,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nv", type=int, default=28)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--kmax", type=int, default=64)
    parser.add_argument("--dt-min", type=float, default=0.0005)
    parser.add_argument("--dt-max", type=float, default=0.5)
    parser.add_argument("--num-dt", type=int, default=220)
    parser.add_argument(
        "--dt-power",
        type=float,
        default=2.0,
        help="Use dt = dt_min + (dt_max-dt_min)*s**dt_power.",
    )
    parser.add_argument("--coupling", type=float, default=1.0)
    parser.add_argument("--stability-tol", type=float, default=1.0e-10)
    parser.add_argument(
        "--output",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "linear_vp_kmax_rk4_predictor_stability.json",
    )
    parser.add_argument(
        "--plot",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "linear_vp_kmax_rk4_predictor_stability.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Config(
        nv=args.nv,
        vmax=args.vmax,
        kmax=args.kmax,
        dt_min=args.dt_min,
        dt_max=args.dt_max,
        num_dt=args.num_dt,
        dt_power=args.dt_power,
        coupling=args.coupling,
        stability_tol=args.stability_tol,
    )
    data = scan(config)
    write_json(args.output, config, data)
    plot(args.plot, config, data)

    dt = data["dt"]
    full_global = global_stable_dt(data["full"], dt, config.stability_tol)
    predictor_global = global_stable_dt(
        data["predictor"], dt, config.stability_tol)

    print(args.output)
    print(args.plot)
    for target in (1, 2, 4, 8, 16, 32, 64):
        if target <= config.kmax:
            index = target - 1
            print(
                f"kmax={target:3d}: "
                f"full_dt={full_global[index]:.6g}, "
                f"predictor_dt={predictor_global[index]:.6g}, "
                f"full_CFL={full_global[index] * target * config.vmax:.6g}, "
                f"predictor_CFL={predictor_global[index] * target * config.vmax:.6g}",
                flush=True,
            )


if __name__ == "__main__":
    main()
