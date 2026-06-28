"""Multimode linearized Vlasov-Poisson stability for low-rank field reuse.

The model linearizes 1D1V Vlasov-Poisson around a Maxwellian and keeps
independent spatial Fourier modes k=1,...,kmax.  For each k,

    h_t = -i k v h + (i/k) F0'(v) int h dv.

The 1/k factor is the actual electric-field response of Poisson.  The plotted
low-rank Galerkin model assumes the recycled field subspace captures the first
``rank`` low-k Poisson modes exactly and leaves higher modes on the cubic
endpoint predictor.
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
    rank: int
    dt_min: float
    dt_max: float
    num_dt: int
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


def linearized_blocks(k: int,
                      v: Array,
                      weights: Array,
                      coupling: float) -> tuple[Array, Array, Array, Array]:
    streaming = -1j * float(k) * np.diag(v)
    moment = weights.reshape(1, -1).astype(complex)
    response = (1j * coupling / float(k)) * maxwellian_prime(v).reshape(-1, 1)
    operator = streaming + response @ moment
    return operator, streaming, response, moment


def rk4_polynomial_matrix(operator: Array, dt: float) -> Array:
    identity = np.eye(operator.shape[0], dtype=complex)
    z = dt * operator
    z2 = z @ z
    z3 = z2 @ z
    z4 = z3 @ z
    return identity + z + 0.5 * z2 + z3 / 6.0 + z4 / 24.0


def full_rk4_radius(operator: Array, dt: float) -> float:
    values = np.linalg.eigvals(rk4_polynomial_matrix(operator, dt))
    return float(np.max(np.abs(values)))


def rk4_radius_from_eigenvalues(eigenvalues: Array, dt_values: Array) -> Array:
    z = dt_values[:, None] * eigenvalues[None, :]
    polynomial = 1.0 + z + 0.5 * z * z + z ** 3 / 6.0 + z ** 4 / 24.0
    return np.max(np.abs(polynomial), axis=1)


def rk38_reconstruction_matrix(streaming: Array,
                               response: Array,
                               moment: Array,
                               dt: float,
                               alpha: float) -> Array:
    """History map for RK 3/8 with predicted/corrected Poisson feedback.

    alpha=1 uses the current stage charge in the field response, matching full
    feedback for this single Fourier mode.  alpha=0 uses only cubic endpoint
    history prediction.
    """
    n = streaming.shape[0]
    y0 = current_map(n)
    pred0 = history_map(n, 0.0)
    pred1 = history_map(n, 1.0 / 3.0)
    pred2 = history_map(n, 2.0 / 3.0)
    pred3 = history_map(n, 1.0)

    def rhs(stage_state: Array, predicted_state: Array) -> Array:
        rho = (
            alpha * (moment @ stage_state)
            + (1.0 - alpha) * (moment @ predicted_state)
        )
        return streaming @ stage_state + response @ rho

    k1 = rhs(y0, pred0)
    y2 = y0 + (dt / 3.0) * k1
    k2 = rhs(y2, pred1)
    y3 = y0 + dt * ((-1.0 / 3.0) * k1 + k2)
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


def reconstruction_radius(streaming: Array,
                          response: Array,
                          moment: Array,
                          dt: float,
                          alpha: float) -> float:
    matrix = rk38_reconstruction_matrix(streaming, response, moment, dt, alpha)
    values = np.linalg.eigvals(matrix)
    return float(np.max(np.abs(values)))


def scan(config: Config) -> dict:
    v, weights = velocity_grid(config.nv, config.vmax)
    k_values = np.arange(1, config.kmax + 1)
    dt_values = np.linspace(config.dt_min, config.dt_max, config.num_dt)
    full = np.empty((config.num_dt, config.kmax), dtype=float)
    cubic = np.empty_like(full)
    galerkin = np.empty_like(full)

    for j, k in enumerate(k_values):
        print(f"[{j + 1:02d}/{config.kmax:02d}] scanning k={int(k)}",
              flush=True)
        operator, streaming, response, moment = linearized_blocks(
            int(k), v, weights, config.coupling)
        full[:, j] = rk4_radius_from_eigenvalues(
            np.linalg.eigvals(operator), dt_values)
        for i, dt in enumerate(dt_values):
            cubic[i, j] = reconstruction_radius(streaming, response, moment,
                                                float(dt), 0.0)
        if k <= config.rank:
            galerkin[:, j] = full[:, j]
        else:
            galerkin[:, j] = cubic[:, j]
        print(
            f"    max rho: full={np.max(full[:, j]):.6e}, "
            f"cubic={np.max(cubic[:, j]):.6e}, "
            f"galerkin={np.max(galerkin[:, j]):.6e}",
            flush=True,
        )

    return {
        "k": k_values,
        "dt": dt_values,
        "full": full,
        "cubic": cubic,
        "galerkin": galerkin,
        "field_e_response": 1.0 / k_values.astype(float),
        "field_phi_response": 1.0 / (k_values.astype(float) ** 2),
    }


def stable_dt_by_mode(rho: Array, dt_values: Array, tol: float) -> Array:
    stable_dt = np.zeros(rho.shape[1], dtype=float)
    for j in range(rho.shape[1]):
        stable = rho[:, j] <= 1.0 + tol
        if np.any(stable):
            stable_dt[j] = float(np.max(dt_values[stable]))
    return stable_dt


def stable_mode_count(rho: Array, tol: float) -> Array:
    return np.sum(rho <= 1.0 + tol, axis=1)


def first_unstable_dt(rho: Array, dt_values: Array, tol: float) -> float | None:
    overall = np.max(rho, axis=1)
    unstable = np.nonzero(overall > 1.0 + tol)[0]
    if unstable.size == 0:
        return None
    return float(dt_values[int(unstable[0])])


def write_json(path: str, config: Config, data: dict) -> None:
    payload = {
        "config": asdict(config),
        "k": data["k"].tolist(),
        "dt": data["dt"].tolist(),
        "full": data["full"].tolist(),
        "cubic": data["cubic"].tolist(),
        "galerkin": data["galerkin"].tolist(),
        "field_e_response": data["field_e_response"].tolist(),
        "field_phi_response": data["field_phi_response"].tolist(),
    }
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def plot(path: str, config: Config, data: dict) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    k_values = data["k"]
    dt_values = data["dt"]
    methods = [
        ("full", "full RK4"),
        ("galerkin", f"low-rank Galerkin, rank={config.rank}"),
    ]

    fig = plt.figure(figsize=(13.4, 9.6), constrained_layout=True)
    spec = fig.add_gridspec(2, 2, height_ratios=(1.0, 0.82))
    ax_full = fig.add_subplot(spec[0, 0])
    ax_gal = fig.add_subplot(spec[0, 1])
    ax_boundary = fig.add_subplot(spec[1, 0])
    ax_count = fig.add_subplot(spec[1, 1])

    for axis, (key, title) in zip((ax_full, ax_gal), methods):
        rho = data[key]
        image = axis.imshow(
            np.log10(np.maximum(rho - 1.0, 1.0e-14)),
            origin="lower",
            aspect="auto",
            extent=[1, config.kmax, config.dt_min, config.dt_max],
            cmap="magma",
            vmin=-12,
            vmax=0,
        )
        axis.contour(k_values, dt_values, rho, levels=[1.0 + config.stability_tol],
                     colors="cyan", linewidths=1.1)
        axis.axvline(config.rank + 0.5, color="#75c9c8", linestyle="--",
                     linewidth=1.0,
                     label="captured low-k modes" if key == "galerkin" else None)
        axis.set_title(title)
        axis.set_xlabel("spatial Fourier mode k")
        axis.set_ylabel("dt")
        axis.grid(True, alpha=0.2)
        if key == "galerkin":
            axis.legend(fontsize="small")
        fig.colorbar(image, ax=axis,
                     label=r"$\log_{10}\max(\rho-1,10^{-14})$")

    full_stable_dt = stable_dt_by_mode(data["full"], dt_values,
                                       config.stability_tol)
    cubic_stable_dt = stable_dt_by_mode(data["cubic"], dt_values,
                                        config.stability_tol)
    gal_stable_dt = stable_dt_by_mode(data["galerkin"], dt_values,
                                      config.stability_tol)
    cfl_reference = 2.8284271247461903 / (config.vmax * k_values)

    ax_boundary.plot(k_values, full_stable_dt, color="#111111",
                     linewidth=1.8, label="full RK4")
    ax_boundary.plot(k_values, gal_stable_dt, color="#f58518",
                     linewidth=1.8, label=f"Galerkin rank {config.rank}")
    ax_boundary.plot(k_values, cubic_stable_dt, "--", color="#4c78a8",
                     linewidth=1.3, label="cubic predictor only")
    ax_boundary.plot(k_values, cfl_reference, ":", color="#666666",
                     linewidth=1.5, label=r"$2.828/(k v_{max})$")
    ax_boundary.axvline(config.rank + 0.5, color="#999999", linestyle="--",
                        linewidth=1.0)
    ax_boundary.set_yscale("log")
    ax_boundary.set_xlabel("spatial Fourier mode k")
    ax_boundary.set_ylabel("largest stable dt in scan")
    ax_boundary.set_title("Per-mode stability boundary")
    ax_boundary.grid(True, which="both", alpha=0.25)
    ax_boundary.legend(fontsize="small")

    ax_count.plot(dt_values, stable_mode_count(data["full"], config.stability_tol),
                  color="#111111", linewidth=1.8, label="full RK4")
    ax_count.plot(dt_values, stable_mode_count(data["galerkin"], config.stability_tol),
                  color="#f58518", linewidth=1.8,
                  label=f"Galerkin rank {config.rank}")
    ax_count.plot(dt_values, stable_mode_count(data["cubic"], config.stability_tol),
                  "--", color="#4c78a8", linewidth=1.3,
                  label="cubic predictor only")
    ax_response = ax_count.twinx()
    ax_response.plot(k_values / config.kmax * (config.dt_max - config.dt_min)
                     + config.dt_min,
                     data["field_e_response"],
                     ":", color="#777777", linewidth=1.2,
                     label=r"$|E_k/\rho_k|\sim 1/k$")
    ax_response.plot(k_values / config.kmax * (config.dt_max - config.dt_min)
                     + config.dt_min,
                     data["field_phi_response"],
                     "-.", color="#999999", linewidth=1.0,
                     label=r"$|\phi_k/\rho_k|\sim 1/k^2$")
    ax_count.set_xlabel("dt")
    ax_count.set_ylabel(f"stable modes out of {config.kmax}")
    ax_response.set_ylabel("Poisson modal response")
    ax_count.set_title("Overall stability range across all modes")
    ax_count.grid(True, alpha=0.25)
    lines, labels = ax_count.get_legend_handles_labels()
    lines2, labels2 = ax_response.get_legend_handles_labels()
    ax_count.legend(lines + lines2, labels + labels2, fontsize="small",
                    loc="center left")

    fig.suptitle(
        f"{config.kmax}-mode linearized Vlasov-Poisson stability "
        "with Poisson modal decay\n"
        + rf"$h_t=-ikvh+(i/k)F_0'(v)\int h\,dv$, "
        + rf"$N_v={config.nv}$, $v_{{max}}={config.vmax}$",
        fontsize=13,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nv", type=int, default=20)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--kmax", type=int, default=32)
    parser.add_argument("--rank", type=int, default=4)
    parser.add_argument("--dt-min", type=float, default=0.001)
    parser.add_argument("--dt-max", type=float, default=0.06)
    parser.add_argument("--num-dt", type=int, default=90)
    parser.add_argument("--coupling", type=float, default=1.0)
    parser.add_argument("--stability-tol", type=float, default=1.0e-10)
    parser.add_argument(
        "--output",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "vlasov_poisson_linear_32mode_stability_rank4.json",
    )
    parser.add_argument(
        "--plot",
        default="kinetic_time_schemes/mms/vlasov_poisson/"
        "vlasov_poisson_linear_32mode_stability_rank4.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = Config(
        nv=args.nv,
        vmax=args.vmax,
        kmax=args.kmax,
        rank=args.rank,
        dt_min=args.dt_min,
        dt_max=args.dt_max,
        num_dt=args.num_dt,
        coupling=args.coupling,
        stability_tol=args.stability_tol,
    )
    data = scan(config)
    write_json(args.output, config, data)
    plot(args.plot, config, data)

    print(args.output)
    print(args.plot)
    for key, label in (
        ("full", "full RK4"),
        ("cubic", "cubic predictor"),
        ("galerkin", f"Galerkin rank {config.rank}"),
    ):
        first_bad = first_unstable_dt(data[key], data["dt"], config.stability_tol)
        worst = float(np.max(data[key]))
        if first_bad is None:
            print(f"{label:20s} stable through dt={config.dt_max:.6g}, max rho={worst:.6e}")
        else:
            print(f"{label:20s} first unstable dt={first_bad:.6g}, max rho={worst:.6e}")


if __name__ == "__main__":
    main()
