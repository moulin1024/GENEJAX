"""Linearized 1D1V Vlasov-Poisson stability around a Maxwellian.

For one nonzero spatial Fourier mode k, linearizing

    f_t + v f_x + E f_v = 0,      E_x = rho

around the normalized Maxwellian F0(v) gives

    h_t = -i k v h - E_k F0'(v),
    E_k = -i / k * int h dv.

After velocity quadrature this is a dense rank-one perturbation of the
streaming operator.  The script forms amplification matrices for endpoint
history schemes and compares their spectral radii.

Important limitation: for a single Fourier mode, the electric-field response
is scalar.  A Galerkin field subspace either contains that mode, in which case
the correction is exact and matches full RK4, or it misses it, in which case it
reduces to the predictor-only path.  The ``galerkin-alpha`` option represents
this mode coverage: 1 means captured, 0 means missed.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import asdict, dataclass

import numpy as np


Array = np.ndarray


@dataclass
class ScanConfig:
    nv: int
    vmax: float
    k_min: float
    k_max: float
    num_k: int
    dt_min: float
    dt_max: float
    num_dt: int
    coupling: float
    galerkin_alpha: float


@dataclass
class ScanRecord:
    method: str
    k: float
    dt: float
    spectral_radius: float
    max_real_part: float
    unstable_count: int
    dimension: int


def velocity_grid(nv: int, vmax: float) -> tuple[Array, Array]:
    """Uniform velocity grid and trapezoidal quadrature weights."""
    if nv < 3:
        raise ValueError("nv must be at least 3")
    v = np.linspace(-vmax, vmax, nv)
    dv = v[1] - v[0]
    weights = np.full(nv, dv)
    weights[0] *= 0.5
    weights[-1] *= 0.5
    return v, weights


def maxwellian(v: Array) -> Array:
    return np.exp(-0.5 * v * v) / np.sqrt(2.0 * np.pi)


def maxwellian_prime(v: Array) -> Array:
    return -v * maxwellian(v)


def lagrange_weights(stage: float) -> Array:
    """Cubic endpoint-history weights at stages 0, -1, -2, -3."""
    nodes = np.asarray([0.0, -1.0, -2.0, -3.0])
    weights = np.ones(4, dtype=float)
    for i, node_i in enumerate(nodes):
        for j, node_j in enumerate(nodes):
            if i != j:
                weights[i] *= (stage - node_j) / (node_i - node_j)
    return weights


def linearized_vlasov_poisson_blocks(k: float,
                                     v: Array,
                                     weights: Array,
                                     coupling: float
                                     ) -> tuple[Array, Array, Array, Array]:
    """Return full operator A and the split A = T + b c.

    ``c h`` is the charge moment, ``b`` maps a scalar charge moment to the
    linearized force term.  The sign convention is E_k = -i rho_k/k.
    """
    if abs(k) < 1.0e-14:
        raise ValueError("k must be nonzero for Poisson field response")
    streaming = -1j * k * np.diag(v)
    moment = weights.reshape(1, -1).astype(complex)
    response = (1j * coupling / k) * maxwellian_prime(v).reshape(-1, 1)
    operator = streaming + response @ moment
    return operator, streaming, response, moment


def rk4_matrix(operator: Array, dt: float) -> Array:
    identity = np.eye(operator.shape[0], dtype=complex)
    z = dt * operator
    return identity + z + 0.5 * (z @ z) + (z @ z @ z) / 6.0 + (
        z @ z @ z @ z) / 24.0


def full_rk4_companion(operator: Array, dt: float) -> Array:
    """Augmented four-history map for full RK4."""
    n = operator.shape[0]
    matrix = np.zeros((4 * n, 4 * n), dtype=complex)
    matrix[:n, :n] = rk4_matrix(operator, dt)
    matrix[n:2 * n, :n] = np.eye(n, dtype=complex)
    matrix[2 * n:3 * n, n:2 * n] = np.eye(n, dtype=complex)
    matrix[3 * n:4 * n, 2 * n:3 * n] = np.eye(n, dtype=complex)
    return matrix


def am4_pece_companion(operator: Array, dt: float) -> Array:
    """AB4 predictor plus one AM4 corrector on the full coupled operator."""
    n = operator.shape[0]
    identity = np.eye(n, dtype=complex)
    z = dt * operator
    predicted = [
        identity + 55.0 * z / 24.0,
        -59.0 * z / 24.0,
        37.0 * z / 24.0,
        -9.0 * z / 24.0,
    ]
    first = [
        identity + 19.0 * z / 24.0,
        -5.0 * z / 24.0,
        z / 24.0,
        np.zeros((n, n), dtype=complex),
    ]
    for i, block in enumerate(predicted):
        first[i] = first[i] + (9.0 * z / 24.0) @ block

    matrix = np.zeros((4 * n, 4 * n), dtype=complex)
    for i, block in enumerate(first):
        matrix[:n, i * n:(i + 1) * n] = block
    matrix[n:2 * n, :n] = identity
    matrix[2 * n:3 * n, n:2 * n] = identity
    matrix[3 * n:4 * n, 2 * n:3 * n] = identity
    return matrix


def history_map(n: int, stage: float) -> Array:
    """Map [h_n, h_{n-1}, h_{n-2}, h_{n-3}] to cubic endpoint prediction."""
    weights = lagrange_weights(stage)
    matrix = np.zeros((n, 4 * n), dtype=complex)
    identity = np.eye(n, dtype=complex)
    for i, weight in enumerate(weights):
        matrix[:, i * n:(i + 1) * n] = weight * identity
    return matrix


def current_map(n: int) -> Array:
    matrix = np.zeros((n, 4 * n), dtype=complex)
    matrix[:, :n] = np.eye(n, dtype=complex)
    return matrix


def reconstruction_companion(streaming: Array,
                             response: Array,
                             moment: Array,
                             dt: float,
                             galerkin_alpha: float) -> Array:
    """One-step map for cubic-predicted fields plus optional correction.

    Stage field source:

        rho_stage = rho_pred + alpha * (rho(h_stage) - rho_pred).

    alpha=0 is pure cubic predictor.  alpha=1 is the captured single-mode
    Galerkin correction, hence exact field feedback for this Fourier mode.
    """
    n = streaming.shape[0]
    y0 = current_map(n)
    pred0 = history_map(n, 0.0)
    pred13 = history_map(n, 1.0 / 3.0)
    pred23 = history_map(n, 2.0 / 3.0)
    pred1 = history_map(n, 1.0)

    def rhs(stage_state: Array, predicted_state: Array) -> Array:
        rho_stage = (
            galerkin_alpha * (moment @ stage_state)
            + (1.0 - galerkin_alpha) * (moment @ predicted_state)
        )
        return streaming @ stage_state + response @ rho_stage

    k1 = rhs(y0, pred0)
    y2 = y0 + (dt / 3.0) * k1
    k2 = rhs(y2, pred13)
    y3 = y0 + dt * ((-1.0 / 3.0) * k1 + k2)
    k3 = rhs(y3, pred23)
    y4 = y0 + dt * (k1 - k2 + k3)
    k4 = rhs(y4, pred1)
    ynext = y0 + (dt / 8.0) * (k1 + 3.0 * k2 + 3.0 * k3 + k4)

    matrix = np.zeros((4 * n, 4 * n), dtype=complex)
    matrix[:n, :] = ynext
    matrix[n:2 * n, :n] = np.eye(n, dtype=complex)
    matrix[2 * n:3 * n, n:2 * n] = np.eye(n, dtype=complex)
    matrix[3 * n:4 * n, 2 * n:3 * n] = np.eye(n, dtype=complex)
    return matrix


def spectrum_record(method: str, k: float, dt: float, matrix: Array) -> ScanRecord:
    eigvals = np.linalg.eigvals(matrix)
    radii = np.abs(eigvals)
    return ScanRecord(
        method=method,
        k=float(k),
        dt=float(dt),
        spectral_radius=float(np.max(radii)),
        max_real_part=float(np.max(eigvals.real)),
        unstable_count=int(np.count_nonzero(radii > 1.0 + 1.0e-10)),
        dimension=int(matrix.shape[0]),
    )


def scan(config: ScanConfig) -> list[ScanRecord]:
    v, weights = velocity_grid(config.nv, config.vmax)
    records: list[ScanRecord] = []
    for dt in np.linspace(config.dt_min, config.dt_max, config.num_dt):
        for k in np.linspace(config.k_min, config.k_max, config.num_k):
            operator, streaming, response, moment = linearized_vlasov_poisson_blocks(
                k, v, weights, config.coupling)
            matrices = {
                "full": full_rk4_companion(operator, dt),
                "am4": am4_pece_companion(operator, dt),
                "cubic": reconstruction_companion(streaming, response, moment,
                                                   dt, 0.0),
                "galerkin": reconstruction_companion(streaming, response,
                                                      moment, dt,
                                                      config.galerkin_alpha),
            }
            for method, matrix in matrices.items():
                records.append(spectrum_record(method, k, dt, matrix))
    return records


def plot_scan(records: list[ScanRecord], config: ScanConfig, path: str) -> None:
    import matplotlib.pyplot as plt

    methods = ["full", "am4", "cubic", "galerkin"]
    k_values = np.linspace(config.k_min, config.k_max, config.num_k)
    dt_values = np.linspace(config.dt_min, config.dt_max, config.num_dt)
    record_map = {(r.method, r.k, r.dt): r for r in records}

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2), constrained_layout=True)
    axes = axes.ravel()
    for ax, method in zip(axes, methods):
        rho = np.empty((config.num_dt, config.num_k), dtype=float)
        for i, dt in enumerate(dt_values):
            for j, k in enumerate(k_values):
                rho[i, j] = record_map[(method, float(k), float(dt))].spectral_radius
        if config.num_dt == 1:
            ax.plot(k_values, rho[0], lw=2.0)
            ax.axhline(1.0, color="black", lw=0.9, ls="--")
            ax.set_xlabel(r"$k$")
            ax.set_ylabel(r"$\rho(G)$")
        elif config.num_k == 1:
            ax.plot(dt_values, rho[:, 0], lw=2.0)
            ax.axhline(1.0, color="black", lw=0.9, ls="--")
            ax.set_xlabel(r"$\Delta t$")
            ax.set_ylabel(r"$\rho(G)$")
        else:
            image = ax.imshow(
                np.log10(np.maximum(rho - 1.0, 1.0e-14)),
                origin="lower",
                aspect="auto",
                extent=[config.k_min, config.k_max,
                        config.dt_min, config.dt_max],
                cmap="magma",
                vmin=-12,
                vmax=0,
            )
            ax.contour(k_values, dt_values, rho, levels=[1.0],
                       colors="cyan", linewidths=1.0)
            fig.colorbar(image, ax=ax, label=r"$\log_{10}\max(\rho-1,10^{-14})$")
            ax.set_xlabel(r"$k$")
            ax.set_ylabel(r"$\Delta t$")
        ax.set_title(method)
        ax.grid(alpha=0.25)
    fig.suptitle(
        "Linearized Vlasov-Poisson around Maxwellian "
        + rf"($N_v={config.nv}$, $v_{{max}}={config.vmax}$)",
        fontsize=12,
    )
    fig.savefig(path, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stability scan for linearized Vlasov-Poisson around a Maxwellian.")
    parser.add_argument("--nv", type=int, default=48)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--k-min", type=float, default=0.2)
    parser.add_argument("--k-max", type=float, default=2.0)
    parser.add_argument("--num-k", type=int, default=32)
    parser.add_argument("--dt-min", type=float, default=0.02)
    parser.add_argument("--dt-max", type=float, default=0.2)
    parser.add_argument("--num-dt", type=int, default=24)
    parser.add_argument("--coupling", type=float, default=1.0)
    parser.add_argument("--galerkin-alpha", type=float, default=1.0,
                        help="single-mode Galerkin coverage: 1=captured, 0=missed")
    parser.add_argument("--output", default=None)
    parser.add_argument("--plot", default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ScanConfig(
        nv=args.nv,
        vmax=args.vmax,
        k_min=args.k_min,
        k_max=args.k_max,
        num_k=args.num_k,
        dt_min=args.dt_min,
        dt_max=args.dt_max,
        num_dt=args.num_dt,
        coupling=args.coupling,
        galerkin_alpha=args.galerkin_alpha,
    )
    records = scan(config)
    payload = {
        "config": asdict(config),
        "records": [asdict(record) for record in records],
    }

    output = args.output
    if output is None:
        output = os.path.join(tempfile.gettempdir(),
                              "vlasov_poisson_linear_maxwellian_stability.json")
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)

    plot = args.plot
    if plot is None:
        plot = os.path.join(tempfile.gettempdir(),
                            "vlasov_poisson_linear_maxwellian_stability.png")
    plot_scan(records, config, plot)

    worst_by_method: dict[str, ScanRecord] = {}
    for record in records:
        current = worst_by_method.get(record.method)
        if current is None or record.spectral_radius > current.spectral_radius:
            worst_by_method[record.method] = record

    print(f"Wrote {output}")
    print(f"Wrote {plot}")
    for method in ["full", "am4", "cubic", "galerkin"]:
        record = worst_by_method[method]
        print(
            f"{method:8s} max rho={record.spectral_radius:.6e} "
            f"at k={record.k:.4g}, dt={record.dt:.4g}, "
            f"unstable={record.unstable_count}/{record.dimension}"
        )


if __name__ == "__main__":
    main()
