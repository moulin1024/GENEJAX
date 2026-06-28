"""Theory-only stability plots for the VP predictor/corrector discussion."""

from __future__ import annotations

import math
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np


def rk4_38_stability_polynomial(z: np.ndarray) -> np.ndarray:
    return 1.0 + z + 0.5 * z**2 + z**3 / 6.0 + z**4 / 24.0


def lagrange_weights(c: np.ndarray) -> list[np.ndarray]:
    nodes = np.asarray([0.0, -1.0, -2.0, -3.0])
    weights = []
    for i, node_i in enumerate(nodes):
        weight = np.ones_like(c, dtype=float)
        for j, node_j in enumerate(nodes):
            if i != j:
                weight *= (c - node_j) / (node_i - node_j)
        weights.append(weight)
    return weights


def scalar_split_companion(z_stream: complex,
                           z_feedback: complex,
                           alpha: float) -> np.ndarray:
    """Companion matrix for RK4 3/8 with cubic predicted field feedback.

    The scalar split model is

        y' = s y + r y,

    but stage feedback uses

        r [alpha * y_stage + (1-alpha) * y_pred(stage)].

    alpha=0 is pure cubic prediction, alpha=1 is full same-stage feedback.
    """
    history = np.eye(4, dtype=complex)

    def predict(stage: float) -> np.ndarray:
        return sum(weight * history[index]
                   for index, weight in enumerate(
                       [weights_at_stage(stage)[i] for i in range(4)]))

    def rhs(stage_state: np.ndarray, predicted_state: np.ndarray) -> np.ndarray:
        feedback_state = alpha * stage_state + (1.0 - alpha) * predicted_state
        return z_stream * stage_state + z_feedback * feedback_state

    y0 = history[0]
    k1 = rhs(y0, predict(0.0))
    y2 = y0 + k1 / 3.0
    k2 = rhs(y2, predict(1.0 / 3.0))
    y3 = y0 + (-k1 / 3.0 + k2)
    k3 = rhs(y3, predict(2.0 / 3.0))
    y4 = y0 + (k1 - k2 + k3)
    k4 = rhs(y4, predict(1.0))
    ynext = y0 + (k1 + 3.0 * k2 + 3.0 * k3 + k4) / 8.0

    matrix = np.zeros((4, 4), dtype=complex)
    matrix[0, :] = ynext
    matrix[1, 0] = 1.0
    matrix[2, 1] = 1.0
    matrix[3, 2] = 1.0
    return matrix


def scalar_recovery_companion(z: complex, alpha: float) -> np.ndarray:
    """Companion matrix for scalar y'=lambda y with recovered stage feedback.

    Stage slopes are evaluated as

        k_i = z [alpha * y_i + (1-alpha) * y_pred(c_i)],

    where z=lambda dt and y_pred is the cubic endpoint-history extrapolation.
    alpha=0 is pure extrapolation; alpha=1 is ordinary RK4 3/8-rule.
    """
    history = np.eye(4, dtype=complex)

    def predict(stage: float) -> np.ndarray:
        weights = weights_at_stage(stage)
        return sum(weight * history[index]
                   for index, weight in enumerate(weights))

    def rhs(stage_state: np.ndarray, predicted_state: np.ndarray) -> np.ndarray:
        return z * (alpha * stage_state + (1.0 - alpha) * predicted_state)

    y0 = history[0]
    k1 = rhs(y0, predict(0.0))
    y2 = y0 + k1 / 3.0
    k2 = rhs(y2, predict(1.0 / 3.0))
    y3 = y0 + (-k1 / 3.0 + k2)
    k3 = rhs(y3, predict(2.0 / 3.0))
    y4 = y0 + (k1 - k2 + k3)
    k4 = rhs(y4, predict(1.0))
    ynext = y0 + (k1 + 3.0 * k2 + 3.0 * k3 + k4) / 8.0

    matrix = np.zeros((4, 4), dtype=complex)
    matrix[0, :] = ynext
    matrix[1, 0] = 1.0
    matrix[2, 1] = 1.0
    matrix[3, 2] = 1.0
    return matrix


@lru_cache(maxsize=None)
def weights_at_stage(stage: float) -> tuple[float, float, float, float]:
    c = np.asarray([stage], dtype=float)
    return tuple(float(weight[0]) for weight in lagrange_weights(c))


def spectral_radius(matrix: np.ndarray) -> float:
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = Path(tempfile.gettempdir()) / "kinetic_time_schemes_matplotlib"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache_dir)
    import matplotlib

    matplotlib.use("Agg")


def plot_rk4_stability(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    real = np.linspace(-4.0, 2.0, 700)
    imag = np.linspace(-4.0, 4.0, 700)
    x, y = np.meshgrid(real, imag)
    z = x + 1j * y
    radius = np.abs(rk4_38_stability_polynomial(z))

    fig, ax = plt.subplots(figsize=(6.4, 5.2), constrained_layout=True)
    ax.contourf(x, y, radius <= 1.0, levels=[-0.5, 0.5, 1.5],
                colors=["white", "#d8ecff"])
    ax.contour(x, y, radius, levels=[1.0], colors=["#1f4e79"], linewidths=1.8)
    ax.axhline(0.0, color="black", linewidth=0.7)
    ax.axvline(0.0, color="black", linewidth=0.7)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel(r"$\Re z$")
    ax.set_ylabel(r"$\Im z$")
    ax.set_title("RK4 3/8-rule stability region")
    ax.grid(alpha=0.2)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_predictor_weights(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    c = np.linspace(0.0, 1.0, 400)
    weights = lagrange_weights(c)
    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    for index, weight in enumerate(weights):
        ax.plot(c, weight, label=rf"$L_{index}(c)$")
    for stage in [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]:
        ax.axvline(stage, color="black", alpha=0.18, linewidth=0.8)
    ax.axhline(0.0, color="black", linewidth=0.7)
    ax.set_xlabel("RK stage c")
    ax.set_ylabel("history weight")
    ax.set_title("Cubic endpoint-history predictor weights")
    ax.legend(ncols=2)
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_split_feedback(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    # A small theory-only split model: streaming contributes an imaginary
    # frequency and field feedback contributes a real restoring/damping part.
    omega = 2.2
    gamma = 1.0
    scales = np.linspace(0.0, 1.2, 500)
    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]

    fig, ax = plt.subplots(figsize=(6.8, 4.5), constrained_layout=True)
    for alpha in alphas:
        radii = []
        for scale in scales:
            z_stream = 1j * omega * scale
            z_feedback = -gamma * scale
            matrix = scalar_split_companion(z_stream, z_feedback, alpha)
            radii.append(spectral_radius(matrix))
        label = "full feedback" if math.isclose(alpha, 1.0) else (
            "pure prediction" if math.isclose(alpha, 0.0)
            else rf"$\alpha={alpha:g}$")
        ax.plot(scales, radii, label=label)
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0)
    ax.set_xlabel("time-step scale")
    ax.set_ylabel("companion spectral radius")
    ax.set_title("Theory toy: restoring same-stage field feedback")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_recovery_complex_regions(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    alphas = [0.0, 0.25, 0.5, 0.75, 1.0]
    real = np.linspace(-4.0, 2.0, 180)
    imag = np.linspace(-4.0, 4.0, 180)
    x, y = np.meshgrid(real, imag)
    z_values = x + 1j * y

    fig, axes = plt.subplots(2, 3, figsize=(11.2, 7.0),
                             constrained_layout=True)
    axes_flat = axes.ravel()
    for axis, alpha in zip(axes_flat, alphas):
        radii = np.empty_like(x, dtype=float)
        for index in np.ndindex(x.shape):
            radii[index] = spectral_radius(
                scalar_recovery_companion(z_values[index], alpha))
        axis.contourf(x, y, radii <= 1.0, levels=[-0.5, 0.5, 1.5],
                      colors=["white", "#d8ecff"])
        axis.contour(x, y, radii, levels=[1.0], colors=["#1f4e79"],
                     linewidths=1.4)
        axis.axhline(0.0, color="black", linewidth=0.6)
        axis.axvline(0.0, color="black", linewidth=0.6)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(real[0], real[-1])
        axis.set_ylim(imag[0], imag[-1])
        title = "pure extrapolation" if alpha == 0.0 else (
            "full RK4 3/8" if alpha == 1.0 else rf"recovery $\alpha={alpha:g}$")
        axis.set_title(title)
        axis.set_xlabel(r"$\Re z$")
        axis.set_ylabel(r"$\Im z$")
        axis.grid(alpha=0.18)
    axes_flat[-1].axis("off")
    fig.suptitle(
        "Complex-plane stability regions for cubic extrapolation "
        "with recovered same-stage feedback",
        fontsize=13,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def rank_to_capture(rank: int | None, smoothness: float = 2.0) -> float:
    """Prior capture fraction from an optimistic normalized tail model."""
    if rank is None:
        return 1.0
    if rank <= 0:
        return 0.0
    tail = (rank + 1.0) ** (-smoothness)
    return float(1.0 - tail)


def conservative_rank_to_capture(rank: int | None,
                                 smoothness: float = 2.0,
                                 rank_scale: float = 8.0,
                                 max_capture: float = 0.94) -> float:
    """Conservative Galerkin capture model with delayed saturation.

    The scale R0 represents the number of modes needed before the recycled
    subspace starts resolving the dominant defect directions.
    """
    if rank is None:
        return 1.0
    if rank <= 0:
        return 0.0
    capture = max_capture * (1.0 - (1.0 + rank / rank_scale) ** (-smoothness))
    return float(capture)


def maxwellian_hermite_force_capture(rank: int | None,
                                     phase: np.ndarray) -> np.ndarray:
    """Energy captured by rank-R Hermite force modes for linearized VP.

    For a Maxwellian equilibrium M(v), the field-force direction is
    d_v M = -v M.  After phase mixing, the relevant weighted velocity profile
    is v exp(-i a v), where a is the dimensionless phase-mixing parameter.

    In the orthonormal probabilists' Hermite basis under the Maxwellian
    weight, the coefficient of mode n >= 1 has squared magnitude

        exp(-a^2) a^(2n-2) (n - a^2)^2 / n!.

    The total weighted energy of v exp(-i a v) is one, so the partial sum gives
    a physics-informed recovery fraction.
    """
    phase = np.asarray(phase, dtype=float)
    if rank is None:
        return np.ones_like(phase)
    if rank <= 0:
        return np.zeros_like(phase)

    a2 = phase * phase
    capture = np.zeros_like(phase)
    damping = np.exp(-a2)
    for mode in range(1, rank + 1):
        capture += (
            damping
            * np.power(a2, mode - 1)
            * (mode - a2) ** 2
            / math.factorial(mode)
        )
    return np.clip(capture, 0.0, 1.0)


def maxwellian_force_hermite_coefficients(phase: np.ndarray,
                                          n_modes: int) -> np.ndarray:
    """Hermite coefficients of v exp(-i a v) in L2(M dv)."""
    phase = np.asarray(phase, dtype=float)
    coeffs = np.empty((phase.size, n_modes), dtype=complex)
    t = -1j * phase
    gaussian = np.exp(-0.5 * phase * phase)
    if n_modes > 0:
        coeffs[:, 0] = t * gaussian
    for mode in range(1, n_modes):
        coeffs[:, mode] = (
            gaussian
            * (mode * t ** (mode - 1) + t ** (mode + 1))
            / math.sqrt(math.factorial(mode))
        )
    return coeffs


def pod_basis_from_phase_mixed_snapshots(pool_size: int = 12,
                                         pool_phase_width: float = 3.0,
                                         n_modes: int = 48
                                         ) -> tuple[np.ndarray, np.ndarray]:
    """POD basis from a pool of phase-mixed Maxwellian force snapshots."""
    snapshot_phase = np.linspace(0.0, pool_phase_width, pool_size)
    snapshots = maxwellian_force_hermite_coefficients(
        snapshot_phase, n_modes)
    covariance = snapshots.T @ snapshots.conj() / pool_size
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    order = np.argsort(eigenvalues)[::-1]
    return eigenvalues[order].real, eigenvectors[:, order]


def pod_force_capture(rank: int | None,
                      phase: np.ndarray,
                      eigenvectors: np.ndarray) -> np.ndarray:
    """Capture of a new phase-mixed force direction by the POD basis."""
    phase = np.asarray(phase, dtype=float)
    if rank is None:
        return np.ones_like(phase)
    if rank <= 0:
        return np.zeros_like(phase)
    rank = min(rank, eigenvectors.shape[1])
    coeffs = maxwellian_force_hermite_coefficients(
        phase, eigenvectors.shape[0])
    basis = eigenvectors[:, :rank]
    projected = coeffs @ basis.conj()
    capture = np.sum(np.abs(projected) ** 2, axis=1)
    norm = np.sum(np.abs(coeffs) ** 2, axis=1)
    return np.clip(capture / np.maximum(norm, 1.0e-14), 0.0, 1.0)


def raw_snapshot_basis_from_phases(snapshot_phase: np.ndarray,
                                   n_modes: int = 56) -> np.ndarray:
    """Orthonormal basis for the span of raw phase-mixed force snapshots."""
    snapshots = maxwellian_force_hermite_coefficients(
        np.asarray(snapshot_phase, dtype=float), n_modes)
    basis, _ = np.linalg.qr(snapshots.T)
    return basis


def raw_snapshot_force_capture(phase: np.ndarray,
                               basis: np.ndarray) -> np.ndarray:
    """Capture of a phase-mixed force direction by a raw snapshot span."""
    phase = np.asarray(phase, dtype=float)
    coeffs = maxwellian_force_hermite_coefficients(phase, basis.shape[0])
    projected = coeffs @ basis.conj()
    capture = np.sum(np.abs(projected) ** 2, axis=1)
    norm = np.sum(np.abs(coeffs) ** 2, axis=1)
    return np.clip(capture / np.maximum(norm, 1.0e-14), 0.0, 1.0)


def plot_vp_informed_complex_regions(path: Path,
                                     conservative: bool = False) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    ranks: list[int | None] = [0, 1, 2, 4, 8, None]
    real = np.linspace(-4.0, 2.0, 190)
    imag = np.linspace(-4.0, 4.0, 190)
    x, y = np.meshgrid(real, imag)

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.2),
                             constrained_layout=True)
    axes_flat = axes.ravel()
    for axis, rank in zip(axes_flat, ranks):
        if conservative:
            alpha = conservative_rank_to_capture(
                rank, smoothness=2.0, rank_scale=8.0, max_capture=0.94)
        else:
            alpha = rank_to_capture(rank, smoothness=2.0)
        radii = np.empty_like(x, dtype=float)
        for index in np.ndindex(x.shape):
            z_stream = 1j * y[index]
            z_feedback = x[index]
            matrix = scalar_split_companion(z_stream, z_feedback, alpha)
            radii[index] = spectral_radius(matrix)

        axis.contourf(x, y, radii <= 1.0, levels=[-0.5, 0.5, 1.5],
                      colors=["white", "#d8ecff"])
        axis.contour(x, y, radii, levels=[1.0], colors=["#1f4e79"],
                     linewidths=1.35)

        # A schematic VP-admissible band: Poisson smoothing makes field
        # feedback weaker relative to large transport phase |k v| dt.
        y_line = np.linspace(imag[0], imag[-1], 500)
        feedback_bound = 1.2 / (1.0 + np.abs(y_line) / 1.5)
        axis.fill_betweenx(
            y_line,
            -feedback_bound,
            feedback_bound,
            color="#f6d7a7",
            alpha=0.28,
            linewidth=0.0,
        )
        axis.plot(feedback_bound, y_line, color="#c77c2f",
                  linewidth=0.85, alpha=0.78)
        axis.plot(-feedback_bound, y_line, color="#c77c2f",
                  linewidth=0.85, alpha=0.78)

        axis.axhline(0.0, color="black", linewidth=0.6)
        axis.axvline(0.0, color="black", linewidth=0.6)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(real[0], real[-1])
        axis.set_ylim(imag[0], imag[-1])
        if rank is None:
            title = r"full RK4, $\alpha=1$"
        elif rank == 0:
            title = r"pure predictor, $\alpha=0$"
        else:
            title = rf"Galerkin rank $R={rank}$, $\alpha={alpha:.3f}$"
        axis.set_title(title)
        axis.set_xlabel(r"$\Re z_E$")
        axis.set_ylabel(r"$\omega=k v\Delta t$")
        axis.grid(alpha=0.18)

    if conservative:
        alpha_text = (
            r"$\alpha_R=0.94[1-(1+R/8)^{-2}]$, "
            + "delayed capture"
        )
        title = "VP-informed split-feedback regions with conservative rank prior"
    else:
        alpha_text = r"$\alpha_R=1-(R+1)^{-2}$"
        title = "VP-informed split-feedback complex regions"
    fig.suptitle(
        title + "\n"
        + r"$z_T=i\,k v\Delta t$ is same-stage transport; "
        + r"$z_E$ is Poisson field feedback; "
        + alpha_text,
        fontsize=12.5,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_pod_snapshot_capture_prior(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    pool_size = 12
    pool_phase_width = 3.0
    eigenvalues, eigenvectors = pod_basis_from_phase_mixed_snapshots(
        pool_size=pool_size, pool_phase_width=pool_phase_width, n_modes=56)
    cumulative = np.cumsum(eigenvalues) / np.sum(eigenvalues)
    phase = np.linspace(0.0, 6.0, 700)
    ranks = [1, 2, 4, 8, 12]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6),
                             constrained_layout=True)
    mode_index = np.arange(1, 17)
    axes[0].semilogy(mode_index, eigenvalues[:16] / eigenvalues[0],
                     marker="o", linewidth=2.0)
    axes[0].set_xlabel("POD mode index")
    axes[0].set_ylabel("normalized eigenvalue")
    axes[0].set_title("Snapshot covariance spectrum")
    axes[0].grid(alpha=0.25, which="both")

    ax2 = axes[0].twinx()
    ax2.plot(mode_index, cumulative[:16], color="#f58518",
             marker="s", linewidth=1.9, label="cumulative")
    ax2.set_ylabel("cumulative snapshot energy")
    ax2.set_ylim(0.0, 1.03)

    for rank in ranks:
        capture = pod_force_capture(rank, phase, eigenvectors)
        axes[1].plot(phase, capture, linewidth=2.15,
                     label=rf"$r={rank}$")
    axes[1].axvspan(0.0, pool_phase_width, color="#f6d7a7", alpha=0.25,
                    label="snapshot phase window")
    axes[1].set_xlabel(r"test phase $a=k v_{\rm th}\Delta t$")
    axes[1].set_ylabel(r"POD capture $\alpha_r^{\rm POD}(a)$")
    axes[1].set_title("Out-of-window force-direction capture")
    axes[1].set_xlim(phase[0], phase[-1])
    axes[1].set_ylim(-0.03, 1.03)
    axes[1].legend(ncols=2, fontsize=8.8)
    axes[1].grid(alpha=0.25)

    fig.suptitle(
        rf"POD prior from {pool_size} phase-mixed Maxwellian force snapshots, "
        + rf"$0\leq a_j\leq {pool_phase_width:g}$",
        fontsize=12.5,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_pod_spectrum_phase_window_scaling(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    pool_size = 32
    windows = [1.0, 2.0, 4.0, 6.0]
    n_modes = 96
    ranks = np.arange(1, 33)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6),
                             constrained_layout=True)
    for window in windows:
        eigenvalues, _ = pod_basis_from_phase_mixed_snapshots(
            pool_size=pool_size,
            pool_phase_width=window,
            n_modes=n_modes,
        )
        normalized = eigenvalues[:32] / max(eigenvalues[0], 1.0e-300)
        cumulative_tail = 1.0 - np.cumsum(eigenvalues) / np.sum(eigenvalues)
        axes[0].semilogy(
            ranks,
            normalized,
            marker="o",
            markersize=3.5,
            linewidth=1.9,
            label=rf"$A={window:g}$",
        )
        axes[1].semilogy(
            ranks,
            np.maximum(cumulative_tail[:32], 1.0e-14),
            marker="o",
            markersize=3.5,
            linewidth=1.9,
            label=rf"$A={window:g}$",
        )
        knee = min(32, max(1, int(round(window * window + 1))))
        axes[0].axvline(knee, color="black", alpha=0.08, linewidth=1.0)
        axes[1].axvline(knee, color="black", alpha=0.08, linewidth=1.0)

    axes[0].set_xlabel("POD rank")
    axes[0].set_ylabel(r"normalized eigenvalue $\lambda_r/\lambda_1$")
    axes[0].set_title("POD spectra widen with phase-mixing window")
    axes[0].grid(alpha=0.25, which="both")
    axes[0].legend(title=r"snapshot window $0\leq a\leq A$")

    axes[1].set_xlabel("POD rank")
    axes[1].set_ylabel(r"relative POD tail $\sum_{\ell>r}\lambda_\ell/\sum_\ell\lambda_\ell$")
    axes[1].set_title(r"Tail decay and effective rank, knee near $A^2$")
    axes[1].grid(alpha=0.25, which="both")
    axes[1].legend(title=r"snapshot window $0\leq a\leq A$")

    fig.suptitle(
        "Phase-mixing analogue of a spectrum: broader Hermite cascade "
        "requires larger POD rank",
        fontsize=12.5,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_raw_four_frame_capture_prior(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    phase = np.linspace(0.0, 6.0, 700)
    spacings = [0.25, 0.5, 1.0, 1.5]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6),
                             constrained_layout=True)
    for spacing in spacings:
        snapshot_phase = spacing * np.arange(4)
        basis = raw_snapshot_basis_from_phases(snapshot_phase, n_modes=56)
        capture = raw_snapshot_force_capture(phase, basis)
        axes[0].plot(
            phase,
            capture,
            linewidth=2.15,
            label=rf"$\delta a={spacing:g}$",
        )
        axes[1].semilogy(
            phase,
            np.maximum(1.0 - capture, 1.0e-12),
            linewidth=2.15,
            label=rf"$\delta a={spacing:g}$",
        )
        axes[0].axvspan(snapshot_phase[0], snapshot_phase[-1],
                        color="#f6d7a7", alpha=0.07)
        axes[1].axvspan(snapshot_phase[0], snapshot_phase[-1],
                        color="#f6d7a7", alpha=0.07)

    axes[0].set_xlabel(r"test phase $a=k v_{\rm th}\Delta t$")
    axes[0].set_ylabel(r"raw 4-frame capture $\alpha_4(a)$")
    axes[0].set_title("Capture by span of four recent snapshots")
    axes[0].set_xlim(phase[0], phase[-1])
    axes[0].set_ylim(-0.03, 1.03)
    axes[0].legend(title="snapshot spacing")
    axes[0].grid(alpha=0.25)

    axes[1].set_xlabel(r"test phase $a=k v_{\rm th}\Delta t$")
    axes[1].set_ylabel(r"remaining defect $1-\alpha_4(a)$")
    axes[1].set_title("Residual defect outside the four-frame span")
    axes[1].set_xlim(phase[0], phase[-1])
    axes[1].set_ylim(1.0e-8, 1.2)
    axes[1].legend(title="snapshot spacing")
    axes[1].grid(alpha=0.25, which="both")

    fig.suptitle(
        "No POD: Galerkin basis is the QR span of the last four frames",
        fontsize=12.5,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_defect_geometry_cartoon(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    def curve(t: np.ndarray) -> np.ndarray:
        return np.vstack((
            t,
            0.22 * t * t,
            0.08 * t ** 3 + 0.22 * np.sin(1.35 * t),
        )).T

    t_values = np.linspace(-3.25, 1.05, 260)
    points = curve(t_values)
    frame_t = np.array([-3.0, -2.0, -1.0, 0.0])
    frame_points = curve(frame_t)
    stage_t = np.array([0.72])
    stage_point = curve(stage_t)[0]

    center = frame_points.mean(axis=0)
    _, _, vh = np.linalg.svd(frame_points - center, full_matrices=False)
    e1, e2 = vh[0], vh[1]
    normal = np.cross(e1, e2)
    normal = normal / np.linalg.norm(normal)
    residual = np.dot(stage_point - center, normal) * normal
    projected = stage_point - residual

    span = 2.25
    plane_corners = np.array([
        center - span * e1 - 0.9 * span * e2,
        center + span * e1 - 0.9 * span * e2,
        center + span * e1 + 0.9 * span * e2,
        center - span * e1 + 0.9 * span * e2,
    ])

    fig = plt.figure(figsize=(8.4, 6.4), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    ax.plot(points[:, 0], points[:, 1], points[:, 2],
            color="#1f4e79", linewidth=2.4, label="defect curve")
    ax.scatter(frame_points[:, 0], frame_points[:, 1], frame_points[:, 2],
               color="#4c78a8", s=52, label="last four frames")
    ax.scatter([stage_point[0]], [stage_point[1]], [stage_point[2]],
               color="#d62728", s=62, label="RK stage defect")
    ax.scatter([projected[0]], [projected[1]], [projected[2]],
               color="black", s=36, label="Galerkin projection")
    ax.plot([stage_point[0], projected[0]],
            [stage_point[1], projected[1]],
            [stage_point[2], projected[2]],
            color="#d62728", linestyle="--", linewidth=2.0,
            label="normal residual")

    plane = Poly3DCollection([plane_corners], alpha=0.24,
                             facecolor="#d8ecff", edgecolor="#1f4e79",
                             linewidth=0.8)
    ax.add_collection3d(plane)
    ax.text(*(center + 1.75 * e1 + 0.88 * span * e2),
            "local secant / osculating subspace", fontsize=9)
    ax.text(*((stage_point + projected) / 2 + np.array([0.05, 0.03, 0.08])),
            r"$(I-\Pi_4)d$", color="#d62728", fontsize=10)

    ax.set_xlabel("coordinate 1")
    ax.set_ylabel("coordinate 2")
    ax.set_zlabel("coordinate 3")
    ax.set_title("Geometric stability picture for raw four-frame correction")
    ax.view_init(elev=24, azim=-58)
    ax.legend(loc="upper left", fontsize=8.5)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_predictor_galerkin_complementarity(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    richness = np.linspace(0.0, 1.0, 500)
    in_span_mismatch = 0.04 + 0.78 * richness ** 1.7
    normal_residual = 0.035 + 0.16 * richness + 0.72 * richness ** 6
    pure_predictor = np.sqrt(in_span_mismatch ** 2 + normal_residual ** 2)
    galerkin_corrected = normal_residual

    fig, ax = plt.subplots(figsize=(7.5, 4.9), constrained_layout=True)
    ax.plot(richness, pure_predictor, color="#4c78a8", linewidth=2.5,
            label="pure cubic predictor")
    ax.plot(richness, galerkin_corrected, color="#f58518", linewidth=2.5,
            label="after Galerkin correction")
    ax.plot(richness, in_span_mismatch, color="#6f6f6f", linestyle="--",
            linewidth=1.8, label="in-span predictor mismatch")
    ax.fill_between(richness, galerkin_corrected, pure_predictor,
                    color="#d8ecff", alpha=0.82,
                    label="error removed inside four-frame span")
    ax.axvspan(0.0, 0.28, color="#e8f4ff", alpha=0.5)
    ax.axvspan(0.28, 0.78, color="#f6d7a7", alpha=0.24)
    ax.axvspan(0.78, 1.0, color="#ffd6d6", alpha=0.26)
    ax.text(0.055, 0.88, "coherent frames:\npredictor works",
            fontsize=9, color="#1f4e79")
    ax.text(0.38, 0.88, "richer span:\nGalerkin compensates",
            fontsize=9, color="#8a5a18")
    ax.text(0.80, 0.88, "normal drift:\nstep too large",
            fontsize=9, color="#9c1f1f")
    ax.set_xlabel("local four-frame geometric richness")
    ax.set_ylabel("normalized missing-feedback error")
    ax.set_title("Complementarity of cubic prediction and Galerkin correction")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="upper left", fontsize=8.6)
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_vp_informed_complex_regions_four_frame_prior(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    spacings = [0.25, 0.5, 1.0, 1.5]
    panels = [
        ("pure predictor", None),
        (r"4 frames, $\delta a=0.25$", 0.25),
        (r"4 frames, $\delta a=0.5$", 0.5),
        (r"4 frames, $\delta a=1$", 1.0),
        (r"4 frames, $\delta a=1.5$", 1.5),
        ("full RK4", "full"),
    ]
    bases = {
        spacing: raw_snapshot_basis_from_phases(
            spacing * np.arange(4), n_modes=56)
        for spacing in spacings
    }

    real = np.linspace(-4.0, 2.0, 165)
    imag = np.linspace(-4.0, 4.0, 165)
    x, y = np.meshgrid(real, imag)

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.2),
                             constrained_layout=True)
    axes_flat = axes.ravel()
    for axis, (title, spacing) in zip(axes_flat, panels):
        radii = np.empty_like(x, dtype=float)
        if spacing == "full":
            alpha = np.ones_like(y)
        elif spacing is None:
            alpha = np.zeros_like(y)
        else:
            alpha = raw_snapshot_force_capture(
                np.abs(y.ravel()), bases[float(spacing)])
            alpha = alpha.reshape(y.shape)

        for index in np.ndindex(x.shape):
            z_stream = 1j * y[index]
            z_feedback = x[index]
            matrix = scalar_split_companion(
                z_stream, z_feedback, float(alpha[index]))
            radii[index] = spectral_radius(matrix)

        axis.contourf(x, y, radii <= 1.0, levels=[-0.5, 0.5, 1.5],
                      colors=["white", "#d8ecff"])
        axis.contour(x, y, radii, levels=[1.0], colors=["#1f4e79"],
                     linewidths=1.35)
        if isinstance(spacing, float):
            axis.axhspan(-3.0 * spacing, 3.0 * spacing,
                         color="#f6d7a7", alpha=0.18, linewidth=0.0)
        axis.axhline(0.0, color="black", linewidth=0.6)
        axis.axvline(0.0, color="black", linewidth=0.6)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(real[0], real[-1])
        axis.set_ylim(imag[0], imag[-1])
        axis.set_title(title)
        axis.set_xlabel(r"$\Re z_E$")
        axis.set_ylabel(r"$\omega=k v_{\rm th}\Delta t$")
        axis.grid(alpha=0.18)

    fig.suptitle(
        "VP-informed complex regions with raw four-frame Galerkin basis\n"
        + r"$\alpha_4(\omega)=\|P_{\mathrm{span}\{g(0),g(\delta a),"
        + r"g(2\delta a),g(3\delta a)\}}g(|\omega|)\|^2/\|g\|^2$",
        fontsize=12.0,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_vp_informed_complex_regions_pod_prior(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    pool_size = 12
    pool_phase_width = 3.0
    _, eigenvectors = pod_basis_from_phase_mixed_snapshots(
        pool_size=pool_size, pool_phase_width=pool_phase_width, n_modes=56)

    ranks: list[int | None] = [0, 1, 2, 4, 8, None]
    real = np.linspace(-4.0, 2.0, 165)
    imag = np.linspace(-4.0, 4.0, 165)
    x, y = np.meshgrid(real, imag)

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.2),
                             constrained_layout=True)
    axes_flat = axes.ravel()
    for axis, rank in zip(axes_flat, ranks):
        radii = np.empty_like(x, dtype=float)
        alpha = pod_force_capture(rank, np.abs(y.ravel()), eigenvectors)
        alpha = alpha.reshape(y.shape)
        for index in np.ndindex(x.shape):
            z_stream = 1j * y[index]
            z_feedback = x[index]
            matrix = scalar_split_companion(
                z_stream, z_feedback, float(alpha[index]))
            radii[index] = spectral_radius(matrix)

        axis.contourf(x, y, radii <= 1.0, levels=[-0.5, 0.5, 1.5],
                      colors=["white", "#d8ecff"])
        axis.contour(x, y, radii, levels=[1.0], colors=["#1f4e79"],
                     linewidths=1.35)
        axis.axhspan(-pool_phase_width, pool_phase_width,
                     color="#f6d7a7", alpha=0.18, linewidth=0.0)
        axis.axhline(0.0, color="black", linewidth=0.6)
        axis.axvline(0.0, color="black", linewidth=0.6)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(real[0], real[-1])
        axis.set_ylim(imag[0], imag[-1])
        if rank is None:
            title = "full RK4"
        elif rank == 0:
            title = "pure predictor"
        else:
            title = rf"POD rank $r={rank}$"
        axis.set_title(title)
        axis.set_xlabel(r"$\Re z_E$")
        axis.set_ylabel(r"$\omega=k v_{\rm th}\Delta t$")
        axis.grid(alpha=0.18)

    fig.suptitle(
        "VP-informed complex regions with snapshot-POD capture prior\n"
        + rf"pool size $m={pool_size}$, "
        + rf"snapshot phase window $0\leq a_j\leq {pool_phase_width:g}$",
        fontsize=12.5,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_vp_informed_complex_regions_physics_prior(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    ranks: list[int | None] = [0, 1, 2, 4, 8, None]
    real = np.linspace(-4.0, 2.0, 170)
    imag = np.linspace(-4.0, 4.0, 170)
    x, y = np.meshgrid(real, imag)

    fig, axes = plt.subplots(2, 3, figsize=(11.4, 7.2),
                             constrained_layout=True)
    axes_flat = axes.ravel()
    for axis, rank in zip(axes_flat, ranks):
        radii = np.empty_like(x, dtype=float)
        alpha = maxwellian_hermite_force_capture(rank, np.abs(y))
        for index in np.ndindex(x.shape):
            z_stream = 1j * y[index]
            z_feedback = x[index]
            matrix = scalar_split_companion(
                z_stream, z_feedback, float(alpha[index]))
            radii[index] = spectral_radius(matrix)

        axis.contourf(x, y, radii <= 1.0, levels=[-0.5, 0.5, 1.5],
                      colors=["white", "#d8ecff"])
        axis.contour(x, y, radii, levels=[1.0], colors=["#1f4e79"],
                     linewidths=1.35)

        y_line = np.linspace(imag[0], imag[-1], 500)
        feedback_bound = 1.2 / (1.0 + np.abs(y_line) / 1.5)
        axis.fill_betweenx(
            y_line,
            -feedback_bound,
            feedback_bound,
            color="#f6d7a7",
            alpha=0.28,
            linewidth=0.0,
        )
        axis.plot(feedback_bound, y_line, color="#c77c2f",
                  linewidth=0.85, alpha=0.78)
        axis.plot(-feedback_bound, y_line, color="#c77c2f",
                  linewidth=0.85, alpha=0.78)

        axis.axhline(0.0, color="black", linewidth=0.6)
        axis.axvline(0.0, color="black", linewidth=0.6)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xlim(real[0], real[-1])
        axis.set_ylim(imag[0], imag[-1])
        if rank is None:
            title = "full RK4"
        elif rank == 0:
            title = "pure predictor"
        else:
            title = rf"Hermite force rank $R={rank}$"
        axis.set_title(title)
        axis.set_xlabel(r"$\Re z_E$")
        axis.set_ylabel(r"$\omega=k v_{\rm th}\Delta t$")
        axis.grid(alpha=0.18)

    fig.suptitle(
        "VP-informed complex regions with Maxwellian-Hermite capture prior\n"
        + r"$\alpha_R(\omega)=\sum_{n=1}^{R}|\langle v e^{-i\omega v},"
        + r"H_n\rangle_M|^2$",
        fontsize=12.5,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_maxwellian_hermite_capture_prior(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    phase = np.linspace(0.0, 6.0, 700)
    ranks = [1, 2, 4, 8, 16]

    fig, ax = plt.subplots(figsize=(7.2, 4.8), constrained_layout=True)
    for rank in ranks:
        capture = maxwellian_hermite_force_capture(rank, phase)
        ax.plot(phase, capture, linewidth=2.2, label=rf"$R={rank}$")

    ax.set_xlabel(r"phase-mixing parameter $a=k v_{\rm th}\Delta t$")
    ax.set_ylabel(r"Hermite force energy capture $\alpha_R(a)$")
    ax.set_title("Physics-informed Galerkin capture prior for Maxwellian VP")
    ax.set_xlim(phase[0], phase[-1])
    ax.set_ylim(-0.03, 1.03)
    ax.legend(ncols=3)
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def predictor_defect_amplification(theta: np.ndarray, stage: float) -> np.ndarray:
    """Error for predicting exp(i theta c) from endpoint history exp(-i theta l)."""
    weights = weights_at_stage(stage)
    predicted = sum(weight * np.exp(-1j * index * theta)
                    for index, weight in enumerate(weights))
    exact = np.exp(1j * stage * theta)
    return np.abs(exact - predicted)


def plot_temporal_predictor_defect(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    theta = np.linspace(1.0e-4, math.pi, 600)
    stages = [1.0 / 3.0, 2.0 / 3.0, 1.0]
    fig, ax = plt.subplots(figsize=(6.8, 4.6), constrained_layout=True)
    for stage in stages:
        defect = predictor_defect_amplification(theta, stage)
        ax.loglog(theta, defect, label=rf"$c={stage:g}$")
    reference = theta**4
    reference *= 0.05 / reference[np.searchsorted(theta, 0.5)]
    ax.loglog(theta, reference, color="black", linestyle="--",
              linewidth=1.1, label=rf"$\mathcal{{O}}((\omega\Delta t)^4)$")
    ax.set_xlabel(r"temporal phase $\omega\Delta t$")
    ax.set_ylabel(r"$|e^{i c\theta}-\sum_\ell L_\ell(c)e^{-i\ell\theta}|$")
    ax.set_title("Cubic endpoint predictor defect for temporal Fourier modes")
    ax.legend()
    ax.grid(alpha=0.25, which="both")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_galerkin_defect_projection(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    capture = np.linspace(0.0, 1.0, 500)
    # capture = ||Pi d|| / ||d|| for an orthogonal projection.
    remaining = np.sqrt(np.maximum(1.0 - capture**2, 0.0))
    fig, ax = plt.subplots(figsize=(6.4, 4.4), constrained_layout=True)
    ax.plot(capture, np.ones_like(capture), linestyle=":", linewidth=2.0,
            label="pure prediction")
    ax.plot(capture, remaining, linewidth=2.2,
            label=r"Galerkin: $\|(I-\Pi_R)d\|/\|d\|$")
    ax.fill_between(capture, remaining, 1.0, color="#d8ecff", alpha=0.8,
                    label="removed defect")
    ax.set_xlabel(r"subspace capture $\|\Pi_R d\|/\|d\|$")
    ax.set_ylabel("remaining field-feedback defect")
    ax.set_title("Galerkin correction removes captured missing feedback")
    ax.set_ylim(-0.03, 1.05)
    ax.legend()
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_method_defect_comparison(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    eta = np.linspace(0.0, 1.0, 600)
    full = np.zeros_like(eta)
    cubic = np.ones_like(eta)
    galerkin = np.sqrt(np.maximum(1.0 - eta**2, 0.0))

    fig, ax = plt.subplots(figsize=(6.8, 4.8), constrained_layout=True)
    ax.plot(eta, cubic, color="#4c78a8", linewidth=2.4,
            label="RK4 + cubic predictor")
    ax.plot(eta, galerkin, color="#f58518", linewidth=2.6,
            label="RK4 + Galerkin corrector")
    ax.plot(eta, full, color="black", linewidth=2.2,
            label="full RK4")
    ax.fill_between(eta, galerkin, cubic, color="#d8ecff", alpha=0.85,
                    label="defect removed by Galerkin")
    ax.set_xlabel(r"Galerkin capture rate $\eta=\|\Pi_R d\|/\|d\|$")
    ax.set_ylabel(r"remaining defect $\|d_{\rm method}\|/\|d\|$")
    ax.set_title("Method comparison by missing field-feedback defect")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(-0.04, 1.08)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_prior_defect_tail_by_rank(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    max_rank = 32
    ranks = np.arange(1, max_rank + 1)
    curves = [
        (r"Sobolev $H^2$: $R^{-2}$", ranks ** -2.0),
        (r"Sobolev $H^4$: $R^{-4}$", ranks ** -4.0),
        (r"analytic: $e^{-R/6}$", np.exp(-ranks / 6.0)),
    ]

    fig, ax = plt.subplots(figsize=(7.2, 4.9), constrained_layout=True)
    for label, values in curves:
        values = values / values[0]
        ax.semilogy(ranks, values, linewidth=2.4, label=label)

    ax.set_xlabel("Galerkin rank R")
    ax.set_ylabel("a priori tail bound, normalized")
    ax.set_title("Prior estimate for Galerkin residual defect tail")
    ax.set_xlim(1, max_rank)
    ax.set_ylim(1.0e-8, 1.2)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.25, which="both")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_method_defect_with_prior_rank(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    max_rank = 32
    ranks = np.arange(1, max_rank + 1)
    galerkin_curves = [
        (r"Galerkin prior $H^2$: $R^{-2}$", ranks ** -2.0),
        (r"Galerkin prior $H^4$: $R^{-4}$", ranks ** -4.0),
        (r"Galerkin prior analytic: $e^{-R/6}$", np.exp(-ranks / 6.0)),
    ]

    fig, ax = plt.subplots(figsize=(7.3, 5.0), constrained_layout=True)
    ax.semilogy(ranks, np.ones_like(ranks), color="#4c78a8",
                linewidth=2.4, label="RK4 + cubic predictor")
    ax.semilogy(ranks, np.full_like(ranks, 1.0e-8, dtype=float),
                color="black", linewidth=2.1, label="full RK4")
    for label, values in galerkin_curves:
        values = values / values[0]
        ax.semilogy(ranks, values, linewidth=2.3, label=label)

    ax.set_xlabel("Galerkin rank R")
    ax.set_ylabel(r"remaining defect $\|d_{\rm method}\|/\|d_{\rm cubic}\|$")
    ax.set_title("Method comparison under smooth-defect prior")
    ax.set_xlim(1, max_rank)
    ax.set_ylim(1.0e-8, 1.6)
    ax.text(1.3, 1.18, "pure cubic keeps all missing feedback defect",
            color="#4c78a8", fontsize=9)
    ax.text(1.3, 1.7e-8, "full RK4 has no missing feedback defect",
            color="black", fontsize=9)
    ax.legend(fontsize=8.8, loc="upper right")
    ax.grid(alpha=0.25, which="both")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_stability_penalty_with_prior_rank(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    max_rank = 32
    ranks = np.arange(1, max_rank + 1)
    pure_penalty_over_margin = 4.0
    curves = [
        (r"Galerkin prior $H^2$: $R^{-2}$", ranks ** -2.0),
        (r"Galerkin prior $H^4$: $R^{-4}$", ranks ** -4.0),
        (r"Galerkin prior analytic: $e^{-R/6}$", np.exp(-ranks / 6.0)),
    ]

    fig, ax = plt.subplots(figsize=(7.4, 5.05), constrained_layout=True)
    ax.semilogy(
        ranks,
        np.full_like(ranks, pure_penalty_over_margin, dtype=float),
        color="#4c78a8",
        linewidth=2.4,
        label=r"RK4 + cubic predictor: $C_{\rm def}\epsilon_0/m$",
    )
    ax.semilogy(
        ranks,
        np.full_like(ranks, 1.0e-8, dtype=float),
        color="black",
        linewidth=2.1,
        label="full RK4",
    )
    for label, values in curves:
        values = values / values[0]
        ax.semilogy(
            ranks,
            pure_penalty_over_margin * values,
            linewidth=2.35,
            label=label,
        )

    ax.axhline(
        1.0,
        color="#d62728",
        linestyle="--",
        linewidth=1.8,
        label=r"sufficient margin: $C_{\rm def}\epsilon_R/m=1$",
    )
    ax.fill_between(
        ranks,
        1.0e-8,
        1.0,
        color="#d8ecff",
        alpha=0.72,
        label="defect penalty below stability margin",
    )
    ax.set_xlabel("Galerkin rank R")
    ax.set_ylabel(
        r"normalized extra growth $C_{\rm def}\epsilon_R/m$"
    )
    ax.set_title("Defect tail converted into a stability-margin condition")
    ax.set_xlim(1, max_rank)
    ax.set_ylim(1.0e-8, 8.0)
    ax.text(
        2.0,
        1.25,
        r"above threshold: defect can consume the RK stability margin",
        color="#d62728",
        fontsize=8.8,
    )
    ax.legend(fontsize=8.3, loc="lower left")
    ax.grid(alpha=0.25, which="both")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_vp_poisson_smoothed_predictor_defect(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    k = np.linspace(0.2, 8.0, 420)
    theta = np.linspace(0.0, math.pi, 420)
    kk, tt = np.meshgrid(k, theta)
    stages = [1.0 / 3.0, 2.0 / 3.0, 1.0]

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1),
                             constrained_layout=True,
                             sharex=True,
                             sharey=True)
    last_image = None
    for axis, stage in zip(axes, stages):
        defect = predictor_defect_amplification(tt, stage) / kk
        last_image = axis.pcolormesh(
            kk,
            tt,
            np.log10(np.maximum(defect, 1.0e-16)),
            shading="auto",
            cmap="Blues_r",
            vmin=-8.0,
            vmax=0.0,
        )
        axis.set_title(rf"stage $c={stage:g}$")
        axis.set_xlabel(r"spatial wavenumber $|k|$")
        axis.grid(alpha=0.15)
    axes[0].set_ylabel(r"temporal phase $\omega\Delta t$")
    cbar = fig.colorbar(last_image, ax=axes, location="right", shrink=0.92)
    cbar.set_label(
        r"$\log_{10}\left(|D(c,\omega\Delta t)|/|k|\right)$")
    fig.suptitle(
        "VP-specific predictor defect after Poisson smoothing",
        fontsize=13,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def max_stage_predictor_defect(theta: np.ndarray) -> np.ndarray:
    stages = [1.0 / 3.0, 2.0 / 3.0, 1.0]
    values = [predictor_defect_amplification(theta, stage)
              for stage in stages]
    return np.maximum.reduce(values)


def maxwellian_derivative_abs(v: np.ndarray) -> np.ndarray:
    maxwellian = np.exp(-0.5 * v * v) / math.sqrt(2.0 * math.pi)
    return np.abs(v) * maxwellian


def galerkin_low_mode_capture(k: np.ndarray,
                              k_rank: float = 8.0,
                              order: float = 4.0) -> np.ndarray:
    """Smooth model for Galerkin memory capturing low field modes."""
    return 1.0 / (1.0 + (np.maximum(k, 1.0e-14) / k_rank) ** order)


def plot_vp_phase_space_predictor_defect_3d(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib import cm

    k = np.linspace(0.2, 32.0, 220)
    v = np.linspace(-10.0, 10.0, 220)
    kk, vv = np.meshgrid(k, v)
    dt = 0.25
    theta = kk * vv * dt
    defect = max_stage_predictor_defect(theta)
    weighted = defect * maxwellian_derivative_abs(vv) / kk
    normalized = weighted / max(float(np.max(weighted)), 1.0e-300)

    fig = plt.figure(figsize=(9.2, 6.8), constrained_layout=True)
    ax = fig.add_subplot(111, projection="3d")
    surface = ax.plot_surface(
        kk,
        vv,
        normalized,
        cmap=cm.viridis,
        linewidth=0,
        antialiased=True,
        rstride=2,
        cstride=2,
        alpha=0.96,
    )
    ax.contourf(kk, vv, normalized, zdir="z", offset=0.0,
                levels=16, cmap=cm.viridis, alpha=0.35)
    ax.set_xlabel(r"spatial wavenumber $|k|$")
    ax.set_ylabel(r"velocity $v$")
    ax.set_zlabel("normalized defect")
    ax.set_title(
        "VP phase-space predictor defect\n"
        + r"$\max_c |D(c,kv\Delta t)|\,|\partial_v M(v)|/|k|$, "
        + rf"$\Delta t={dt:g}$"
    )
    ax.view_init(elev=28, azim=-132)
    fig.colorbar(surface, shrink=0.68, pad=0.08,
                 label="normalized defect")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_vp_phase_space_predictor_defect_2d(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    k = np.linspace(0.2, 32.0, 700)
    v = np.linspace(-10.0, 10.0, 700)
    kk, vv = np.meshgrid(k, v)
    dt = 0.25
    theta = kk * vv * dt
    defect = max_stage_predictor_defect(theta)
    weighted = defect * maxwellian_derivative_abs(vv) / kk
    log_weighted = np.log10(np.maximum(weighted, 1.0e-16))

    fig, ax = plt.subplots(figsize=(7.4, 5.4), constrained_layout=True)
    image = ax.pcolormesh(kk, vv, log_weighted, shading="auto",
                          cmap="Blues_r", vmin=-12.0, vmax=-1.0)
    ax.set_xlabel(r"spatial wavenumber $|k|$")
    ax.set_ylabel(r"velocity $v$")
    ax.set_title(
        "VP phase-space predictor defect map\n"
        + r"$\log_{10}\max_c |D(c,kv\Delta t)|\,|\partial_v M(v)|/|k|$, "
        + rf"$\Delta t={dt:g}$"
    )
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("log10 weighted defect")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_vp_phase_space_galerkin_compare(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    k = np.linspace(0.2, 32.0, 700)
    v = np.linspace(-10.0, 10.0, 700)
    kk, vv = np.meshgrid(k, v)
    dt = 0.25
    theta = kk * vv * dt
    pure = max_stage_predictor_defect(theta) * maxwellian_derivative_abs(vv) / kk
    capture = galerkin_low_mode_capture(kk, k_rank=8.0, order=4.0)
    remaining = (1.0 - capture) * pure
    removed = capture * pure

    fields = [
        ("pure prediction defect", pure),
        (r"after Galerkin correction, $k_R=8$", remaining),
        ("defect removed by Galerkin", removed),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4),
                             constrained_layout=True,
                             sharex=True,
                             sharey=True)
    image = None
    for axis, (title, field) in zip(axes, fields):
        image = axis.pcolormesh(
            kk,
            vv,
            np.log10(np.maximum(field, 1.0e-16)),
            shading="auto",
            cmap="Blues_r",
            vmin=-12.0,
            vmax=-1.0,
        )
        axis.set_title(title)
        axis.set_xlabel(r"spatial wavenumber $|k|$")
    axes[0].set_ylabel(r"velocity $v$")
    cbar = fig.colorbar(image, ax=axes, location="right", shrink=0.9)
    cbar.set_label("log10 weighted defect")
    fig.suptitle(
        "VP phase-space predictor defect with idealized Galerkin low-mode capture\n"
        + r"$\chi_R(k)=1/(1+(k/k_R)^4)$, "
        + rf"$k_R=8$, $\Delta t={dt:g}$",
        fontsize=13,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_vp_velocity_integrated_defect(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    k = np.linspace(0.2, 32.0, 240)
    dt = np.linspace(0.005, 0.5, 220)
    v = np.linspace(-10.0, 10.0, 500)
    dv = v[1] - v[0]
    velocity_weight = maxwellian_derivative_abs(v)

    values = np.empty((dt.size, k.size), dtype=float)
    for row, dt_value in enumerate(dt):
        theta = k[None, :] * v[:, None] * dt_value
        defect = max_stage_predictor_defect(theta)
        weighted = defect * velocity_weight[:, None] / k[None, :]
        values[row, :] = np.sqrt(dv * np.sum(weighted * weighted, axis=0))

    log_values = np.log10(np.maximum(values, 1.0e-16))
    fig, ax = plt.subplots(figsize=(7.6, 5.3), constrained_layout=True)
    image = ax.pcolormesh(k, dt, log_values, shading="auto",
                          cmap="Blues_r", vmin=-10.0, vmax=-1.0)
    ax.set_xlabel(r"spatial wavenumber $|k|$")
    ax.set_ylabel(r"time step $\Delta t$")
    ax.set_title(
        "Velocity-integrated VP predictor defect\n"
        + r"$\log_{10}\left(\int [\max_c |D(c,kv\Delta t)|"
        + r"|\partial_vM|/|k|]^2\,dv\right)^{1/2}$"
    )
    cbar = fig.colorbar(image, ax=ax)
    cbar.set_label("log10 effective defect")
    fig.savefig(path, dpi=200)
    plt.close(fig)


def compute_velocity_integrated_defect() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    k = np.linspace(0.2, 64.0, 260)
    dt = np.linspace(0.005, 0.5, 220)
    v = np.linspace(-10.0, 10.0, 500)
    dv = v[1] - v[0]
    velocity_weight = maxwellian_derivative_abs(v)

    values = np.empty((dt.size, k.size), dtype=float)
    for row, dt_value in enumerate(dt):
        theta = k[None, :] * v[:, None] * dt_value
        defect = max_stage_predictor_defect(theta)
        weighted = defect * velocity_weight[:, None] / k[None, :]
        values[row, :] = np.sqrt(dv * np.sum(weighted * weighted, axis=0))
    return k, dt, values


def plot_vp_velocity_integrated_galerkin_compare(path: Path) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    k, dt, pure = compute_velocity_integrated_defect()
    capture = galerkin_low_mode_capture(k, k_rank=8.0, order=4.0)[None, :]
    remaining = (1.0 - capture) * pure
    removed = capture * pure

    fields = [
        ("pure prediction", pure),
        (r"after Galerkin correction, $k_R=8$", remaining),
        ("removed by Galerkin", removed),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.25),
                             constrained_layout=True,
                             sharex=True,
                             sharey=True)
    image = None
    for axis, (title, field) in zip(axes, fields):
        image = axis.pcolormesh(
            k,
            dt,
            np.log10(np.maximum(field, 1.0e-16)),
            shading="auto",
            cmap="Blues_r",
            vmin=-10.0,
            vmax=-1.0,
        )
        axis.set_title(title)
        axis.set_xlabel(r"spatial wavenumber $|k|$")
    axes[0].set_ylabel(r"time step $\Delta t$")
    cbar = fig.colorbar(image, ax=axes, location="right", shrink=0.9)
    cbar.set_label("log10 effective defect")
    fig.suptitle(
        "Velocity-integrated VP predictor defect with idealized Galerkin correction\n"
        + "D_G(k, dt) = (1 - chi_R(k)) D_pure, "
        + "chi_R(k) = 1 / (1 + (k/8)^4)",
        fontsize=13,
    )
    fig.savefig(path, dpi=200)
    plt.close(fig)


def main() -> None:
    outdir = Path(__file__).resolve().parent / "figures"
    outdir.mkdir(parents=True, exist_ok=True)
    plot_rk4_stability(outdir / "rk4_38_stability_region.png")
    plot_predictor_weights(outdir / "cubic_predictor_weights.png")
    plot_split_feedback(outdir / "split_feedback_spectral_radius.png")
    plot_recovery_complex_regions(outdir / "recovery_complex_stability_regions.png")
    plot_vp_informed_complex_regions(
        outdir / "vp_informed_complex_regions.png")
    plot_vp_informed_complex_regions(
        outdir / "vp_informed_complex_regions_conservative.png",
        conservative=True)
    plot_maxwellian_hermite_capture_prior(
        outdir / "maxwellian_hermite_capture_prior.png")
    plot_vp_informed_complex_regions_physics_prior(
        outdir / "vp_informed_complex_regions_physics_prior.png")
    plot_pod_snapshot_capture_prior(
        outdir / "pod_snapshot_capture_prior.png")
    plot_pod_spectrum_phase_window_scaling(
        outdir / "pod_spectrum_phase_window_scaling.png")
    plot_vp_informed_complex_regions_pod_prior(
        outdir / "vp_informed_complex_regions_pod_prior.png")
    plot_raw_four_frame_capture_prior(
        outdir / "raw_four_frame_capture_prior.png")
    plot_vp_informed_complex_regions_four_frame_prior(
        outdir / "vp_informed_complex_regions_four_frame_prior.png")
    plot_defect_geometry_cartoon(
        outdir / "defect_geometry_cartoon.png")
    plot_predictor_galerkin_complementarity(
        outdir / "predictor_galerkin_complementarity.png")
    plot_temporal_predictor_defect(outdir / "temporal_predictor_defect.png")
    plot_galerkin_defect_projection(outdir / "galerkin_defect_projection.png")
    plot_method_defect_comparison(outdir / "method_defect_comparison.png")
    plot_prior_defect_tail_by_rank(outdir / "prior_defect_tail_by_rank.png")
    plot_method_defect_with_prior_rank(
        outdir / "method_defect_with_prior_rank.png")
    plot_stability_penalty_with_prior_rank(
        outdir / "stability_penalty_with_prior_rank.png")
    plot_vp_poisson_smoothed_predictor_defect(
        outdir / "vp_poisson_smoothed_predictor_defect.png")
    plot_vp_phase_space_predictor_defect_3d(
        outdir / "vp_phase_space_predictor_defect_3d.png")
    plot_vp_phase_space_predictor_defect_2d(
        outdir / "vp_phase_space_predictor_defect_2d.png")
    plot_vp_velocity_integrated_defect(
        outdir / "vp_velocity_integrated_predictor_defect.png")
    plot_vp_phase_space_galerkin_compare(
        outdir / "vp_phase_space_galerkin_compare.png")
    plot_vp_velocity_integrated_galerkin_compare(
        outdir / "vp_velocity_integrated_galerkin_compare.png")
    print(outdir)


if __name__ == "__main__":
    main()
