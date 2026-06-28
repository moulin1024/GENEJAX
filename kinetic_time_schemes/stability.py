"""Complex-plane stability plots for comparison time integrators.

``standard`` mode plots scalar absolute-stability regions for RK4, AB4, and
AM4 PECE.  ``toy`` mode plots spectral-radius stability regions for an
augmented-history linear field-coupled toy system.  ``toy3d`` mode uses the
field-feedback strength as a third axis and plots the boundary of the stable
volume

    y' = lambda y + E,    E = mu y.

The 2D toy plot scans z = lambda dt in the complex plane while holding
field_feedback = mu dt fixed.  The 3D toy plot scans dissipative coupling
strength g = -mu dt.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .array_backend import asnumpy, get_array_module, set_backend


def to_numpy_array(value) -> np.ndarray:
    """Move a backend array to NumPy for plotting and masks."""
    return np.asarray(asnumpy(value))


def rk4_radius(z: np.ndarray) -> np.ndarray:
    """Amplification radius for classical RK4 on y' = lambda y."""
    xp = get_array_module()
    z = xp.asarray(z)
    r = 1.0 + z + 0.5 * z * z + (z ** 3) / 6.0 + (z ** 4) / 24.0
    return xp.abs(r)


def ab4_matrix(z: complex) -> np.ndarray:
    """AB4 companion matrix for y' = lambda y with z = lambda dt."""
    return np.asarray([
        [1.0 + 55.0 * z / 24.0,
         -59.0 * z / 24.0,
         37.0 * z / 24.0,
         -9.0 * z / 24.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=complex)


def am4_pece_matrix(z: complex) -> np.ndarray:
    """AB4 predictor + one AM4 corrector companion matrix."""
    predicted = np.asarray([
        1.0 + 55.0 * z / 24.0,
        -59.0 * z / 24.0,
        37.0 * z / 24.0,
        -9.0 * z / 24.0,
    ], dtype=complex)
    first_row = np.asarray([
        1.0 + 19.0 * z / 24.0,
        -5.0 * z / 24.0,
        z / 24.0,
        0.0,
    ], dtype=complex)
    first_row += (9.0 * z / 24.0) * predicted
    return np.asarray([
        first_row,
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=complex)


def matrix_radius(matrix_factory: Callable[[complex], np.ndarray],
                  z: np.ndarray) -> np.ndarray:
    """Spectral radius of a companion matrix over a complex grid."""
    flat = z.ravel()
    radius = np.empty(flat.shape, dtype=float)
    for i, value in enumerate(flat):
        radius[i] = np.max(np.abs(np.linalg.eigvals(matrix_factory(value))))
    return radius.reshape(z.shape)


def am4_pece_radius(z: np.ndarray, chunk_size: int = 4096) -> np.ndarray:
    """Batched AM4 PECE companion spectral radius over a complex grid."""
    xp = get_array_module()
    flat = xp.asarray(z, dtype=complex).ravel()
    radius = xp.empty(flat.shape, dtype=float)
    chunk_size = max(int(chunk_size), 1)
    for start in range(0, flat.size, chunk_size):
        values = flat[start:start + chunk_size]
        matrices = xp.zeros((values.size, 4, 4), dtype=complex)
        predicted = xp.stack([
            1.0 + 55.0 * values / 24.0,
            -59.0 * values / 24.0,
            37.0 * values / 24.0,
            -9.0 * values / 24.0,
        ], axis=1)
        first_row = xp.stack([
            1.0 + 19.0 * values / 24.0,
            -5.0 * values / 24.0,
            values / 24.0,
            xp.zeros_like(values),
        ], axis=1)
        matrices[:, 0, :] = first_row + (9.0 * values[:, None] / 24.0) * predicted
        matrices[:, 1, 0] = 1.0
        matrices[:, 2, 1] = 1.0
        matrices[:, 3, 2] = 1.0
        eigenvalues = xp.linalg.eigvals(matrices)
        radius[start:start + values.size] = xp.max(xp.abs(eigenvalues), axis=1)
    return radius.reshape(z.shape)


def lagrange_weights(target: float) -> np.ndarray:
    """Cubic endpoint-history weights at nodes 0, -1, -2, -3."""
    nodes = np.asarray([0.0, -1.0, -2.0, -3.0])
    weights = np.ones(4, dtype=float)
    for i, ti in enumerate(nodes):
        for j, tj in enumerate(nodes):
            if i != j:
                weights[i] *= (target - tj) / (ti - tj)
    return weights


def scalar_field_history_row(target: float) -> np.ndarray:
    """Map [y_n, E_n, E_{n-1}, E_{n-2}, E_{n-3}] to predicted E."""
    row = np.zeros((1, 5), dtype=complex)
    row[0, 1:] = lagrange_weights(target)
    return row


def scalar_state_history_row(target: float) -> np.ndarray:
    """Map [y_n, y_{n-1}, y_{n-2}, y_{n-3}] to predicted y."""
    row = np.zeros((1, 4), dtype=complex)
    row[0, :] = lagrange_weights(target)
    return row


def scalar_cubic_field_history_matrix(z: complex,
                                      field_feedback: complex) -> np.ndarray:
    """One-step map for cubic-predicted fields.

    State vector:
        [y_n, E_n, E_{n-1}, E_{n-2}, E_{n-3}]
    with E_{n+1} = field_feedback * y_{n+1}.  Here dt is absorbed into z and
    field_feedback, so the stage RHS is z*y + E_pred.
    """
    y0 = np.zeros((1, 5), dtype=complex)
    y0[0, 0] = 1.0
    e0 = scalar_field_history_row(0.0)
    ehalf = scalar_field_history_row(0.5)
    e1 = scalar_field_history_row(1.0)

    k1 = z * y0 + e0
    y2 = y0 + 0.5 * k1
    k2 = z * y2 + ehalf
    y3 = y0 + 0.5 * k2
    k3 = z * y3 + ehalf
    y4 = y0 + k3
    k4 = z * y4 + e1
    ynext = y0 + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
    enext = field_feedback * ynext

    amplification = np.zeros((5, 5), dtype=complex)
    amplification[0, :] = ynext
    amplification[1, :] = enext
    amplification[2, 1] = 1.0
    amplification[3, 2] = 1.0
    amplification[4, 3] = 1.0
    return amplification


def scalar_feedback_history_matrix(z: complex,
                                   field_feedback: complex,
                                   theta: float) -> np.ndarray:
    """One-step map for feedback-aware reconstructed fields.

    State vector:
        [y_n, y_{n-1}, y_{n-2}, y_{n-3}]
    and stage field
        E_i = mu y_i^pred + theta * mu * (y_i - y_i^pred).
    theta=1 gives the exact scalar field response at each RK stage.
    """
    y0 = np.zeros((1, 4), dtype=complex)
    y0[0, 0] = 1.0
    pred0 = scalar_state_history_row(0.0)
    predhalf = scalar_state_history_row(0.5)
    pred1 = scalar_state_history_row(1.0)

    def rhs(y: np.ndarray, ypred: np.ndarray) -> np.ndarray:
        field = field_feedback * (theta * y + (1.0 - theta) * ypred)
        return z * y + field

    k1 = rhs(y0, pred0)
    y2 = y0 + 0.5 * k1
    k2 = rhs(y2, predhalf)
    y3 = y0 + 0.5 * k2
    k3 = rhs(y3, predhalf)
    y4 = y0 + k3
    k4 = rhs(y4, pred1)
    ynext = y0 + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    amplification = np.zeros((4, 4), dtype=complex)
    amplification[0, :] = ynext
    amplification[1, 0] = 1.0
    amplification[2, 1] = 1.0
    amplification[3, 2] = 1.0
    return amplification


def scalar_full_rk4_radius(z: np.ndarray,
                           field_feedback: complex) -> np.ndarray:
    """Full RK4 on the exactly coupled scalar operator lambda + mu."""
    return rk4_radius(z + field_feedback)


def response_spectrum(dim: int,
                      decay: float,
                      model: str = "elliptic") -> np.ndarray:
    """Diagonal source-to-field response used by vector toy modes."""
    modes = np.arange(dim, dtype=float)
    if model == "elliptic":
        return 1.0 / (1.0 + decay * modes * modes)
    wave_numbers = modes + 1.0
    if model == "poisson-e":
        return 1.0 / wave_numbers
    if model == "poisson-phi":
        return 1.0 / (wave_numbers * wave_numbers)
    raise ValueError(f"unknown response model: {model}")


def vector_lagrange_map(dim: int, target: float) -> np.ndarray:
    """Map stacked y histories to a predicted vector value."""
    weights = lagrange_weights(target)
    mapping = np.zeros((dim, 4 * dim), dtype=complex)
    identity = np.eye(dim, dtype=complex)
    for j, weight in enumerate(weights):
        block = slice(j * dim, (j + 1) * dim)
        mapping[:, block] = weight * identity
    return mapping


def vector_projected_galerkin_response(response_diag: np.ndarray,
                                       coupling_strength: float,
                                       rank: int) -> np.ndarray:
    """Frozen low-rank Galerkin response matrix for source defects.

    The exact field response is -g R source.  The Galerkin approximation solves
    L delta_E = -g delta_source in the recycled low-mode field subspace, where
    L = R^{-1}.  With the modal basis used here, this is a literal projected
    operator solve, not a scalar feedback multiplier.
    """
    dim = len(response_diag)
    rank = max(0, min(rank, dim))
    if rank == 0 or coupling_strength == 0.0:
        return np.zeros((dim, dim), dtype=complex)
    basis = np.eye(dim, rank, dtype=complex)
    operator = np.diag(1.0 / response_diag)
    projected_operator = basis.conj().T @ operator @ basis
    projected_rhs = -coupling_strength * basis.conj().T
    coeffs = np.linalg.solve(projected_operator, projected_rhs)
    return basis @ coeffs


def vector_history_matrix(z: complex,
                          coupling_strength: float,
                          method: str,
                          theta: float,
                          dim: int,
                          rank: int,
                          response_decay: float,
                          response_model: str = "elliptic") -> np.ndarray:
    """Amplification matrix for vector-valued field-reconstruction toys.

    State vector:
        [y_n, y_{n-1}, y_{n-2}, y_{n-3}]

    The endpoint field history is assumed source-consistent, i.e. a history
    field is the exact field response to the corresponding source history.
    Stage correction options:

    - ``cubic``: no same-stage source feedback;
    - ``feedback``: scalar theta fraction of the exact modal response;
    - ``galerkin``: frozen recycled low-rank Galerkin response.
    """
    response_diag = response_spectrum(dim, response_decay, response_model)
    exact_response = -coupling_strength * np.diag(response_diag)
    if method == "cubic":
        correction_response = np.zeros((dim, dim), dtype=complex)
    elif method == "feedback":
        correction_response = theta * exact_response
    elif method == "galerkin":
        correction_response = vector_projected_galerkin_response(
            response_diag, coupling_strength, rank)
    else:
        raise ValueError(f"unknown vector toy method: {method}")

    identity = np.eye(dim, dtype=complex)
    y0 = np.zeros((dim, 4 * dim), dtype=complex)
    y0[:, :dim] = identity
    pred0 = vector_lagrange_map(dim, 0.0)
    predhalf = vector_lagrange_map(dim, 0.5)
    pred1 = vector_lagrange_map(dim, 1.0)

    def rhs(y: np.ndarray, ypred: np.ndarray) -> np.ndarray:
        field = exact_response @ ypred + correction_response @ (y - ypred)
        return z * y + field

    k1 = rhs(y0, pred0)
    y2 = y0 + 0.5 * k1
    k2 = rhs(y2, predhalf)
    y3 = y0 + 0.5 * k2
    k3 = rhs(y3, predhalf)
    y4 = y0 + k3
    k4 = rhs(y4, pred1)
    ynext = y0 + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

    amplification = np.zeros((4 * dim, 4 * dim), dtype=complex)
    amplification[:dim, :] = ynext
    amplification[dim:2 * dim, :dim] = identity
    amplification[2 * dim:3 * dim, dim:2 * dim] = identity
    amplification[3 * dim:4 * dim, 2 * dim:3 * dim] = identity
    return amplification


def vector_full_radius(z: np.ndarray,
                       coupling_strength: float,
                       dim: int,
                       response_decay: float,
                       response_model: str) -> np.ndarray:
    """Full RK4 spectral radius for the vector toy with exact field response."""
    xp = get_array_module()
    response_diag = xp.asarray(response_spectrum(dim, response_decay,
                                                 response_model))
    effective_z = xp.asarray(z)[..., None] - coupling_strength * response_diag
    return xp.max(rk4_radius(effective_z), axis=-1)


def vector_am4_pece_radius(z: np.ndarray,
                           coupling_strength: float,
                           dim: int,
                           response_decay: float,
                           response_model: str,
                           chunk_size: int = 4096) -> np.ndarray:
    """AM4 PECE spectral radius for the exactly coupled vector toy."""
    response_diag = response_spectrum(dim, response_decay, response_model)
    effective_z = z[..., None] - coupling_strength * response_diag
    radii = am4_pece_radius(effective_z, chunk_size=chunk_size)
    return np.max(radii, axis=-1)


def scalar_reconstruction_radius(z: np.ndarray,
                                 exact_feedback: np.ndarray,
                                 correction_feedback: np.ndarray,
                                 chunk_size: int = 4096) -> np.ndarray:
    """Batched radius for decoupled RK4 history-reconstruction modes.

    Each mode follows

        y' = z y + E,
        E_stage = exact_feedback * y_pred
                  + correction_feedback * (y_stage - y_pred).

    The vector toy uses diagonal modal field responses, so its amplification
    spectrum is the union of these 4x4 scalar history spectra.
    """
    xp = get_array_module()
    flat = xp.asarray(z, dtype=complex).ravel()
    exact = xp.asarray(exact_feedback, dtype=complex)
    correction = xp.asarray(correction_feedback, dtype=complex)
    if exact.shape != correction.shape:
        raise ValueError("exact and correction feedback arrays must match")
    if exact.ndim != 1:
        raise ValueError("feedback arrays must be one-dimensional")

    dim = exact.size
    radius = xp.empty(flat.shape, dtype=float)
    chunk_size = max(int(chunk_size), 1)
    y0 = xp.asarray([1.0, 0.0, 0.0, 0.0], dtype=complex)
    pred0 = xp.asarray(lagrange_weights(0.0), dtype=complex)
    predhalf = xp.asarray(lagrange_weights(0.5), dtype=complex)
    pred1 = xp.asarray(lagrange_weights(1.0), dtype=complex)

    for start in range(0, flat.size, chunk_size):
        values = flat[start:start + chunk_size]
        z_mode = values[:, None]
        a = z_mode + correction[None, :]
        b = (exact - correction)[None, :]

        def rhs(y: np.ndarray, ypred: np.ndarray) -> np.ndarray:
            return a[..., None] * y + b[..., None] * ypred

        k1 = rhs(y0, pred0)
        y2 = y0 + 0.5 * k1
        k2 = rhs(y2, predhalf)
        y3 = y0 + 0.5 * k2
        k3 = rhs(y3, predhalf)
        y4 = y0 + k3
        k4 = rhs(y4, pred1)
        ynext = y0 + (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0

        matrices = xp.zeros((values.size, dim, 4, 4), dtype=complex)
        matrices[:, :, 0, :] = ynext
        matrices[:, :, 1, 0] = 1.0
        matrices[:, :, 2, 1] = 1.0
        matrices[:, :, 3, 2] = 1.0
        eigenvalues = xp.linalg.eigvals(matrices.reshape(-1, 4, 4))
        mode_radius = xp.max(xp.abs(eigenvalues), axis=1).reshape(values.size, dim)
        radius[start:start + values.size] = xp.max(mode_radius, axis=1)
    return radius.reshape(z.shape)


def vector_history_radius(method: str,
                          z: np.ndarray,
                          coupling_strength: float,
                          theta: float,
                          dim: int,
                          rank: int,
                          response_decay: float,
                          response_model: str,
                          chunk_size: int = 4096) -> np.ndarray:
    """Fast spectral radius for vector-valued field-reconstruction toys."""
    response_diag = response_spectrum(dim, response_decay, response_model)
    exact_feedback = -coupling_strength * response_diag
    if method == "cubic":
        correction_feedback = np.zeros(dim, dtype=complex)
    elif method == "feedback":
        correction_feedback = theta * exact_feedback
    elif method == "galerkin":
        rank = max(0, min(rank, dim))
        correction_feedback = np.zeros(dim, dtype=complex)
        correction_feedback[:rank] = exact_feedback[:rank]
    else:
        raise ValueError(f"unknown vector toy method: {method}")
    return scalar_reconstruction_radius(z,
                                        exact_feedback,
                                        correction_feedback,
                                        chunk_size=chunk_size)


def toy_radius(method: str,
               z: np.ndarray,
               field_feedback: complex,
               theta: float,
               toy_dim: int = 1,
               galerkin_rank: int = 1,
               response_decay: float = 0.6,
               response_model: str = "elliptic",
               chunk_size: int = 4096) -> np.ndarray:
    """Spectral radius for one toy-system method over a complex grid."""
    if toy_dim <= 1:
        if method == "full":
            return scalar_full_rk4_radius(z, field_feedback)
        if method == "am4":
            return am4_pece_radius(z + field_feedback, chunk_size=chunk_size)
        if method == "cubic":
            return matrix_radius(
                lambda value: scalar_cubic_field_history_matrix(
                    value, field_feedback),
                z)
        if method == "feedback":
            return matrix_radius(
                lambda value: scalar_feedback_history_matrix(
                    value, field_feedback, theta),
                z)
        if method == "galerkin":
            return matrix_radius(
                lambda value: scalar_feedback_history_matrix(
                    value, field_feedback, min(galerkin_rank, 1)),
                z)
    coupling_strength = -float(np.real(field_feedback))
    if method == "full":
        return vector_full_radius(z, coupling_strength, toy_dim,
                                  response_decay, response_model)
    if method == "am4":
        return vector_am4_pece_radius(z, coupling_strength, toy_dim,
                                      response_decay, response_model,
                                      chunk_size)
    if method in {"cubic", "feedback", "galerkin"}:
        return vector_history_radius(method,
                                     z,
                                     coupling_strength,
                                     theta,
                                     toy_dim,
                                     galerkin_rank,
                                     response_decay,
                                     response_model,
                                     chunk_size)
    raise ValueError(f"unknown toy method: {method}")


def build_grid(xmin: float,
               xmax: float,
               ymin: float,
               ymax: float,
               n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    real = np.linspace(xmin, xmax, n)
    imag = np.linspace(ymin, ymax, n)
    x, y = np.meshgrid(real, imag)
    return x, y, x + 1j * y


def configure_matplotlib() -> None:
    os.environ.setdefault(
        "MPLCONFIGDIR",
        os.path.join(tempfile.gettempdir(), "kinetic_time_schemes_matplotlib"))
    import matplotlib

    matplotlib.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 9,
    })


def plot_stability(path: str,
                   xmin: float,
                   xmax: float,
                   ymin: float,
                   ymax: float,
                   n: int) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    x, y, z = build_grid(xmin, xmax, ymin, ymax, n)
    methods: list[tuple[str, np.ndarray]] = [
        ("RK4", rk4_radius(z)),
        ("AB4", matrix_radius(ab4_matrix, z)),
        ("AM4 PECE", am4_pece_radius(z)),
    ]

    fig, axes = plt.subplots(1, len(methods), figsize=(12.0, 4.0),
                             constrained_layout=True)
    levels = [0.0, 1.0, 8.0]
    for axis, (name, radius) in zip(axes, methods):
        radius = to_numpy_array(radius)
        stable = radius <= 1.0 + 1.0e-12
        axis.contourf(x, y, stable.astype(float),
                      levels=[-0.5, 0.5, 1.5],
                      colors=["#f3f4f6", "#6baed6"],
                      alpha=0.95)
        axis.contour(x, y, radius, levels=[1.0],
                     colors="black", linewidths=1.2)
        axis.contour(x, y, np.minimum(radius, levels[-1]),
                     levels=levels[1:],
                     colors=["black"],
                     linewidths=[0.4],
                     alpha=0.2)
        axis.axhline(0.0, color="0.25", linewidth=0.7)
        axis.axvline(0.0, color="0.25", linewidth=0.7)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(name)
        axis.set_xlabel(r"$\mathrm{Re}(z)$")
        axis.set_ylabel(r"$\mathrm{Im}(z)$")
        axis.grid(True, alpha=0.18)
        axis.text(0.04, 0.04, r"stable: $\rho \leq 1$",
                  transform=axis.transAxes,
                  fontsize=8,
                  bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.85})

    fig.savefig(path, dpi=200)


def plot_toy_stability(path: str,
                       xmin: float,
                       xmax: float,
                       ymin: float,
                       ymax: float,
                       n: int,
                       field_feedback: complex,
                       theta: float,
                       toy_dim: int,
                       galerkin_rank: int,
                       response_decay: float,
                       response_model: str,
                       chunk_size: int) -> None:
    """Plot augmented-history spectral-radius regions for the toy system."""
    configure_matplotlib()
    import matplotlib.pyplot as plt

    x, y, z = build_grid(xmin, xmax, ymin, ymax, n)
    methods: list[tuple[str, np.ndarray]] = [
        ("full RK4",
         toy_radius("full", z, field_feedback, theta, toy_dim, galerkin_rank,
                    response_decay, response_model, chunk_size)),
        ("AM4 PECE",
         toy_radius("am4", z, field_feedback, theta, toy_dim, galerkin_rank,
                    response_decay, response_model, chunk_size)),
        ("predictor only",
         toy_radius("cubic", z, field_feedback, theta, toy_dim, galerkin_rank,
                    response_decay, response_model, chunk_size)),
        (rf"Galerkin rank {galerkin_rank}/{toy_dim}",
         toy_radius("galerkin", z, field_feedback, theta, toy_dim,
                    galerkin_rank, response_decay, response_model,
                    chunk_size)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 7.7),
                             constrained_layout=True)
    axes_flat = list(axes.ravel())
    for axis, (name, radius) in zip(axes_flat, methods):
        radius = to_numpy_array(radius)
        stable = radius <= 1.0 + 1.0e-12
        axis.contourf(x, y, stable.astype(float),
                      levels=[-0.5, 0.5, 1.5],
                      colors=["#f3f4f6", "#74add1"],
                      alpha=0.95)
        axis.contour(x, y, radius, levels=[1.0],
                     colors="black", linewidths=1.2)
        axis.axhline(0.0, color="0.25", linewidth=0.7)
        axis.axvline(0.0, color="0.25", linewidth=0.7)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(name)
        axis.set_xlabel(r"$\mathrm{Re}(z)$")
        axis.set_ylabel(r"$\mathrm{Im}(z)$")
        axis.grid(True, alpha=0.18)
        axis.text(0.04, 0.04,
                  rf"$\mu\Delta t={field_feedback:g}$" "\n"
                  r"stable: $\rho(G)\leq 1$",
                  transform=axis.transAxes,
                  fontsize=8,
                  bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.85})

    fig.savefig(path, dpi=200)


def boundary_mask(stable: np.ndarray) -> np.ndarray:
    """Return stable grid cells adjacent to an unstable cell or domain edge."""
    padded = np.pad(stable, 1, mode="constant", constant_values=False)
    interior = padded[1:-1, 1:-1, 1:-1]
    neighbor_unstable = np.zeros_like(interior, dtype=bool)
    for axis in range(3):
        lower = [slice(1, -1), slice(1, -1), slice(1, -1)]
        upper = [slice(1, -1), slice(1, -1), slice(1, -1)]
        lower[axis] = slice(0, -2)
        upper[axis] = slice(2, None)
        neighbor_unstable |= (
            ~padded[tuple(lower)] |
            ~padded[tuple(upper)]
        )
    return interior & neighbor_unstable


def plot_toy_stability_3d(path: str,
                          xmin: float,
                          xmax: float,
                          ymin: float,
                          ymax: float,
                          n: int,
                          coupling_min: float,
                          coupling_max: float,
                          num_coupling: int,
                          theta: float,
                          toy_dim: int,
                          galerkin_rank: int,
                          response_decay: float,
                          response_model: str,
                          chunk_size: int,
                          workers: int) -> None:
    """Plot stable-volume boundaries over (Re z, Im z, coupling strength)."""
    configure_matplotlib()
    import matplotlib.pyplot as plt

    real = np.linspace(xmin, xmax, n)
    imag = np.linspace(ymin, ymax, n)
    coupling = np.linspace(coupling_min, coupling_max, num_coupling)
    x, y = np.meshgrid(real, imag)
    z = x + 1j * y

    method_data = [
        ("full RK4", "full"),
        ("AM4 PECE", "am4"),
        ("predictor only", "cubic"),
        (rf"Galerkin rank {galerkin_rank}/{toy_dim}", "galerkin"),
    ]
    fig = plt.figure(figsize=(10.2, 8.2), constrained_layout=True)
    for index, (title, method) in enumerate(method_data, start=1):
        stable = np.empty((num_coupling, n, n), dtype=bool)
        def stable_for_strength(strength: float) -> np.ndarray:
            radius = toy_radius(method,
                                z,
                                -strength,
                                theta,
                                toy_dim,
                                galerkin_rank,
                                response_decay,
                                response_model,
                                chunk_size)
            return to_numpy_array(radius <= 1.0 + 1.0e-12)

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as executor:
                for k, mask in enumerate(executor.map(stable_for_strength, coupling)):
                    stable[k, :, :] = mask
        else:
            for k, strength in enumerate(coupling):
                stable[k, :, :] = stable_for_strength(strength)

        boundary = boundary_mask(stable)
        kk, jj, ii = np.nonzero(boundary)
        if len(ii) > 35000:
            keep = np.linspace(0, len(ii) - 1, 35000).astype(int)
            ii = ii[keep]
            jj = jj[keep]
            kk = kk[keep]

        axis = fig.add_subplot(2, 2, index, projection="3d")
        if len(ii):
            colors = coupling[kk]
            axis.scatter(real[ii], imag[jj], coupling[kk],
                         c=colors,
                         cmap="viridis",
                         s=1.2,
                         alpha=0.42,
                         linewidths=0.0,
                         depthshade=False)
        axis.set_title(title)
        axis.set_xlabel(r"$\mathrm{Re}(z)$")
        axis.set_ylabel(r"$\mathrm{Im}(z)$")
        axis.set_zlabel(r"$g=-\mu\Delta t$")
        axis.set_xlim(xmin, xmax)
        axis.set_ylim(ymin, ymax)
        axis.set_zlim(coupling_min, coupling_max)
        axis.view_init(elev=24.0, azim=-58.0)
        axis.grid(True, alpha=0.2)

    fig.savefig(path, dpi=200)


def max_stable_coupling_surface(method: str,
                                z: np.ndarray,
                                coupling: np.ndarray,
                                theta: float,
                                toy_dim: int,
                                galerkin_rank: int,
                                response_decay: float,
                                response_model: str,
                                chunk_size: int = 4096,
                                workers: int = 1) -> np.ndarray:
    """Return max stable coupling g for each complex-plane grid point."""
    gmax = np.full(z.shape, np.nan, dtype=float)

    def stable_for_strength(strength: float) -> np.ndarray:
        radius = toy_radius(method,
                            z,
                            -strength,
                            theta,
                            toy_dim,
                            galerkin_rank,
                            response_decay,
                            response_model,
                            chunk_size)
        return to_numpy_array(radius <= 1.0 + 1.0e-12)

    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for strength, stable in zip(coupling,
                                        executor.map(stable_for_strength, coupling),
                                        strict=True):
                gmax = np.where(stable, strength, gmax)
    else:
        for strength in coupling:
            stable = stable_for_strength(strength)
            gmax = np.where(stable, strength, gmax)
    return gmax


def plot_toy_stability_3d_surface(path: str,
                                  xmin: float,
                                  xmax: float,
                                  ymin: float,
                                  ymax: float,
                                  n: int,
                                  coupling_min: float,
                                  coupling_max: float,
                                  num_coupling: int,
                                  theta: float,
                                  toy_dim: int,
                                  galerkin_rank: int,
                                  response_decay: float,
                                  response_model: str,
                                  chunk_size: int,
                                  workers: int) -> None:
    """Plot max-stable-coupling surfaces over the complex plane."""
    configure_matplotlib()
    import matplotlib.pyplot as plt
    from matplotlib import cm

    real = np.linspace(xmin, xmax, n)
    imag = np.linspace(ymin, ymax, n)
    coupling = np.linspace(coupling_min, coupling_max, num_coupling)
    x, y = np.meshgrid(real, imag)
    z = x + 1j * y

    method_data = [
        ("full RK4", "full"),
        ("AM4 PECE", "am4"),
        ("predictor only", "cubic"),
        (rf"Galerkin rank {galerkin_rank}/{toy_dim}", "galerkin"),
    ]
    fig = plt.figure(figsize=(10.2, 8.2), constrained_layout=True)
    for index, (title, method) in enumerate(method_data, start=1):
        gmax = max_stable_coupling_surface(method,
                                           z,
                                           coupling,
                                           theta,
                                           toy_dim,
                                           galerkin_rank,
                                           response_decay,
                                           response_model,
                                           chunk_size,
                                           workers)
        axis = fig.add_subplot(2, 2, index, projection="3d")
        masked = np.ma.masked_invalid(gmax)
        if np.any(np.isfinite(gmax)):
            normed = np.clip((masked - coupling_min) /
                             max(coupling_max - coupling_min, 1.0e-14),
                             0.0,
                             1.0)
            axis.plot_surface(x,
                              y,
                              masked,
                              rstride=1,
                              cstride=1,
                              facecolors=cm.viridis(normed),
                              linewidth=0.0,
                              antialiased=True,
                              shade=False,
                              alpha=0.92)
            axis.contour(x,
                         y,
                         np.where(np.isfinite(gmax), gmax, coupling_min),
                         zdir="z",
                         offset=coupling_min,
                         levels=8,
                         cmap="viridis",
                         linewidths=0.8,
                         alpha=0.65)
        axis.set_title(title)
        axis.set_xlabel(r"$\mathrm{Re}(z)$")
        axis.set_ylabel(r"$\mathrm{Im}(z)$")
        axis.set_zlabel(r"$g_{\max}$")
        axis.set_xlim(xmin, xmax)
        axis.set_ylim(ymin, ymax)
        axis.set_zlim(coupling_min, coupling_max)
        axis.view_init(elev=28.0, azim=-55.0)
        axis.grid(True, alpha=0.2)

    fig.savefig(path, dpi=200)


def plot_toy_coupling_capacity(path: str,
                               xmin: float,
                               xmax: float,
                               ymin: float,
                               ymax: float,
                               n: int,
                               coupling_min: float,
                               coupling_max: float,
                               num_coupling: int,
                               theta: float,
                               toy_dim: int,
                               galerkin_rank: int,
                               response_decay: float,
                               response_model: str,
                               chunk_size: int,
                               workers: int) -> None:
    """Plot 2D heatmaps of max stable coupling over the complex plane."""
    configure_matplotlib()
    import matplotlib.pyplot as plt

    real = np.linspace(xmin, xmax, n)
    imag = np.linspace(ymin, ymax, n)
    coupling = np.linspace(coupling_min, coupling_max, num_coupling)
    x, y = np.meshgrid(real, imag)
    z = x + 1j * y

    method_data = [
        ("full RK4", "full"),
        ("AM4 PECE", "am4"),
        ("predictor only", "cubic"),
        (rf"Galerkin rank {galerkin_rank}/{toy_dim}", "galerkin"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.7),
                             constrained_layout=True)
    levels = np.linspace(coupling_min, coupling_max, 17)
    contour_levels = np.linspace(coupling_min, coupling_max, 5)
    image = None
    for axis, (title, method) in zip(axes.ravel(), method_data):
        gmax = max_stable_coupling_surface(method,
                                           z,
                                           coupling,
                                           theta,
                                           toy_dim,
                                           galerkin_rank,
                                           response_decay,
                                           response_model,
                                           chunk_size,
                                           workers)
        masked = np.ma.masked_invalid(gmax)
        image = axis.contourf(x,
                              y,
                              masked,
                              levels=levels,
                              cmap="viridis",
                              extend="neither")
        if np.any(np.isfinite(gmax)):
            axis.contour(x,
                         y,
                         masked,
                         levels=contour_levels,
                         colors="black",
                         linewidths=0.55,
                         alpha=0.45)
        axis.contourf(x,
                      y,
                      np.isnan(gmax),
                      levels=[0.5, 1.5],
                      colors=["#f0f1f3"],
                      alpha=0.85)
        axis.axhline(0.0, color="0.25", linewidth=0.7)
        axis.axvline(0.0, color="0.25", linewidth=0.7)
        axis.set_aspect("equal", adjustable="box")
        axis.set_title(title)
        axis.set_xlabel(r"$\mathrm{Re}(z)$")
        axis.set_ylabel(r"$\mathrm{Im}(z)$")
        axis.grid(True, alpha=0.16)

    if image is not None:
        fig.colorbar(image,
                     ax=axes.ravel().tolist(),
                     shrink=0.92,
                     label=r"$g_{\max}$")
    fig.savefig(path, dpi=200)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",
                        choices=("standard",
                                 "toy",
                                 "toy3d",
                                 "toy3d-surface",
                                 "toy-coupling-map"),
                        default="standard")
    parser.add_argument("--xmin", type=float, default=-4.0)
    parser.add_argument("--xmax", type=float, default=1.0)
    parser.add_argument("--ymin", type=float, default=-4.0)
    parser.add_argument("--ymax", type=float, default=4.0)
    parser.add_argument("--n", type=int, default=420)
    parser.add_argument("--field-feedback", type=complex, default=-1.0 + 0.0j,
                        help="Toy-mode value of mu*dt.")
    parser.add_argument("--theta", type=float, default=0.5,
                        help="Toy-mode feedback-aware correction gain.")
    parser.add_argument("--toy-dim", type=int, default=4,
                        help="Toy field/source mode count. Use >1 for real low-rank Galerkin.")
    parser.add_argument("--galerkin-rank", type=int, default=4,
                        help="Frozen recycled Galerkin subspace rank.")
    parser.add_argument("--response-decay", type=float, default=0.6,
                        help=("Elliptic response decay across toy modes. "
                              "Used only with --response-model elliptic."))
    parser.add_argument("--response-model",
                        choices=("elliptic", "poisson-e", "poisson-phi"),
                        default="elliptic",
                        help=("Toy source-to-field response. poisson-e uses "
                              "|E_k/rho_k|~1/k for Vlasov-Poisson Landau "
                              "damping; poisson-phi uses |phi_k/rho_k|~1/k^2."))
    parser.add_argument("--coupling-min", type=float, default=0.0,
                        help="Toy3d minimum dissipative strength g=-mu*dt.")
    parser.add_argument("--coupling-max", type=float, default=1.0,
                        help="Toy3d maximum dissipative strength g=-mu*dt.")
    parser.add_argument("--num-coupling", type=int, default=42,
                        help="Toy3d coupling grid count.")
    parser.add_argument("--chunk-size", type=int, default=4096,
                        help=("Batched eigensolve chunk size for toy vector "
                              "modes. Larger is faster but uses more memory."))
    parser.add_argument("--workers", type=int, default=1,
                        help=("CPU worker threads for coupling sweeps. Use "
                              "1 to avoid BLAS oversubscription."))
    parser.add_argument("--array-backend",
                        choices=("numpy", "cupy"),
                        default=None,
                        help=("Array backend for batched toy eigensolves. "
                              "Plotting still happens on CPU."))
    parser.add_argument("--output", type=str,
                        default="/tmp/kinetic_time_scheme_stability_regions.png")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.array_backend is not None:
        set_backend(args.array_backend)
    if args.mode == "standard":
        plot_stability(args.output,
                       xmin=args.xmin,
                       xmax=args.xmax,
                       ymin=args.ymin,
                       ymax=args.ymax,
                       n=args.n)
    elif args.mode == "toy":
        plot_toy_stability(args.output,
                           xmin=args.xmin,
                           xmax=args.xmax,
                           ymin=args.ymin,
                           ymax=args.ymax,
                           n=args.n,
                           field_feedback=args.field_feedback,
                           theta=args.theta,
                           toy_dim=args.toy_dim,
                           galerkin_rank=args.galerkin_rank,
                           response_decay=args.response_decay,
                           response_model=args.response_model,
                           chunk_size=args.chunk_size)
    elif args.mode == "toy3d":
        plot_toy_stability_3d(args.output,
                              xmin=args.xmin,
                              xmax=args.xmax,
                              ymin=args.ymin,
                              ymax=args.ymax,
                              n=args.n,
                              coupling_min=args.coupling_min,
                              coupling_max=args.coupling_max,
                              num_coupling=args.num_coupling,
                              theta=args.theta,
                              toy_dim=args.toy_dim,
                              galerkin_rank=args.galerkin_rank,
                              response_decay=args.response_decay,
                              response_model=args.response_model,
                              chunk_size=args.chunk_size,
                              workers=args.workers)
    elif args.mode == "toy3d-surface":
        plot_toy_stability_3d_surface(args.output,
                                      xmin=args.xmin,
                                      xmax=args.xmax,
                                      ymin=args.ymin,
                                      ymax=args.ymax,
                                      n=args.n,
                                      coupling_min=args.coupling_min,
                                      coupling_max=args.coupling_max,
                                      num_coupling=args.num_coupling,
                                      theta=args.theta,
                                      toy_dim=args.toy_dim,
                                      galerkin_rank=args.galerkin_rank,
                                      response_decay=args.response_decay,
                                      response_model=args.response_model,
                                      chunk_size=args.chunk_size,
                                      workers=args.workers)
    else:
        plot_toy_coupling_capacity(args.output,
                                   xmin=args.xmin,
                                   xmax=args.xmax,
                                   ymin=args.ymin,
                                   ymax=args.ymax,
                                   n=args.n,
                                   coupling_min=args.coupling_min,
                                   coupling_max=args.coupling_max,
                                   num_coupling=args.num_coupling,
                                   theta=args.theta,
                                   toy_dim=args.toy_dim,
                                   galerkin_rank=args.galerkin_rank,
                                   response_decay=args.response_decay,
                                   response_model=args.response_model,
                                   chunk_size=args.chunk_size,
                                   workers=args.workers)
    print(args.output)


if __name__ == "__main__":
    main()
