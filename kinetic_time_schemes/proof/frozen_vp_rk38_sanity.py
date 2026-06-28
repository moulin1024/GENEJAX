"""Frozen nonlinear VP sanity plot for full RK4 3/8-rule.

This script generates a nonlinear Landau snapshot, freezes it, assembles the
dense finite-difference Jacobian of one full-stage Poisson RK4 3/8 step, and
plots its amplification spectrum.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as onp


PACKAGE_PARENT = Path(__file__).resolve().parents[2]
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from kinetic_time_schemes.array_backend import asnumpy, np, set_backend  # noqa: E402
from kinetic_time_schemes.benchmarks.nonlinear_landau.frozen_spectrum import (  # noqa: E402
    dense_jacobian,
    initial_distribution,
    make_grid,
    poisson_field,
    project_dealiased_2d,
    rhs_with_field,
)


def configure_matplotlib() -> None:
    if "MPLCONFIGDIR" not in os.environ:
        cache_dir = Path(tempfile.gettempdir()) / "kinetic_time_schemes_matplotlib"
        cache_dir.mkdir(parents=True, exist_ok=True)
        os.environ["MPLCONFIGDIR"] = str(cache_dir)
    import matplotlib

    matplotlib.use("Agg")


def rk38_full_step(grid, _time: float, state, dt: float):
    """Full-stage Poisson RK4 3/8 step for nonlinear Landau VP."""
    state = project_dealiased_2d(grid, state)

    e1, _ = poisson_field(grid, state)
    k1 = rhs_with_field(grid, state, e1)

    f2 = project_dealiased_2d(grid, state + (dt / 3.0) * k1)
    e2, _ = poisson_field(grid, f2)
    k2 = rhs_with_field(grid, f2, e2)

    f3 = project_dealiased_2d(grid, state + dt * ((-1.0 / 3.0) * k1 + k2))
    e3, _ = poisson_field(grid, f3)
    k3 = rhs_with_field(grid, f3, e3)

    f4 = project_dealiased_2d(grid, state + dt * (k1 - k2 + k3))
    e4, _ = poisson_field(grid, f4)
    k4 = rhs_with_field(grid, f4, e4)

    return project_dealiased_2d(
        grid,
        state + (dt / 8.0) * (k1 + 3.0 * k2 + 3.0 * k3 + k4),
    )


def generate_snapshot(grid, alpha: float, dt: float, snapshot_time: float):
    steps = round(snapshot_time / dt)
    if abs(steps * dt - snapshot_time) > 1.0e-12:
        raise ValueError("snapshot_time must be an integer multiple of dt")
    state = initial_distribution(grid, alpha)
    time = 0.0
    for _ in range(steps):
        state = rk38_full_step(grid, time, state, dt)
        time += dt
    return time, state


def rk4_stability_polynomial(z):
    return 1.0 + z + 0.5 * z**2 + z**3 / 6.0 + z**4 / 24.0


def plot_result(path: Path, eigenvalues, args) -> None:
    configure_matplotlib()
    import matplotlib.pyplot as plt

    eig = onp.asarray(eigenvalues)
    radii = onp.abs(eig)
    spectral_radius = float(onp.max(radii))

    theta = onp.linspace(0.0, 2.0 * math.pi, 512)
    unit_x = onp.cos(theta)
    unit_y = onp.sin(theta)

    real = onp.linspace(-4.0, 2.0, 520)
    imag = onp.linspace(-4.0, 4.0, 520)
    x, y = onp.meshgrid(real, imag)
    z = x + 1j * y
    stable = onp.abs(rk4_stability_polynomial(z)) <= 1.0
    z_eff = onp.log(eig)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.2), constrained_layout=True)

    axes[0].plot(unit_x, unit_y, color="black", linestyle="--", linewidth=1.0)
    axes[0].scatter(eig.real, eig.imag, s=13, alpha=0.75)
    axes[0].set_aspect("equal", adjustable="box")
    axes[0].set_xlabel(r"$\Re \mu$")
    axes[0].set_ylabel(r"$\Im \mu$")
    axes[0].set_title(
        rf"Amplification spectrum, $\rho={spectral_radius:.6f}$")
    axes[0].grid(alpha=0.25)

    axes[1].contourf(x, y, stable, levels=[-0.5, 0.5, 1.5],
                     colors=["white", "#d8ecff"])
    axes[1].contour(x, y, onp.abs(rk4_stability_polynomial(z)),
                    levels=[1.0], colors=["#1f4e79"], linewidths=1.4)
    axes[1].scatter(z_eff.real, z_eff.imag, s=13, alpha=0.75)
    axes[1].axhline(0.0, color="black", linewidth=0.65)
    axes[1].axvline(0.0, color="black", linewidth=0.65)
    axes[1].set_aspect("equal", adjustable="box")
    axes[1].set_xlim(real[0], real[-1])
    axes[1].set_ylim(imag[0], imag[-1])
    axes[1].set_xlabel(r"$\Re \log\mu$")
    axes[1].set_ylabel(r"$\Im \log\mu$")
    axes[1].set_title(r"Principal-log effective spectrum over RK4 3/8 region")
    axes[1].grid(alpha=0.18)

    fig.suptitle(
        "Frozen nonlinear 1D1V Vlasov-Poisson, full RK4 3/8 sanity check\n"
        + rf"$N_x={args.nx}$, $N_v={args.nv}$, $\alpha={args.alpha}$, "
        + rf"$\Delta t={args.dt}$, snapshot $t={args.snapshot_time}$",
        fontsize=12.5,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def run(args: argparse.Namespace) -> None:
    if args.array_backend is not None:
        set_backend(args.array_backend)
    grid = make_grid(args.nx, args.nv, args.k_wave, args.vmax)
    time, state = generate_snapshot(grid, args.alpha, args.dt,
                                    args.snapshot_time)
    matrix = dense_jacobian(
        lambda trial_state: rk38_full_step(grid, time, trial_state, args.dt),
        state,
        args.epsilon,
    )
    eigenvalues = onp.asarray(asnumpy(np.linalg.eigvals(matrix)))
    output = Path(args.output)
    plot_result(output, eigenvalues, args)
    print(output)
    print(f"dimension={matrix.shape[0]}")
    print(f"spectral_radius={float(onp.max(onp.abs(eigenvalues))):.12g}")
    print(f"unstable_count={int(onp.count_nonzero(onp.abs(eigenvalues) > 1.0 + 1.0e-10))}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=8)
    parser.add_argument("--nv", type=int, default=12)
    parser.add_argument("--k-wave", type=float, default=0.5)
    parser.add_argument("--vmax", type=float, default=6.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--dt", type=float, default=0.04)
    parser.add_argument("--snapshot-time", type=float, default=0.4)
    parser.add_argument("--epsilon", type=float, default=1.0e-7)
    parser.add_argument("--array-backend", choices=("numpy", "cupy"),
                        default=None)
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "figures"
                    / "frozen_vp_rk38_sanity.png"),
    )
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
