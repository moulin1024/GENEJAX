"""Plot a 3D phase-space view with density and velocity marginals."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import numpy as np


if "MPLCONFIGDIR" not in os.environ:
    cache_dir = Path(tempfile.gettempdir()) / "kinetic_time_schemes_matplotlib"
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(cache_dir)

import matplotlib as mpl
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def configure_style() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.0,
        "axes.labelsize": 8.0,
    "axes.titlesize": 8.5,
        "xtick.labelsize": 7.0,
        "ytick.labelsize": 7.0,
        "axes.linewidth": 0.55,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def hermite_basis_values(modes: int, velocity: np.ndarray) -> np.ndarray:
    basis = np.zeros((modes, velocity.shape[0]), dtype=float)
    weight = np.exp(-0.5 * velocity * velocity) / np.sqrt(2.0 * np.pi)
    if modes == 0:
        return basis
    basis[0, :] = weight
    if modes == 1:
        return basis
    basis[1, :] = velocity * basis[0, :]
    for mode in range(1, modes - 1):
        basis[mode + 1, :] = (
            velocity * basis[mode] / np.sqrt(mode + 1)
            - np.sqrt(mode / (mode + 1)) * basis[mode - 1]
        )
    return basis


def reconstruct_hermite_distribution(
    coeffs: np.ndarray,
    *,
    vmax: float,
    num_velocity: int,
) -> tuple[np.ndarray, np.ndarray]:
    velocity = np.linspace(-vmax, vmax, num_velocity)
    basis = hermite_basis_values(coeffs.shape[1], velocity)
    return velocity, coeffs @ basis


def load_phase_space(path: Path, method: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "final_state" in payload:
        final_state = payload["final_state"]
        x = np.asarray(final_state["x"], dtype=float)
        v = np.asarray(final_state["v"], dtype=float)
        f = np.asarray(final_state[method], dtype=float)
    else:
        state_path = Path(payload["final_state_file"])
        if not state_path.is_absolute():
            state_path = path.parent / state_path
        with np.load(state_path) as final_state:
            x = np.asarray(final_state["x"], dtype=float)
            v = np.asarray(final_state["v"], dtype=float)
            f = np.asarray(final_state[method], dtype=float)

    config = payload["config"]
    if config.get("velocity_space") == "hermite":
        v, f = reconstruct_hermite_distribution(
            f,
            vmax=float(config.get("vmax", 6.0)),
            num_velocity=max(4 * int(config["nv"]), 384),
        )
    return x, v, f, config


def downsample_2d(x: np.ndarray,
                  v: np.ndarray,
                  f: np.ndarray,
                  *,
                  nx: int,
                  nv: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ix = np.unique(np.linspace(0, x.size - 1, min(nx, x.size)).astype(int))
    iv = np.unique(np.linspace(0, v.size - 1, min(nv, v.size)).astype(int))
    return x[ix], v[iv], f[np.ix_(ix, iv)]


def normalize(values: np.ndarray, *, top: float = 1.0) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    span = float(np.max(values) - np.min(values))
    if span <= 0.0:
        return np.zeros_like(values)
    return top * (values - np.min(values)) / span


def add_wall_profile_x(ax,
                       x: np.ndarray,
                       y_wall: float,
                       z0: float,
                       height: np.ndarray,
                       *,
                       facecolor: str,
                       edgecolor: str,
                       alpha: float) -> None:
    verts = [[(x[0], y_wall, z0), *zip(x, np.full_like(x, y_wall), height),
              (x[-1], y_wall, z0)]]
    poly = Poly3DCollection(verts, facecolors=facecolor, edgecolors="none",
                            alpha=alpha)
    ax.add_collection3d(poly)
    ax.plot(x, np.full_like(x, y_wall), height, color=edgecolor, linewidth=1.8)


def add_wall_profile_v(ax,
                       x_wall: float,
                       v: np.ndarray,
                       z0: float,
                       height: np.ndarray,
                       *,
                       facecolor: str,
                       edgecolor: str,
                       alpha: float) -> None:
    verts = [[(x_wall, v[0], z0), *zip(np.full_like(v, x_wall), v, height),
              (x_wall, v[-1], z0)]]
    poly = Poly3DCollection(verts, facecolors=facecolor, edgecolors="none",
                            alpha=alpha)
    ax.add_collection3d(poly)
    ax.plot(np.full_like(v, x_wall), v, height, color=edgecolor, linewidth=1.8)


def plot_marginal_view(
    input_path: Path,
    output_path: Path,
    *,
    method: str,
    cmap: str,
    nx_surface: int,
    nv_surface: int,
    elev: float,
    azim: float,
) -> None:
    configure_style()
    x, v, f, config = load_phase_space(input_path, method)
    x_s, v_s, f_s = downsample_2d(x, v, f, nx=nx_surface, nv=nv_surface)

    density_x = np.trapezoid(f, v, axis=1)
    velocity_marginal = np.trapezoid(f, x, axis=0)

    z0 = 0.0
    z_height = 0.82
    density_height = z0 + normalize(density_x, top=z_height)
    velocity_height = z0 + normalize(velocity_marginal, top=z_height)

    x_grid, v_grid = np.meshgrid(x_s, v_s, indexing="ij")
    face_values = f_s
    norm = mpl.colors.Normalize(
        vmin=float(np.nanpercentile(face_values, 1.0)),
        vmax=float(np.nanpercentile(face_values, 99.0)),
    )
    colormap = mpl.colormaps[cmap]
    colors = colormap(norm(face_values))

    fig = plt.figure(figsize=(6.2, 4.25))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(
        x_grid,
        v_grid,
        np.full_like(x_grid, z0),
        rstride=1,
        cstride=1,
        facecolors=colors,
        linewidth=0.0,
        antialiased=False,
        shade=False,
    )

    y_wall = float(v.max())
    x_wall = float(x.max())
    add_wall_profile_x(
        ax,
        x,
        y_wall,
        z0,
        density_height,
        facecolor="#9ad4b4",
        edgecolor="#d62728",
        alpha=0.72,
    )
    add_wall_profile_v(
        ax,
        x_wall,
        v,
        z0,
        velocity_height,
        facecolor="#7fb8e6",
        edgecolor="#1f4e8c",
        alpha=0.72,
    )

    ax.text(float(x.min()), y_wall, z_height * 1.08, r"$\int f\,dv$",
            color="#d62728", fontsize=11, ha="left", va="bottom")
    ax.text(x_wall, float(0.45 * v.max()), z_height * 1.02, r"$\int f\,dx$",
            color="#1f4e8c", fontsize=11, ha="left", va="bottom")
    ax.text(float(0.5 * (x.min() + x.max())), float(v.min()), z0,
            r"$f(x,v)$", color="#222222", fontsize=10, ha="center")

    ax.set_xlim(float(x.min()), float(x.max()))
    ax.set_ylim(float(v.min()), float(v.max()))
    ax.set_zlim(z0, z_height * 1.28)
    ax.set_xlabel(r"$x$", labelpad=6)
    ax.set_ylabel(r"$v$", labelpad=6)
    ax.set_zticks([])
    ax.set_xticks([0.0, np.pi, 2.0 * np.pi, 3.0 * np.pi, 4.0 * np.pi])
    ax.set_xticklabels([r"$0$", r"$\pi$", r"$2\pi$", r"$3\pi$", r"$4\pi$"])
    ax.view_init(elev=elev, azim=azim)
    ax.set_box_aspect((1.6, 1.0, 0.62))
    ax.grid(False)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.pane.set_facecolor((1.0, 1.0, 1.0, 0.0))
        axis.pane.set_edgecolor("#dddddd")

    scalar = mpl.cm.ScalarMappable(norm=norm, cmap=colormap)
    scalar.set_array([])
    colorbar_axis = fig.add_axes([0.12, 0.81, 0.28, 0.026])
    colorbar = fig.colorbar(scalar, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label(r"$f(x,v)$", labelpad=-28, x=1.08)
    colorbar.ax.tick_params(width=0.5, length=2.0, pad=1.0)

    time_label = config.get("tfinal")
    if time_label is not None:
        ax.text2D(0.52, 0.94, rf"$t={float(time_label):g}$",
                  transform=ax.transAxes, fontsize=12, fontweight="bold",
                  ha="center", va="center")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=360)
    if output_path.suffix.lower() != ".pdf":
        fig.savefig(output_path.with_suffix(".pdf"))
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--method",
        choices=("full_rk4", "pure_prediction", "rk4_galerkin"),
        default="rk4_galerkin",
    )
    parser.add_argument("--cmap", default="cividis")
    parser.add_argument("--nx-surface", type=int, default=128)
    parser.add_argument("--nv-surface", type=int, default=220)
    parser.add_argument("--elev", type=float, default=24.0)
    parser.add_argument("--azim", type=float, default=-55.0)
    args = parser.parse_args()
    plot_marginal_view(
        args.input,
        args.output,
        method=args.method,
        cmap=args.cmap,
        nx_surface=args.nx_surface,
        nv_surface=args.nv_surface,
        elev=args.elev,
        azim=args.azim,
    )


if __name__ == "__main__":
    main()
