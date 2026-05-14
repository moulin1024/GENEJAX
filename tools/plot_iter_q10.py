#!/usr/bin/env python3
"""Plot the ITER_q10 NetCDF magnetic geometry."""

from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import netCDF4
import numpy as np

_cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
(_cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

import matplotlib.pyplot as plt


def read_iter_q10(path: Path) -> dict[str, np.ndarray | dict]:
    with netCDF4.Dataset(path, "r") as ds:
        geom = ds.groups["Magnetic_geometry"]
        r = np.asarray(geom.variables["R"][:], dtype=float)
        z = np.asarray(geom.variables["Z"][:], dtype=float)
        psi = np.asarray(geom.variables["psi"][:], dtype=float)
        attrs = {name: geom.getncattr(name) for name in geom.ncattrs()}

        polygons = {}
        for name in ("divertor_polygon", "exclusion_polygon"):
            if name not in ds.groups:
                continue
            group = ds.groups[name]
            polygons[name] = np.column_stack((
                np.asarray(group.variables["R_points"][:], dtype=float),
                np.asarray(group.variables["Z_points"][:], dtype=float),
            ))

        psi_limits = {}
        if "Psi_limits" in ds.groups:
            group = ds.groups["Psi_limits"]
            psi_limits = {name: group.getncattr(name) for name in group.ncattrs()}

        grid_limits = {}
        if "Grid_limits" in ds.groups:
            group = ds.groups["Grid_limits"]
            grid_limits = {name: group.getncattr(name) for name in group.ncattrs()}

    return {
        "r": r,
        "z": z,
        "psi": psi,
        "attrs": attrs,
        "polygons": polygons,
        "psi_limits": psi_limits,
        "grid_limits": grid_limits,
    }


def plot_iter_q10(
    path: Path,
    output: Path,
    *,
    levels: int,
    contour_values: list[float] | None,
    cmap: str,
) -> None:
    data = read_iter_q10(path)
    r = np.asarray(data["r"], dtype=float)
    z = np.asarray(data["z"], dtype=float)
    psi = np.asarray(data["psi"], dtype=float)
    attrs = data["attrs"]
    psi_limits = data["psi_limits"]
    grid_limits = data["grid_limits"]

    fig, ax = plt.subplots(figsize=(8.5, 9.0), dpi=220, constrained_layout=True)
    mesh = ax.pcolormesh(r, z, psi, shading="auto", cmap=cmap)
    fig.colorbar(mesh, ax=ax, label="psi [Wb]")

    contour_levels = levels
    ax.contour(r, z, psi, levels=contour_levels, colors="black", linewidths=0.25, alpha=0.35)
    if contour_values:
        selected = ax.contour(
            r,
            z,
            psi,
            levels=sorted(contour_values),
            colors=("#e41a1c", "#377eb8", "#4daf4a", "#984ea3"),
            linewidths=1.5,
        )
        ax.clabel(selected, inline=True, fontsize=7, fmt="%.3g")
    if "psi_seperatrix" in psi_limits:
        ax.contour(
            r,
            z,
            psi,
            levels=[float(psi_limits["psi_seperatrix"])],
            colors="#d62728",
            linewidths=1.1,
        )

    for name, points in data["polygons"].items():
        points = np.asarray(points, dtype=float)
        closed = np.vstack((points, points[0]))
        color = "#ff7f0e" if name == "divertor_polygon" else "#9467bd"
        ax.plot(closed[:, 0], closed[:, 1], color=color, lw=1.2, label=name)

    if "magnetic_axis_R" in attrs and "magnetic_axis_Z" in attrs:
        ax.scatter(
            [float(attrs["magnetic_axis_R"])],
            [float(attrs["magnetic_axis_Z"])],
            marker="x",
            s=40,
            color="white",
            linewidths=1.4,
            label="magnetic axis",
            zorder=5,
        )
    ax.set_title(path.name)
    ax.set_xlabel("R [normalised]")
    ax.set_ylabel("Z [normalised]")
    if "grid_rmin" in grid_limits and "grid_rmax" in grid_limits:
        ax.set_xlim(float(grid_limits["grid_rmin"]), float(grid_limits["grid_rmax"]))
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, lw=0.25, alpha=0.35)
    ax.legend(loc="upper right", fontsize=7)
    fig.savefig(output)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/iter/ITER_q10.nc"))
    parser.add_argument("--output", type=Path, default=Path("ITER_q10_plot.png"))
    parser.add_argument("--levels", type=int, default=40, help="Number of psi contour levels.")
    parser.add_argument(
        "--contour-values",
        type=float,
        nargs="+",
        help="Specific psi contour values to highlight, for example two values: --contour-values 20 40.",
    )
    parser.add_argument("--cmap", default="viridis")
    args = parser.parse_args()

    plot_iter_q10(
        args.input,
        args.output,
        levels=args.levels,
        contour_values=args.contour_values,
        cmap=args.cmap,
    )
    print(args.output)


if __name__ == "__main__":
    main()
