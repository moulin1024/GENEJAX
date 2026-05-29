"""Plot GeneJAX diagnostic fields as R-Z filled cloud maps."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset


def _ensure_mpl_cache() -> None:
    cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
    (cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
    (cache_root / "xdg").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "run_dir",
        nargs="?",
        type=Path,
        default=Path("genejax_run"),
        help="GeneJAX run output directory containing part_*/ diagnostics.",
    )
    parser.add_argument("--mesh", type=Path, default=None, help="Defaults to mesh path in genejax_run_summary.json.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Defaults to <run_dir>/plots.")
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument(
        "--time-index",
        default="all",
        help="Time index to plot within each file, or 'all' / 'latest'. Default: all.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        default=("em_fields.nc", "mom_2d.nc"),
        help="Diagnostic files to scan in each part directory.",
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        default=None,
        help="Variable names to plot. Defaults to all plottable variables with dim_RZ.",
    )
    parser.add_argument("--cmap", default="RdBu_r")
    parser.add_argument(
        "--plot-kind",
        choices=("pcolormesh", "tripcolor", "tricontourf"),
        default="pcolormesh",
        help="Filled cloud plot style. pcolormesh reconstructs the Cartesian R-Z grid from x_ind/z_ind.",
    )
    parser.add_argument("--levels", type=int, default=64, help="Filled contour levels for --plot-kind tricontourf.")
    parser.add_argument(
        "--flip-z",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Invert the plotted Z axis. Enabled by default to match the preferred diagnostic orientation.",
    )
    parser.add_argument(
        "--point-size",
        type=float,
        default=4.0,
        help="Deprecated; retained for compatibility with older scatter plots.",
    )
    parser.add_argument("--dpi", type=int, default=160)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = Path(args.run_dir)
    if not run_dir.exists():
        raise SystemExit(f"run directory not found: {run_dir}")
    mesh_path = _resolve_mesh_path(args.mesh, run_dir)
    output_dir = Path(args.output_dir) if args.output_dir is not None else run_dir / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    r, z, cart_i, cart_j = _load_mesh_coordinates(mesh_path, phi_index=int(args.phi_index))
    part_dirs = sorted((path for path in run_dir.glob("part_*") if path.is_dir()), key=_part_sort_key)
    if not part_dirs:
        raise SystemExit(f"no part_* directories found under {run_dir}")

    _ensure_mpl_cache()
    import matplotlib.pyplot as plt

    manifest: dict[str, Any] = {
        "schema": "genejax.workflows.plot.v1",
        "run_dir": str(run_dir),
        "mesh": str(mesh_path),
        "output_dir": str(output_dir),
        "phi_index": int(args.phi_index),
        "plots": [],
    }
    requested = set(args.variables) if args.variables is not None else None
    for part_dir in part_dirs:
        for filename in args.files:
            nc_path = part_dir / filename
            if not nc_path.exists():
                continue
            with Dataset(nc_path) as ds:
                variables = [
                    (variable_name, variable)
                    for variable_name, variable in ds.variables.items()
                    if variable_name != "time"
                    and (requested is None or variable_name in requested)
                    and "dim_RZ" in variable.dimensions
                ]
                for time_index in _selected_time_indices(ds, args.time_index):
                    panels = []
                    for variable_name, variable in variables:
                        values = _variable_mesh_values(
                            variable,
                            phi_index=int(args.phi_index),
                            time_index=int(time_index),
                        )
                        if values.shape != r.shape:
                            raise SystemExit(
                                f"{nc_path}:{variable_name} gives mesh shape {values.shape}, expected {r.shape}"
                            )
                        time_value = _time_value(ds, int(time_index))
                        panels.append(
                            {
                                "name": variable_name,
                                "values": values,
                                "min": float(np.nanmin(values)),
                                "max": float(np.nanmax(values)),
                            }
                        )
                    for group in _chunks(panels, 2):
                        variable_label = "_".join(str(panel["name"]) for panel in group)
                        output = output_dir / (
                            f"{part_dir.name}_{nc_path.stem}_{variable_label}"
                            f"_t{int(time_index):04d}_phi{int(args.phi_index):03d}.png"
                        )
                        _plot_cloud_panels(
                            plt,
                            output,
                            r=r,
                            z=z,
                            cart_i=cart_i,
                            cart_j=cart_j,
                            panels=group,
                            title=f"{part_dir.name} {nc_path.stem} t={time_value:.6g} phi_index={int(args.phi_index)}",
                            cmap=str(args.cmap),
                            plot_kind=str(args.plot_kind),
                            levels=int(args.levels),
                            flip_z=bool(args.flip_z),
                            dpi=int(args.dpi),
                        )
                        manifest["plots"].append(
                            {
                                "path": str(output),
                                "part": part_dir.name,
                                "file": str(nc_path),
                                "variable": "+".join(str(panel["name"]) for panel in group),
                                "variables": [str(panel["name"]) for panel in group],
                                "time_index": int(time_index),
                                "time": float(time_value),
                                "phi_index": int(args.phi_index),
                                "plot_kind": str(args.plot_kind),
                                "z_axis_inverted": bool(args.flip_z),
                                "panels": [
                                    {
                                        "variable": str(panel["name"]),
                                        "min": float(panel["min"]),
                                        "max": float(panel["max"]),
                                    }
                                    for panel in group
                                ],
                            }
                        )
                        print(f"wrote {output}", flush=True)

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}", flush=True)
    if not manifest["plots"]:
        raise SystemExit("no plottable diagnostic variables found")
    return 0


def _resolve_mesh_path(mesh_arg: Path | None, run_dir: Path) -> Path:
    if mesh_arg is not None:
        path = Path(mesh_arg)
        if not path.exists():
            raise SystemExit(f"mesh file not found: {path}")
        return path
    summary_path = run_dir / "genejax_run_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        path = Path(str(summary.get("mesh", "")))
        if path.exists():
            return path
    default = run_dir.parent / "mesh.nc"
    if default.exists():
        return default
    raise SystemExit(f"mesh file not found. Pass --mesh or keep genejax_run_summary.json in {run_dir}.")


def _load_mesh_coordinates(mesh_path: Path, *, phi_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    with Dataset(mesh_path) as ds:
        group = ds["RZ_grid"]
        r = _read_mesh_coordinate(group["R"], phi_index=phi_index)
        z = _read_mesh_coordinate(group["Z"], phi_index=phi_index)
        cart_i = (
            _read_mesh_coordinate(group["x_ind"], phi_index=phi_index).astype(np.int64)
            if "x_ind" in group.variables
            else None
        )
        cart_j = (
            _read_mesh_coordinate(group["z_ind"], phi_index=phi_index).astype(np.int64)
            if "z_ind" in group.variables
            else None
        )
    return r, z, cart_i, cart_j


def _read_mesh_coordinate(variable, *, phi_index: int) -> np.ndarray:
    dims = variable.dimensions
    if dims == ("dim_RZ",):
        return np.asarray(variable[:], dtype=np.float64)
    if dims == ("dim_phi", "dim_RZ"):
        return np.asarray(variable[phi_index, :], dtype=np.float64)
    raise ValueError(f"unsupported mesh coordinate dimensions for {variable.name}: {dims}")


def _selected_time_indices(ds: Dataset, selection: str) -> tuple[int, ...]:
    if "dim_time" not in ds.dimensions:
        return (0,)
    n_time = len(ds.dimensions["dim_time"])
    if n_time == 0:
        return ()
    if selection == "all":
        return tuple(range(n_time))
    if selection == "latest":
        return (n_time - 1,)
    index = int(selection)
    if index < 0:
        index += n_time
    if index < 0 or index >= n_time:
        raise ValueError(f"time index {selection!r} out of range for n_time={n_time}")
    return (index,)


def _variable_mesh_values(variable, *, phi_index: int, time_index: int) -> np.ndarray:
    dims = variable.dimensions
    if dims == ("dim_time", "dim_phi", "dim_RZ"):
        return np.asarray(variable[time_index, phi_index, :], dtype=np.float64)
    if dims == ("dim_time", "dim_RZ"):
        return np.asarray(variable[time_index, :], dtype=np.float64)
    if dims == ("dim_phi", "dim_RZ"):
        return np.asarray(variable[phi_index, :], dtype=np.float64)
    if dims == ("dim_RZ",):
        return np.asarray(variable[:], dtype=np.float64)
    raise ValueError(f"unsupported plottable variable dimensions for {variable.name}: {dims}")


def _time_value(ds: Dataset, time_index: int) -> float:
    if "time" not in ds.variables:
        return float(time_index)
    values = np.asarray(ds["time"][:], dtype=np.float64)
    if values.size == 0:
        return float(time_index)
    return float(values[min(max(time_index, 0), values.size - 1)])


def _plot_cloud_panels(
    plt,
    path: Path,
    *,
    r: np.ndarray,
    z: np.ndarray,
    cart_i: np.ndarray | None,
    cart_j: np.ndarray | None,
    panels: list[dict[str, Any]],
    title: str,
    cmap: str,
    plot_kind: str,
    levels: int,
    flip_z: bool,
    dpi: int,
) -> None:
    if not panels:
        raise ValueError("cannot plot an empty panel group")
    fig_width = 7.2 * len(panels)
    fig, axes = plt.subplots(1, len(panels), figsize=(fig_width, 7.2), constrained_layout=True)
    axes_array = np.atleast_1d(axes)
    for ax, panel in zip(axes_array, panels, strict=True):
        image = _draw_cloud(
            ax,
            r=r,
            z=z,
            cart_i=cart_i,
            cart_j=cart_j,
            values=np.asarray(panel["values"], dtype=np.float64),
            title=str(panel["name"]),
            cmap=cmap,
            plot_kind=plot_kind,
            levels=levels,
            flip_z=flip_z,
        )
        fig.colorbar(image, ax=ax, shrink=0.86)
    fig.suptitle(title)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)


def _draw_cloud(
    ax,
    *,
    r: np.ndarray,
    z: np.ndarray,
    cart_i: np.ndarray | None,
    cart_j: np.ndarray | None,
    values: np.ndarray,
    title: str,
    cmap: str,
    plot_kind: str,
    levels: int,
    flip_z: bool,
):
    finite = np.isfinite(values)
    vmax = float(np.nanmax(np.abs(values[finite]))) if np.any(finite) else 1.0
    if vmax <= 0.0:
        vmax = 1.0
    if plot_kind == "pcolormesh":
        if cart_i is None or cart_j is None:
            raise ValueError("plot-kind pcolormesh requires RZ_grid/x_ind and RZ_grid/z_ind in mesh.nc")
        r_axis, z_axis, cloud = _cartesian_cloud(r, z, cart_i, cart_j, values, finite=finite)
        image = ax.pcolormesh(
            r_axis,
            z_axis,
            np.ma.masked_invalid(cloud),
            shading="nearest",
            cmap=cmap,
            vmin=-vmax,
            vmax=vmax,
        )
    elif plot_kind in {"tricontourf", "tripcolor"}:
        r_plot, z_plot, value_plot = _unique_finite_points(r, z, values, finite=finite)
        if r_plot.size < 3:
            raise ValueError(f"not enough finite points to make a cloud map for {title!r}")

        import matplotlib.tri as mtri

        triangulation = mtri.Triangulation(r_plot, z_plot)
        if plot_kind == "tricontourf":
            image = ax.tricontourf(
                triangulation,
                value_plot,
                levels=max(int(levels), 2),
                cmap=cmap,
                vmin=-vmax,
                vmax=vmax,
                extend="both",
            )
        else:
            image = ax.tripcolor(
                triangulation,
                value_plot,
                shading="gouraud",
                cmap=cmap,
                vmin=-vmax,
                vmax=vmax,
            )
    else:
        raise ValueError(f"unsupported plot kind: {plot_kind!r}")
    ax.set_title(title)
    ax.set_xlabel("R")
    ax.set_ylabel("Z")
    ax.set_aspect("equal", adjustable="box")
    if flip_z:
        ax.invert_yaxis()
    return image


def _cartesian_cloud(
    r: np.ndarray,
    z: np.ndarray,
    cart_i: np.ndarray,
    cart_j: np.ndarray,
    values: np.ndarray,
    *,
    finite: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    i_flat = np.asarray(cart_i[finite], dtype=np.int64).reshape(-1)
    j_flat = np.asarray(cart_j[finite], dtype=np.int64).reshape(-1)
    r_flat = np.asarray(r[finite], dtype=np.float64).reshape(-1)
    z_flat = np.asarray(z[finite], dtype=np.float64).reshape(-1)
    value_flat = np.asarray(values[finite], dtype=np.float64).reshape(-1)
    if value_flat.size == 0:
        raise ValueError("no finite values available for Cartesian cloud plot")

    i_axis = np.unique(i_flat)
    j_axis = np.unique(j_flat)
    i_lookup = {int(value): index for index, value in enumerate(i_axis)}
    j_lookup = {int(value): index for index, value in enumerate(j_axis)}

    r_axis = np.empty(i_axis.size, dtype=np.float64)
    z_axis = np.empty(j_axis.size, dtype=np.float64)
    for index, value in enumerate(i_axis):
        r_axis[index] = float(np.median(r_flat[i_flat == value]))
    for index, value in enumerate(j_axis):
        z_axis[index] = float(np.median(z_flat[j_flat == value]))

    sums = np.zeros((j_axis.size, i_axis.size), dtype=np.float64)
    counts = np.zeros((j_axis.size, i_axis.size), dtype=np.int64)
    for i_value, j_value, value in zip(i_flat, j_flat, value_flat, strict=True):
        row = j_lookup[int(j_value)]
        col = i_lookup[int(i_value)]
        sums[row, col] += float(value)
        counts[row, col] += 1

    cloud = np.full_like(sums, np.nan, dtype=np.float64)
    np.divide(sums, counts, out=cloud, where=counts > 0)
    return r_axis, z_axis, cloud


def _unique_finite_points(
    r: np.ndarray,
    z: np.ndarray,
    values: np.ndarray,
    *,
    finite: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r_flat = np.asarray(r[finite], dtype=np.float64).reshape(-1)
    z_flat = np.asarray(z[finite], dtype=np.float64).reshape(-1)
    value_flat = np.asarray(values[finite], dtype=np.float64).reshape(-1)
    points = np.column_stack((r_flat, z_flat))
    unique_points, inverse = np.unique(points, axis=0, return_inverse=True)
    if unique_points.shape[0] == points.shape[0]:
        return r_flat, z_flat, value_flat
    sums = np.zeros(unique_points.shape[0], dtype=np.float64)
    counts = np.zeros(unique_points.shape[0], dtype=np.int64)
    np.add.at(sums, inverse, value_flat)
    np.add.at(counts, inverse, 1)
    return unique_points[:, 0], unique_points[:, 1], sums / np.maximum(counts, 1)


def _chunks(items: list[dict[str, Any]], size: int) -> list[list[dict[str, Any]]]:
    return [items[index : index + size] for index in range(0, len(items), size)]


def _part_sort_key(path: Path) -> tuple[int, str]:
    name = path.name
    if name.startswith("part_"):
        try:
            return (int(name.removeprefix("part_")), name)
        except ValueError:
            pass
    return (10**9, name)


if __name__ == "__main__":
    raise SystemExit(main())
