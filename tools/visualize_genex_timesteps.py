#!/usr/bin/env python
"""Plot GENEX field diagnostics from part_*/em_fields.nc on one phi plane."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any


def _ensure_mpl_cache() -> None:
    cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
    (cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
    (cache_root / "xdg").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))


_ensure_mpl_cache()

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

from genejax.mesh.parallax_mapping import mesh_plane_from_netcdf
from genejax.workflows.context import build_static_context_from_ref


DEFAULT_VARIABLES = ("phi", "apar")
GENEX_FIELD_NAMES = {
    "phi": "es_pot",
    "apar": "A_par",
    "bpar": "B_par",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=Path("run_genex"))
    parser.add_argument("--params", type=Path, default=None)
    parser.add_argument("--mesh", type=Path, default=None)
    parser.add_argument("--equilibrium", type=Path, default=None)
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=10)
    parser.add_argument("--output-dir", type=Path, default=Path("data/audit_ref/reports/genex_timestep_imshow"))
    parser.add_argument(
        "--variables",
        nargs="+",
        default=DEFAULT_VARIABLES,
        help=(
            "Variables to plot. Field variables: phi, apar, bpar if present in em_fields.nc. "
            "Checkpoint variables: density_<species-name>, distribution_<species-name>."
        ),
    )
    parser.add_argument("--species", nargs="+", default=("ions", "electrons"))
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument("--dpi", type=int, default=150)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.run_dir
    params = args.params or run_dir / "params_in.txt"
    mesh = args.mesh or run_dir / "mesh.nc"
    equilibrium = args.equilibrium or run_dir / "TCV-X21.nc"
    _require_files(params, mesh, equilibrium)

    context = build_static_context_from_ref(
        params_path=params,
        mesh_path=mesh,
        equilibrium_path=equilibrium,
        spline_backend=args.spline_backend,
        rk4_substeps=args.rk4_substeps,
    )
    with Dataset(mesh) as ds:
        mesh_plane = mesh_plane_from_netcdf(ds, int(args.phi_index))

    frames = _collect_frames(run_dir, max_frames=int(args.max_frames))
    if not frames:
        raise FileNotFoundError(f"no GENEX field frames found under {run_dir}/part_*/em_fields.nc")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema": "genejax.tools.visualize_genex_timesteps.v1",
        "run_dir": str(run_dir),
        "params": str(params),
        "mesh": str(mesh),
        "equilibrium": str(equilibrium),
        "phi_index": int(args.phi_index),
        "variables": list(args.variables),
        "frames": [],
    }
    for frame_index, frame in enumerate(frames, start=1):
        arrays = _frame_arrays(
            frame,
            context=context,
            mesh_plane=mesh_plane,
            phi_index=int(args.phi_index),
            variables=tuple(args.variables),
            species_names=tuple(args.species),
        )
        output = args.output_dir / f"genex_step_{frame_index:04d}.png"
        _write_frame(
            output,
            arrays,
            title=f"GENEX, frame {frame_index}, t={frame.time:.6e}, phi plane {args.phi_index}",
            dpi=int(args.dpi),
        )
        manifest["frames"].append(
            {
                "frame": frame_index,
                "part": frame.part_name,
                "time_index": int(frame.time_index),
                "time": float(frame.time),
                "path": str(output),
            }
        )
        print(f"wrote {output}")

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}")
    return 0


class Frame:
    def __init__(self, *, part_dir: Path, time_index: int, time: float) -> None:
        self.part_dir = part_dir
        self.time_index = int(time_index)
        self.time = float(time)

    @property
    def part_name(self) -> str:
        return self.part_dir.name


def _collect_frames(run_dir: Path, *, max_frames: int) -> list[Frame]:
    frames: list[Frame] = []
    for part_dir in sorted(run_dir.glob("part_*"), key=_part_sort_key):
        fields_path = part_dir / "em_fields.nc"
        if not fields_path.exists():
            continue
        with Dataset(fields_path) as ds:
            times = np.asarray(ds["time"][:], dtype=np.float64)
            for time_index, time_value in enumerate(times):
                frames.append(Frame(part_dir=part_dir, time_index=time_index, time=float(time_value)))
                if len(frames) >= max_frames:
                    return frames
    return frames


def _frame_arrays(
    frame: Frame,
    *,
    context: Any,
    mesh_plane: Any,
    phi_index: int,
    variables: tuple[str, ...],
    species_names: tuple[str, ...],
) -> dict[str, np.ndarray]:
    arrays: dict[str, np.ndarray] = {}
    field_path = frame.part_dir / "em_fields.nc"
    checkpoint_path = frame.part_dir / "checkpoint_1.nc"
    with Dataset(field_path) as fields:
        checkpoint = Dataset(checkpoint_path) if checkpoint_path.exists() else None
        try:
            for name in variables:
                arrays[name] = _variable_plane(
                    name,
                    fields=fields,
                    checkpoint=checkpoint,
                    context=context,
                    mesh_plane=mesh_plane,
                    phi_index=phi_index,
                    time_index=frame.time_index,
                    species_names=species_names,
                )
        finally:
            if checkpoint is not None:
                checkpoint.close()
    return arrays


def _variable_plane(
    name: str,
    *,
    fields: Dataset,
    checkpoint: Dataset | None,
    context: Any,
    mesh_plane: Any,
    phi_index: int,
    time_index: int,
    species_names: tuple[str, ...],
) -> np.ndarray:
    if name in GENEX_FIELD_NAMES:
        variable_name = GENEX_FIELD_NAMES[name]
        if variable_name not in fields.variables:
            if name == "bpar":
                template = np.asarray(fields["es_pot"][time_index, phi_index, :], dtype=np.float64)
                return _mesh_values_to_grid(mesh_plane, np.zeros_like(template))
            raise KeyError(f"{variable_name!r} is not present in {fields.filepath()}")
        values = np.asarray(fields[variable_name][time_index, phi_index, :], dtype=np.float64)
        return _mesh_values_to_grid(mesh_plane, values)
    if name.startswith("density_"):
        _require_checkpoint_variable(checkpoint, name)
        species_index = _species_index(name.removeprefix("density_"), species_names)
        f_plane = _checkpoint_distribution(checkpoint, species_index=species_index, phi_index=phi_index)
        return _mesh_values_to_grid(mesh_plane, _density_moment(context, f_plane))
    if name.startswith("distribution_"):
        _require_checkpoint_variable(checkpoint, name)
        species_index = _species_index(name.removeprefix("distribution_"), species_names)
        f_plane = _checkpoint_distribution(checkpoint, species_index=species_index, phi_index=phi_index)
        mid_mu = f_plane.shape[1] // 2
        mid_vp = f_plane.shape[2] // 2
        return _mesh_values_to_grid(mesh_plane, f_plane[:, mid_mu, mid_vp])
    raise ValueError(f"unknown variable {name!r}")


def _checkpoint_distribution(checkpoint: Dataset, *, species_index: int, phi_index: int) -> np.ndarray:
    # GENEX layout: (time, species, mu, vp, phi, mesh)
    values = np.asarray(checkpoint["dist_func"][0, species_index, :, :, phi_index, :], dtype=np.float64)
    return np.moveaxis(values, (0, 1, 2), (1, 2, 0))


def _density_moment(context: Any, f_plane_mesh_mu_vp: np.ndarray) -> np.ndarray:
    weights_mu_vp = np.outer(
        np.asarray(context.velocity.mu_weights, dtype=np.float64),
        np.asarray(context.velocity.vp_weights, dtype=np.float64),
    )
    return np.pi * np.einsum("muv,uv->m", np.asarray(f_plane_mesh_mu_vp, dtype=np.float64), weights_mu_vp)


def _write_frame(path: Path, arrays: dict[str, np.ndarray], *, title: str, dpi: int) -> None:
    ncols = min(3, len(arrays))
    nrows = int(np.ceil(len(arrays) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.8 * ncols, 4.1 * nrows),
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle(title)
    for ax in axes.flat[len(arrays) :]:
        ax.axis("off")
    for ax, (name, values) in zip(axes.flat, arrays.items(), strict=False):
        image = _imshow(ax, values, title=name)
        fig.colorbar(image, ax=ax, shrink=0.82)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)


def _imshow(ax: Any, values: np.ndarray, *, title: str) -> Any:
    values = values[:, ::-1]
    finite = np.isfinite(values)
    if np.any(finite):
        vmax = float(np.nanmax(np.abs(values[finite])))
        if vmax == 0.0:
            vmax = 1.0
        vmin = -vmax
    else:
        vmin = -1.0
        vmax = 1.0
    image = ax.imshow(values.T, origin="lower", cmap="RdBu_r", vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_title(title)
    ax.set_xlabel("R grid index")
    ax.set_ylabel("Z grid index")
    return image


def _mesh_values_to_grid(mesh_plane: Any, values: np.ndarray) -> np.ndarray:
    i = np.asarray(mesh_plane.x_ind, dtype=np.int64) - 1
    j = np.asarray(mesh_plane.z_ind, dtype=np.int64) - 1
    grid = np.full((int(i.max()) + 1, int(j.max()) + 1), np.nan, dtype=np.float64)
    grid[i, j] = np.asarray(values, dtype=np.float64)
    return grid


def _species_index(species_name: str, species_names: tuple[str, ...]) -> int:
    try:
        return species_names.index(species_name)
    except ValueError as exc:
        raise ValueError(f"unknown species {species_name!r}; available: {', '.join(species_names)}") from exc


def _require_checkpoint_variable(checkpoint: Dataset | None, name: str) -> None:
    if checkpoint is None:
        raise FileNotFoundError(f"{name!r} requires checkpoint_1.nc next to em_fields.nc")
    if "dist_func" not in checkpoint.variables:
        raise KeyError(f"dist_func is not present in {checkpoint.filepath()}")


def _part_sort_key(path: Path) -> tuple[int, str]:
    match = re.fullmatch(r"part_(\d+)", path.name)
    return (int(match.group(1)) if match else 10**9, path.name)


def _require_files(*paths: Path) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing required file(s): " + ", ".join(str(path) for path in missing))


if __name__ == "__main__":
    raise SystemExit(main())
