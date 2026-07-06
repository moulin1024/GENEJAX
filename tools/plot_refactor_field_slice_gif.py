#!/usr/bin/env python3
"""Animate one toroidal slice of refactor field outputs as a GIF."""

# ruff: noqa: E402,I001

from __future__ import annotations

import argparse
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path


def _ensure_mpl_cache() -> None:
    cache_root = Path(os.environ.get("GENEJAX_MPL_CACHE", tempfile.gettempdir())) / "genejax_mpl_cache"
    (cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
    (cache_root / "xdg").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))


_ensure_mpl_cache()

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from netCDF4 import Dataset


FIELD_VARIABLES = {
    "phi": "es_pot",
    "apar": "A_par",
    "bpar": "B_par",
    "epar": "E_par",
}


@dataclass(frozen=True)
class FieldFrame:
    step: int
    time: float
    fields: dict[str, np.ndarray]


@dataclass(frozen=True)
class MeshPlane:
    i: np.ndarray
    j: np.ndarray
    r: np.ndarray
    z: np.ndarray
    shape: tuple[int, int]
    extent: tuple[float, float, float, float]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Refactor output directory containing part_*/em_fields.nc.")
    parser.add_argument("--mesh", type=Path, required=True, help="mesh.nc used for the run.")
    parser.add_argument("--output", type=Path, default=None, help="Defaults to <run_dir>/field_slice_phiNNN.gif.")
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--variables", nargs="+", default=("phi", "apar", "bpar"), choices=tuple(FIELD_VARIABLES))
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--dpi", type=int, default=120)
    parser.add_argument("--title", default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output = args.output or args.run_dir / f"field_slice_phi{int(args.phi_index):03d}.gif"
    frames = collect_field_frames(
        args.run_dir,
        variables=tuple(args.variables),
        phi_index=int(args.phi_index),
        max_frames=args.max_frames,
    )
    if not frames:
        raise FileNotFoundError(f"no field frames found under {args.run_dir}/part_*/em_fields.nc")
    mesh = read_mesh_plane(args.mesh, phi_index=int(args.phi_index))
    write_field_gif(
        output,
        mesh=mesh,
        frames=frames,
        variables=tuple(args.variables),
        fps=float(args.fps),
        dpi=int(args.dpi),
        title=args.title or f"Field slice phi_index={int(args.phi_index)}",
    )
    print(f"[plot] wrote {output} frames={len(frames)} variables={','.join(args.variables)}", flush=True)
    return 0


def collect_field_frames(
    run_dir: Path,
    *,
    variables: tuple[str, ...],
    phi_index: int,
    max_frames: int | None = None,
) -> list[FieldFrame]:
    frames: list[FieldFrame] = []
    for part in sorted(Path(run_dir).glob("part_*"), key=_part_sort_key):
        fields_path = part / "em_fields.nc"
        if not fields_path.exists():
            continue
        step = _part_step(part)
        with Dataset(fields_path) as ds:
            _validate_phi_index(ds, phi_index, fields_path)
            missing = [FIELD_VARIABLES[name] for name in variables if FIELD_VARIABLES[name] not in ds.variables]
            if missing:
                raise KeyError(f"{fields_path} is missing field variable(s): {', '.join(missing)}")
            times = np.asarray(ds["time"][:], dtype=np.float64) if "time" in ds.variables else np.arange(ds.dimensions["dim_time"].size)
            for time_index in range(int(ds.dimensions["dim_time"].size)):
                frame_fields = {
                    name: np.asarray(ds[FIELD_VARIABLES[name]][time_index, phi_index, :], dtype=np.float64)
                    for name in variables
                }
                frames.append(FieldFrame(step=step, time=float(times[time_index]), fields=frame_fields))
                if max_frames is not None and len(frames) >= int(max_frames):
                    return frames
    return frames


def read_mesh_plane(mesh_path: Path, *, phi_index: int) -> MeshPlane:
    with Dataset(mesh_path) as ds:
        rz = ds["RZ_grid"]
        n_phi = int(ds.dimensions["dim_phi"].size)
        if phi_index < 0 or phi_index >= n_phi:
            raise IndexError(f"--phi-index={phi_index} out of range for {mesh_path}; n_phi={n_phi}")
        i = _read_phi_or_axisymmetric(rz["x_ind"], phi_index).astype(np.int64) - 1
        j = _read_phi_or_axisymmetric(rz["z_ind"], phi_index).astype(np.int64) - 1
        r = _read_phi_or_axisymmetric(rz["R"], phi_index).astype(np.float64)
        z = _read_phi_or_axisymmetric(rz["Z"], phi_index).astype(np.float64)
    shape = (int(i.max()) + 1, int(j.max()) + 1)
    return MeshPlane(
        i=i,
        j=j,
        r=r,
        z=z,
        shape=shape,
        extent=(float(np.nanmin(r)), float(np.nanmax(r)), float(np.nanmin(z)), float(np.nanmax(z))),
    )


def write_field_gif(
    path: Path,
    *,
    mesh: MeshPlane,
    frames: list[FieldFrame],
    variables: tuple[str, ...],
    fps: float,
    dpi: int,
    title: str,
) -> None:
    grids = {
        name: [mesh_values_to_grid(mesh, frame.fields[name]) for frame in frames]
        for name in variables
    }
    limits = {name: _symmetric_limit(np.stack(grids[name], axis=0)) for name in variables}

    fig, axes = plt.subplots(1, len(variables), figsize=(4.4 * len(variables), 4.2), squeeze=False, constrained_layout=True)
    axes_1d = axes[0]
    images = []
    for ax, name in zip(axes_1d, variables, strict=True):
        image = ax.imshow(
            grids[name][0].T,
            origin="lower",
            extent=mesh.extent,
            cmap="RdBu_r",
            vmin=-limits[name],
            vmax=limits[name],
            interpolation="nearest",
            aspect="equal",
        )
        ax.set_title(name)
        ax.set_xlabel("R")
        ax.set_ylabel("Z")
        fig.colorbar(image, ax=ax, shrink=0.82)
        images.append(image)

    suptitle = fig.suptitle("")

    def update(frame_index: int):
        frame = frames[frame_index]
        suptitle.set_text(f"{title} | step={frame.step} t={frame.time:.12g}")
        for image, name in zip(images, variables, strict=True):
            image.set_data(grids[name][frame_index].T)
        return (*images, suptitle)

    animation = FuncAnimation(fig, update, frames=len(frames), blit=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    animation.save(path, writer=PillowWriter(fps=float(fps)), dpi=int(dpi))
    plt.close(fig)


def mesh_values_to_grid(mesh: MeshPlane, values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.shape != mesh.i.shape:
        raise ValueError(f"field size {values.shape} does not match mesh size {mesh.i.shape}")
    grid = np.full(mesh.shape, np.nan, dtype=np.float64)
    grid[mesh.i, mesh.j] = values
    return grid


def _read_phi_or_axisymmetric(variable, phi_index: int) -> np.ndarray:
    values = np.asarray(variable[:])
    if values.ndim == 1:
        return values
    return values[int(phi_index)]


def _validate_phi_index(ds: Dataset, phi_index: int, path: Path) -> None:
    n_phi = int(ds.dimensions["dim_phi"].size)
    if phi_index < 0 or phi_index >= n_phi:
        raise IndexError(f"--phi-index={phi_index} out of range for {path}; n_phi={n_phi}")


def _symmetric_limit(values: np.ndarray) -> float:
    finite = np.isfinite(values)
    if not np.any(finite):
        return 1.0
    limit = float(np.nanmax(np.abs(values[finite])))
    return limit if limit > 0.0 else 1.0


def _part_step(path: Path) -> int:
    match = re.fullmatch(r"part_(\d+)", path.name)
    if not match:
        return 0
    return max(0, int(match.group(1)) - 1)


def _part_sort_key(path: Path) -> tuple[int, str]:
    match = re.fullmatch(r"part_(\d+)", path.name)
    return (int(match.group(1)) if match else 10**9, path.name)


if __name__ == "__main__":
    raise SystemExit(main())
