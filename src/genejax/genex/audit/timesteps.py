#!/usr/bin/env python
"""Plot GENEX and GeneJAX timestep fields side by side with error maps."""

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

ROOT = Path(__file__).resolve().parents[4]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
from netCDF4 import Dataset

from genejax.mesh.parallax_mapping import mesh_plane_from_netcdf
from genejax.workflows.context import build_static_context_from_ref
from genejax.workflows.runtime_pipeline import initialize_simulation, rk4_step
from genejax.io.state import SimulationState, StaticContext


DEFAULT_VARIABLES = ("phi", "apar")
GENEX_FIELD_NAMES = {
    "phi": "es_pot",
    "apar": "A_par",
    "bpar": "B_par",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--genex-run-dir", type=Path, default=Path("run_genex"))
    parser.add_argument("--params", type=Path, default=None)
    parser.add_argument("--mesh", type=Path, default=None)
    parser.add_argument("--equilibrium", type=Path, default=None)
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=11)
    parser.add_argument("--output-dir", type=Path, default=Path("data/audit_ref/reports/genex_genejax_compare"))
    parser.add_argument(
        "--variables",
        nargs="+",
        default=DEFAULT_VARIABLES,
        help=(
            "Variables to compare. Field variables: phi, apar, bpar if present in GENEX em_fields.nc. "
            "Checkpoint variables: density_<species-name>, distribution_<species-name>."
        ),
    )
    parser.add_argument("--species", nargs="+", default=("ions", "electrons"))
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument(
        "--initial-perturbation",
        choices=("params", "none", "deterministic_noise"),
        default="params",
        help="'params' keeps the GENEX params file semantics; other values override GeneJAX initialization.",
    )
    parser.add_argument("--dpi", type=int, default=150)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run_dir = args.genex_run_dir
    params = args.params or run_dir / "params_in.txt"
    mesh = args.mesh or run_dir / "mesh.nc"
    equilibrium = args.equilibrium or run_dir / "TCV-X21.nc"
    _require_files(params, mesh, equilibrium)

    genex_context = build_static_context_from_ref(
        params_path=params,
        mesh_path=mesh,
        equilibrium_path=equilibrium,
        spline_backend=args.spline_backend,
        rk4_substeps=args.rk4_substeps,
    )
    with Dataset(mesh) as ds:
        mesh_plane = mesh_plane_from_netcdf(ds, int(args.phi_index))

    initial_perturbation_override = None if args.initial_perturbation == "params" else args.initial_perturbation
    genejax_context, genejax_state = initialize_simulation(
        params_path=params,
        mesh_path=mesh,
        equilibrium_path=equilibrium,
        spline_backend=args.spline_backend,
        rk4_substeps=args.rk4_substeps,
        initial_perturbation_override=initial_perturbation_override,
    )
    if int(args.phi_index) >= int(genejax_context.run.mesh.n_points_phi):
        raise ValueError(f"--phi-index out of range: {args.phi_index}")

    frames = _collect_genex_frames(run_dir, max_frames=int(args.max_frames))
    if not frames:
        raise FileNotFoundError(f"no GENEX field frames found under {run_dir}/part_*/em_fields.nc")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema": "genejax.genex.audit.timesteps.v1",
        "genex_run_dir": str(run_dir),
        "params": str(params),
        "mesh": str(mesh),
        "equilibrium": str(equilibrium),
        "phi_index": int(args.phi_index),
        "variables": list(args.variables),
        "frames": [],
    }

    for frame_index, frame in enumerate(frames):
        if frame_index > 0:
            genejax_state, diagnostics = rk4_step(genejax_state, genejax_context)
        else:
            diagnostics = {}

        genex_arrays = _genex_frame_arrays(
            frame,
            context=genex_context,
            mesh_plane=mesh_plane,
            phi_index=int(args.phi_index),
            variables=tuple(args.variables),
            species_names=tuple(args.species),
        )
        genejax_arrays = {
            name: _genejax_variable_plane(genejax_context, genejax_state, name, phi_index=int(args.phi_index))
            for name in args.variables
        }
        metrics = _comparison_metrics(genex_arrays, genejax_arrays)
        output = args.output_dir / f"compare_step_{frame_index:04d}.png"
        _write_comparison_frame(
            output,
            genex_arrays=genex_arrays,
            genejax_arrays=genejax_arrays,
            metrics=metrics,
            title=(
                f"GENEX vs GeneJAX, frame {frame_index}, "
                f"GENEX t={frame.time:.6e}, GeneJAX t={genejax_state.time:.6e}, phi plane {args.phi_index}"
            ),
            dpi=int(args.dpi),
        )
        manifest["frames"].append(
            {
                "frame": int(frame_index),
                "genex_part": frame.part_name,
                "genex_time_index": int(frame.time_index),
                "genex_time": float(frame.time),
                "genejax_step": int(genejax_state.step_index),
                "genejax_time": float(genejax_state.time),
                "path": str(output),
                "metrics": _json_value(metrics),
                "genejax_diagnostics": _json_value(diagnostics),
            }
        )
        print(f"wrote {output}")

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}")
    return 0


class GenexFrame:
    def __init__(self, *, part_dir: Path, time_index: int, time: float) -> None:
        self.part_dir = part_dir
        self.time_index = int(time_index)
        self.time = float(time)

    @property
    def part_name(self) -> str:
        return self.part_dir.name


def _collect_genex_frames(run_dir: Path, *, max_frames: int) -> list[GenexFrame]:
    frames: list[GenexFrame] = []
    for part_dir in sorted(run_dir.glob("part_*"), key=_part_sort_key):
        fields_path = part_dir / "em_fields.nc"
        if not fields_path.exists():
            continue
        with Dataset(fields_path) as ds:
            times = np.asarray(ds["time"][:], dtype=np.float64)
            for time_index, time_value in enumerate(times):
                frames.append(GenexFrame(part_dir=part_dir, time_index=time_index, time=float(time_value)))
                if len(frames) >= max_frames:
                    return frames
    return frames


def _genex_frame_arrays(
    frame: GenexFrame,
    *,
    context: StaticContext,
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
                arrays[name] = _genex_variable_plane(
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


def _genex_variable_plane(
    name: str,
    *,
    fields: Dataset,
    checkpoint: Dataset | None,
    context: StaticContext,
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
        checkpoint_values = _genex_checkpoint_distribution(
            checkpoint,
            name=name,
            species_index=_species_index(name.removeprefix("density_"), species_names),
            phi_index=phi_index,
            time_index=time_index,
        )
        return _mesh_values_to_grid(mesh_plane, _density_moment_mesh_mu_vp(context, checkpoint_values))
    if name.startswith("distribution_"):
        checkpoint_values = _genex_checkpoint_distribution(
            checkpoint,
            name=name,
            species_index=_species_index(name.removeprefix("distribution_"), species_names),
            phi_index=phi_index,
            time_index=time_index,
        )
        mid_mu = checkpoint_values.shape[1] // 2
        mid_vp = checkpoint_values.shape[2] // 2
        return _mesh_values_to_grid(mesh_plane, checkpoint_values[:, mid_mu, mid_vp])
    raise ValueError(f"unknown variable {name!r}")


def _genex_checkpoint_distribution(
    checkpoint: Dataset | None,
    *,
    name: str,
    species_index: int,
    phi_index: int,
    time_index: int,
) -> np.ndarray:
    if checkpoint is None:
        raise FileNotFoundError(f"{name!r} requires checkpoint_1.nc next to em_fields.nc")
    if "dist_func" not in checkpoint.variables:
        raise KeyError(f"dist_func is not present in {checkpoint.filepath()}")
    checkpoint_time = 0 if checkpoint["dist_func"].shape[0] == 1 else time_index
    if checkpoint_time >= checkpoint["dist_func"].shape[0]:
        raise IndexError(f"{checkpoint.filepath()} has no checkpoint time index {time_index}")
    # GENEX layout: (time, species, mu, vp, phi, mesh)
    values = np.asarray(
        checkpoint["dist_func"][checkpoint_time, species_index, :, :, phi_index, :],
        dtype=np.float64,
    )
    return np.moveaxis(values, (0, 1, 2), (1, 2, 0))


def _genejax_variable_plane(
    context: StaticContext,
    state: SimulationState,
    name: str,
    *,
    phi_index: int,
) -> np.ndarray:
    if name in {"phi", "apar", "bpar"}:
        values = np.asarray(getattr(state.fields, name), dtype=np.float64)[phi_index]
        return _mesh_values_to_grid(context.equilibrium.mesh_plane, values)
    if name == "charge_density":
        values = np.zeros_like(np.asarray(state.fields.phi[phi_index], dtype=np.float64))
        for species_config, species_state in zip(context.run.species, state.species, strict=True):
            values += float(species_config.charge) * _density_moment_mesh_vp_mu(
                context,
                np.asarray(species_state.distribution, dtype=np.float64)[phi_index],
            )
        return _mesh_values_to_grid(context.equilibrium.mesh_plane, values)
    if name.startswith("density_"):
        species_state = _genejax_species_state(state, name.removeprefix("density_"))
        values = _density_moment_mesh_vp_mu(
            context,
            np.asarray(species_state.distribution, dtype=np.float64)[phi_index],
        )
        return _mesh_values_to_grid(context.equilibrium.mesh_plane, values)
    if name.startswith("distribution_"):
        species_state = _genejax_species_state(state, name.removeprefix("distribution_"))
        values = np.asarray(species_state.distribution, dtype=np.float64)[phi_index]
        mid_vp = values.shape[1] // 2
        mid_mu = values.shape[2] // 2
        return _mesh_values_to_grid(context.equilibrium.mesh_plane, values[:, mid_vp, mid_mu])
    raise ValueError(f"unknown variable {name!r}")


def _write_comparison_frame(
    path: Path,
    *,
    genex_arrays: dict[str, np.ndarray],
    genejax_arrays: dict[str, np.ndarray],
    metrics: dict[str, dict[str, float]],
    title: str,
    dpi: int,
) -> None:
    variables = list(genex_arrays)
    fig, axes = plt.subplots(
        len(variables),
        3,
        figsize=(13.8, 3.9 * len(variables)),
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle(title)
    for row, name in enumerate(variables):
        genex = genex_arrays[name]
        genejax = genejax_arrays[name]
        error = genejax - genex
        main_vlim = _symmetric_vlim(np.stack([genex, genejax]))
        error_vlim = _symmetric_vlim(error)
        panels = (
            ("GENEX", genex, main_vlim),
            ("GeneJAX", genejax, main_vlim),
            (f"GeneJAX - GENEX\nmax={metrics[name]['max_abs']:.3e}", error, error_vlim),
        )
        for col, (panel_title, values, vlim) in enumerate(panels):
            image = _imshow(axes[row, col], values, title=f"{name}: {panel_title}", vlim=vlim)
            fig.colorbar(image, ax=axes[row, col], shrink=0.82)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=int(dpi))
    plt.close(fig)


def _imshow(ax: Any, values: np.ndarray, *, title: str, vlim: float) -> Any:
    values = values[:, ::-1]
    image = ax.imshow(
        values.T,
        origin="lower",
        cmap="RdBu_r",
        vmin=-float(vlim),
        vmax=float(vlim),
        interpolation="nearest",
    )
    ax.set_title(title)
    ax.set_xlabel("R grid index")
    ax.set_ylabel("Z grid index")
    return image


def _comparison_metrics(
    genex_arrays: dict[str, np.ndarray],
    genejax_arrays: dict[str, np.ndarray],
) -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for name, genex in genex_arrays.items():
        genejax = genejax_arrays[name]
        finite = np.isfinite(genex) & np.isfinite(genejax)
        if not np.any(finite):
            result[name] = {"max_abs": float("nan"), "rms": float("nan"), "rel_l2": float("nan")}
            continue
        diff = genejax[finite] - genex[finite]
        denom = float(np.linalg.norm(genex[finite]))
        result[name] = {
            "max_abs": float(np.max(np.abs(diff))),
            "rms": float(np.sqrt(np.mean(diff * diff))),
            "rel_l2": float(np.linalg.norm(diff) / denom) if denom > 0.0 else float("inf"),
        }
    return result


def _symmetric_vlim(values: np.ndarray) -> float:
    finite = np.isfinite(values)
    if not np.any(finite):
        return 1.0
    vmax = float(np.nanmax(np.abs(values[finite])))
    return vmax if vmax > 0.0 else 1.0


def _mesh_values_to_grid(mesh_plane: Any, values: np.ndarray) -> np.ndarray:
    i = np.asarray(mesh_plane.x_ind, dtype=np.int64) - 1
    j = np.asarray(mesh_plane.z_ind, dtype=np.int64) - 1
    grid = np.full((int(i.max()) + 1, int(j.max()) + 1), np.nan, dtype=np.float64)
    grid[i, j] = np.asarray(values, dtype=np.float64)
    return grid


def _density_moment_mesh_vp_mu(context: StaticContext, f_plane: np.ndarray) -> np.ndarray:
    weights = np.outer(
        np.asarray(context.velocity.vp_weights, dtype=np.float64),
        np.asarray(context.velocity.mu_weights, dtype=np.float64),
    )
    return np.pi * np.einsum("mvu,vu->m", np.asarray(f_plane, dtype=np.float64), weights)


def _density_moment_mesh_mu_vp(context: StaticContext, f_plane: np.ndarray) -> np.ndarray:
    weights = np.outer(
        np.asarray(context.velocity.mu_weights, dtype=np.float64),
        np.asarray(context.velocity.vp_weights, dtype=np.float64),
    )
    return np.pi * np.einsum("muv,uv->m", np.asarray(f_plane, dtype=np.float64), weights)


def _genejax_species_state(state: SimulationState, name: str):
    for item in state.species:
        if item.name == name:
            return item
    available = ", ".join(item.name for item in state.species)
    raise ValueError(f"unknown species {name!r}; available species: {available}")


def _species_index(species_name: str, species_names: tuple[str, ...]) -> int:
    try:
        return species_names.index(species_name)
    except ValueError as exc:
        raise ValueError(f"unknown species {species_name!r}; available: {', '.join(species_names)}") from exc


def _part_sort_key(path: Path) -> tuple[int, str]:
    match = re.fullmatch(r"part_(\d+)", path.name)
    return (int(match.group(1)) if match else 10**9, path.name)


def _require_files(*paths: Path) -> None:
    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError("missing required file(s): " + ", ".join(str(path) for path in missing))


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if hasattr(value, "shape"):
        arr = np.asarray(value)
        if arr.shape == ():
            return arr.item()
        return arr.tolist()
    return value


if __name__ == "__main__":
    raise SystemExit(main())
