#!/usr/bin/env python
"""Run the default audit setup for several timesteps and plot one phi plane."""

from __future__ import annotations

import argparse
import json
import os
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

from genejax.workflows.runtime_pipeline import initialize_simulation, rk4_step
from genejax.io.state import SimulationState, StaticContext


DEFAULT_VARIABLES = ("phi", "apar", "bpar", "density_ions", "density_electrons", "charge_density")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--params", type=Path, default=Path("data/audit_ref/default/params_in.txt"))
    parser.add_argument("--mesh", type=Path, default=Path("data/audit_ref/default/mesh.nc"))
    parser.add_argument("--equilibrium", type=Path, default=Path("data/audit_ref/default/TCV-X21.nc"))
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--phi-index", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=Path("data/audit_ref/reports/timestep_imshow"))
    parser.add_argument("--spline-backend", choices=("scipy", "parallax-numpy"), default="parallax-numpy")
    parser.add_argument("--rk4-substeps", type=int, default=1)
    parser.add_argument(
        "--initial-perturbation",
        choices=("params", "none", "deterministic_noise"),
        default="params",
        help="'params' keeps the audit params file semantics; other values override it.",
    )
    parser.add_argument(
        "--variables",
        nargs="+",
        default=DEFAULT_VARIABLES,
        help=(
            "Variables to plot. Supported: phi, apar, bpar, charge_density, "
            "density_<species-name>, distribution_<species-name>."
        ),
    )
    parser.add_argument("--include-initial", action="store_true", help="also write step_000 before advancing")
    parser.add_argument("--dpi", type=int, default=150)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.steps < 1:
        raise ValueError("--steps must be positive")
    initial_perturbation_override = None if args.initial_perturbation == "params" else args.initial_perturbation
    context, state = initialize_simulation(
        params_path=args.params,
        mesh_path=args.mesh,
        equilibrium_path=args.equilibrium,
        spline_backend=args.spline_backend,
        rk4_substeps=args.rk4_substeps,
        initial_perturbation_override=initial_perturbation_override,
    )

    n_phi = int(context.run.mesh.n_points_phi)
    if not 0 <= int(args.phi_index) < n_phi:
        raise ValueError(f"--phi-index must be in [0, {n_phi - 1}], got {args.phi_index}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {
        "schema": "genejax.tools.visualize_audit_timesteps.v1",
        "params": str(args.params),
        "mesh": str(args.mesh),
        "equilibrium": str(args.equilibrium),
        "steps": int(args.steps),
        "phi_index": int(args.phi_index),
        "variables": list(args.variables),
        "frames": [],
    }

    if args.include_initial:
        path = _frame_path(args.output_dir, 0)
        _write_frame(path, context, state, phi_index=args.phi_index, variables=tuple(args.variables), dpi=args.dpi)
        manifest["frames"].append({"step": int(state.step_index), "time": float(state.time), "path": str(path)})
        print(f"wrote {path}")

    for _ in range(int(args.steps)):
        state, diagnostics = rk4_step(state, context)
        path = _frame_path(args.output_dir, int(state.step_index))
        _write_frame(path, context, state, phi_index=args.phi_index, variables=tuple(args.variables), dpi=args.dpi)
        manifest["frames"].append(
            {
                "step": int(state.step_index),
                "time": float(state.time),
                "path": str(path),
                "diagnostics": _json_value(diagnostics),
            }
        )
        print(f"wrote {path}")

    manifest_path = args.output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {manifest_path}")
    return 0


def _frame_path(output_dir: Path, step_index: int) -> Path:
    return output_dir / f"step_{int(step_index):04d}.png"


def _write_frame(
    path: Path,
    context: StaticContext,
    state: SimulationState,
    *,
    phi_index: int,
    variables: tuple[str, ...],
    dpi: int,
) -> None:
    arrays = {name: _variable_plane(context, state, name, phi_index=phi_index) for name in variables}
    ncols = min(3, len(arrays))
    nrows = int(np.ceil(len(arrays) / ncols))
    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(4.8 * ncols, 4.1 * nrows),
        squeeze=False,
        constrained_layout=True,
    )
    fig.suptitle(f"GENEJAX audit run, step {state.step_index}, t={state.time:.6e}, phi plane {phi_index}")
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


def _variable_plane(context: StaticContext, state: SimulationState, name: str, *, phi_index: int) -> np.ndarray:
    if name in {"phi", "apar", "bpar"}:
        values = np.asarray(getattr(state.fields, name), dtype=np.float64)[int(phi_index)]
        return _mesh_values_to_grid(context, values)
    if name == "charge_density":
        values = np.zeros_like(np.asarray(state.fields.phi[int(phi_index)], dtype=np.float64))
        for species_config, species_state in zip(context.run.species, state.species, strict=True):
            values += float(species_config.charge) * _density_moment(context, species_state.distribution[int(phi_index)])
        return _mesh_values_to_grid(context, values)
    if name.startswith("density_"):
        species_name = name.removeprefix("density_")
        species_state = _species_state(state, species_name)
        return _mesh_values_to_grid(context, _density_moment(context, species_state.distribution[int(phi_index)]))
    if name.startswith("distribution_"):
        species_name = name.removeprefix("distribution_")
        species_state = _species_state(state, species_name)
        values = np.asarray(species_state.distribution, dtype=np.float64)[int(phi_index)]
        mid_vp = values.shape[1] // 2
        mid_mu = values.shape[2] // 2
        return _mesh_values_to_grid(context, values[:, mid_vp, mid_mu])
    raise ValueError(f"unknown variable {name!r}")


def _species_state(state: SimulationState, name: str):
    for item in state.species:
        if item.name == name:
            return item
    available = ", ".join(item.name for item in state.species)
    raise ValueError(f"unknown species {name!r}; available species: {available}")


def _density_moment(context: StaticContext, f_plane: np.ndarray) -> np.ndarray:
    weights = np.outer(
        np.asarray(context.velocity.vp_weights, dtype=np.float64),
        np.asarray(context.velocity.mu_weights, dtype=np.float64),
    )
    return np.pi * np.einsum("mvu,vu->m", np.asarray(f_plane, dtype=np.float64), weights)


def _mesh_values_to_grid(context: StaticContext, values: np.ndarray) -> np.ndarray:
    mesh = context.equilibrium.mesh_plane
    i = np.asarray(mesh.x_ind, dtype=np.int64) - 1
    j = np.asarray(mesh.z_ind, dtype=np.int64) - 1
    grid = np.full((int(i.max()) + 1, int(j.max()) + 1), np.nan, dtype=np.float64)
    grid[i, j] = np.asarray(values, dtype=np.float64)
    if mesh.pinfo is not None:
        active = np.asarray(mesh.pinfo) != 0
        masked = np.full_like(grid, np.nan)
        masked[i[active], j[active]] = grid[i[active], j[active]]
        return masked
    return grid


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
