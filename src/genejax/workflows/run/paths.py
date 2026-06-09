"""Path resolution for ``genejax.run``."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from genejax.io.params import read_run_config


@dataclass(frozen=True)
class RunPaths:
    params: Path
    mesh: Path
    equilibrium: Path
    output_dir: Path


def resolve_run_paths(args: argparse.Namespace) -> RunPaths:
    params_path = resolve_params_path(args)
    output_dir = resolve_output_dir(args, params_path)
    return RunPaths(
        params=params_path,
        mesh=resolve_mesh_path(args, params_path),
        equilibrium=resolve_equilibrium_path(params_path),
        output_dir=output_dir,
    )


def mesh_arg(args: argparse.Namespace) -> Path | None:
    value = getattr(args, "mesh", None)
    return None if value is None else Path(value)


def resolve_params_path(args: argparse.Namespace) -> Path:
    path = args.namelist
    if path is None:
        path = getattr(args, "params", None)
    if path is None:
        path = Path("params_in.txt")
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"namelist not found: {path}")
    return path


def resolve_mesh_path(args: argparse.Namespace, params_path: Path) -> Path:
    value = mesh_arg(args)
    if value is None:
        path = params_path.parent / "mesh.nc"
    else:
        path = value
    if value is not None and not path.is_absolute():
        path = params_path.parent / path
    if not path.exists():
        raise SystemExit(f"mesh file not found: {path}. Run genejax.mesh first.")
    return path


def resolve_equilibrium_path(args_or_params_path, params_path: Path | None = None) -> Path:
    equilibrium_arg = None
    if params_path is None:
        params_path = Path(args_or_params_path)
    else:
        equilibrium_arg = getattr(args_or_params_path, "equilibrium", None)
        params_path = Path(params_path)
    run = read_run_config(params_path)
    if equilibrium_arg is None:
        path = Path(run.numerical_equilibrium.path_to_netcdf)
        if not path.is_absolute():
            path = params_path.parent / path
        if path.is_dir() and run.numerical_equilibrium.equilibrium_case:
            path = path / f"{run.numerical_equilibrium.equilibrium_case}.nc"
        if path.suffix == "" and run.numerical_equilibrium.equilibrium_case and not path.exists():
            path = path.with_suffix(".nc")
    else:
        path = Path(equilibrium_arg)
        if not path.is_absolute():
            path = params_path.parent / path
    if not path.exists():
        raise SystemExit(
            "equilibrium file not found: "
            f"{path}. Set equi_numerical_params.path_to_netcdf in the namelist."
        )
    return path


def resolve_output_dir(args: argparse.Namespace, params_path: Path) -> Path:
    if args.output_dir is None:
        return params_path.parent / "genejax_run"
    path = Path(args.output_dir)
    if not path.is_absolute():
        path = params_path.parent / path
    return path
