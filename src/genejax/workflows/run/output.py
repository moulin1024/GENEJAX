"""GENEX-style output writing for ``genejax.run``."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

from genejax.io.state import SimulationState, StaticContext


def preflight_output_dir(output_dir: Path, *, params_path: Path) -> None:
    if not output_dir.exists() or not any(output_dir.iterdir()):
        return
    if output_dir.resolve() == params_path.parent.resolve():
        raise SystemExit("refusing to replace the case directory itself; choose a dedicated --output-dir.")


def prepare_output_dir(output_dir: Path, *, params_path: Path) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        if output_dir.resolve() == params_path.parent.resolve():
            raise SystemExit("refusing to replace the case directory itself; choose a dedicated --output-dir.")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def write_checkpoint(path: Path, state: SimulationState, context: StaticContext) -> None:
    n_mesh = int(np.asarray(state.fields.phi).shape[-1])
    n_phi = int(context.run.mesh.n_points_phi)
    n_vp = int(context.run.mesh.n_points_vp)
    n_mu = int(context.run.mesh.n_points_mu)
    n_sp = len(state.species)
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as ds:
        ds.createDimension("dim_time", 1)
        ds.createDimension("dim_RZ", n_mesh)
        ds.createDimension("dim_phi", n_phi)
        ds.createDimension("dim_vp", n_vp)
        ds.createDimension("dim_mu", n_mu)
        ds.createDimension("dim_sp", n_sp)
        ds.createDimension("dim_bound", 5)
        ds.createVariable("lb_stripped", "i4", ("dim_bound",))[:] = np.asarray([1, 1, 1, 1, 1], dtype=np.int32)
        ds.createVariable("ub_stripped", "i4", ("dim_bound",))[:] = np.asarray([n_mesh, n_phi, n_vp, n_mu, n_sp], dtype=np.int32)
        ds.createVariable("time", "f8", ("dim_time",))[:] = np.asarray([state.time], dtype=np.float64)
        dist = ds.createVariable(
            "dist_func",
            "f8",
            ("dim_time", "dim_sp", "dim_mu", "dim_vp", "dim_phi", "dim_RZ"),
        )
        stacked = np.stack(
            [np.asarray(item.distribution, dtype=np.float64).transpose(3, 2, 0, 1) for item in state.species],
            axis=0,
        )
        dist[0, :, :, :, :, :] = stacked


def append_diagnostics(part_dir: Path, state: SimulationState, context: StaticContext) -> None:
    part_dir.mkdir(parents=True, exist_ok=True)
    append_em_fields(part_dir / "em_fields.nc", state, context)
    append_time_only(part_dir / "mom_0d.nc", state)
    append_time_only(
        part_dir / "mom_2d.nc",
        state,
        n_mesh=int(np.asarray(state.fields.phi).shape[-1]),
        n_phi=int(context.run.mesh.n_points_phi),
    )


def append_em_fields(path: Path, state: SimulationState, context: StaticContext) -> None:
    n_mesh = int(np.asarray(state.fields.phi).shape[-1])
    n_phi = int(context.run.mesh.n_points_phi)
    create = not path.exists()
    with Dataset(path, "w" if create else "a") as ds:
        if create:
            ds.createDimension("dim_time", None)
            ds.createDimension("dim_RZ", n_mesh)
            ds.createDimension("dim_phi", n_phi)
            ds.createVariable("time", "f8", ("dim_time",))
            ds.createVariable("es_pot", "f8", ("dim_time", "dim_phi", "dim_RZ"))
            ds.createVariable("A_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))
            if bool(context.run.gyrokinetic_system.with_bpar):
                ds.createVariable("B_par", "f8", ("dim_time", "dim_phi", "dim_RZ"))
        index = len(ds.dimensions["dim_time"])
        ds["time"][index] = float(state.time)
        ds["es_pot"][index, :, :] = np.asarray(state.fields.phi, dtype=np.float64)
        ds["A_par"][index, :, :] = np.asarray(state.fields.apar, dtype=np.float64)
        if "B_par" in ds.variables:
            ds["B_par"][index, :, :] = np.asarray(state.fields.bpar, dtype=np.float64)


def append_time_only(path: Path, state: SimulationState, *, n_mesh: int | None = None, n_phi: int | None = None) -> None:
    create = not path.exists()
    with Dataset(path, "w" if create else "a") as ds:
        if create:
            ds.createDimension("dim_time", None)
            if n_mesh is not None:
                ds.createDimension("dim_RZ", int(n_mesh))
            if n_phi is not None:
                ds.createDimension("dim_phi", int(n_phi))
            ds.createVariable("time", "f8", ("dim_time",))
        index = len(ds.dimensions["dim_time"])
        ds["time"][index] = float(state.time)


def part_dir_for_step(output_dir: Path, step_index: int, steps_checkpoint: int) -> Path:
    if steps_checkpoint <= 0:
        return output_dir / "part_2"
    part_index = ((int(step_index) - 1) // int(steps_checkpoint)) + 2
    return output_dir / f"part_{part_index}"


def checkpoint_path_for_step(output_dir: Path, step_index: int, steps_checkpoint: int) -> Path:
    if steps_checkpoint <= 0:
        return output_dir / "part_2" / "checkpoint_1.nc"
    part_index = (int(step_index) // int(steps_checkpoint)) + 1
    return output_dir / f"part_{part_index}" / "checkpoint_1.nc"

