from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
from netCDF4 import Dataset

ROOT = Path(__file__).resolve().parents[1]


def _load_plotter():
    module_path = ROOT / "tools" / "plot_refactor_field_slice_gif.py"
    spec = importlib.util.spec_from_file_location("plot_refactor_field_slice_gif", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_collect_refactor_field_frames_and_mesh_grid(tmp_path):
    plotter = _load_plotter()
    _write_mesh(tmp_path / "mesh.nc")
    _write_em_fields(tmp_path / "run" / "part_1" / "em_fields.nc", time=0.0, offset=0.0)
    _write_em_fields(tmp_path / "run" / "part_2" / "em_fields.nc", time=0.5, offset=10.0)

    frames = plotter.collect_field_frames(
        tmp_path / "run",
        variables=("phi", "apar", "bpar"),
        phi_index=1,
    )
    mesh = plotter.read_mesh_plane(tmp_path / "mesh.nc", phi_index=1)
    grid = plotter.mesh_values_to_grid(mesh, frames[1].fields["phi"])

    assert [frame.step for frame in frames] == [0, 1]
    assert [frame.time for frame in frames] == [0.0, 0.5]
    assert grid.shape == (2, 2)
    np.testing.assert_allclose(grid, [[14.0, 15.0], [16.0, 17.0]])


def _write_mesh(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with Dataset(path, "w") as ds:
        ds.createDimension("dim_phi", 2)
        ds.createDimension("dim_RZ", 4)
        rz = ds.createGroup("RZ_grid")
        for name, values in {
            "x_ind": [1, 1, 2, 2],
            "z_ind": [1, 2, 1, 2],
            "R": [1.0, 1.0, 1.1, 1.1],
            "Z": [0.0, 0.1, 0.0, 0.1],
        }.items():
            variable = rz.createVariable(name, "f8", ("dim_phi", "dim_RZ"))
            variable[:] = np.broadcast_to(np.asarray(values, dtype=np.float64), (2, 4))


def _write_em_fields(path: Path, *, time: float, offset: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    values = np.arange(8, dtype=np.float64).reshape(2, 4) + float(offset)
    with Dataset(path, "w") as ds:
        ds.createDimension("dim_time", 1)
        ds.createDimension("dim_phi", 2)
        ds.createDimension("dim_RZ", 4)
        ds.createVariable("time", "f8", ("dim_time",))[:] = [float(time)]
        for name, scale in (("es_pot", 1.0), ("A_par", 2.0), ("B_par", 3.0)):
            variable = ds.createVariable(name, "f8", ("dim_time", "dim_phi", "dim_RZ"))
            variable[0] = values * scale
