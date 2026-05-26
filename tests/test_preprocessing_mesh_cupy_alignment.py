from __future__ import annotations

import re
import sys
from pathlib import Path

import netCDF4
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from refactor.preprocessing.mesh import generate_mesh_nc


PARAMS_CANDIDATES = (
    ROOT / "refactor/audit_ref/default/params_in.txt",
    ROOT / "run_genex/params_in.txt",
)
EQUILIBRIUM_CANDIDATES = (
    ROOT / "refactor/audit_ref/default/TCV-X21.nc",
    ROOT / "run_genex/TCV-X21.nc",
)


def _require_cupy() -> None:
    cp = pytest.importorskip("cupy")
    try:
        device_count = int(cp.cuda.runtime.getDeviceCount())
    except cp.cuda.runtime.CUDARuntimeError as exc:
        pytest.skip(f"CuPy did not detect a CUDA device: {exc}")
    if device_count < 1:
        pytest.skip("CuPy did not detect a CUDA device")


def test_preprocessing_mesh_cupy_matches_numpy_compressed(tmp_path: Path) -> None:
    _require_cupy()
    params_source = _existing_path(PARAMS_CANDIDATES)
    equilibrium = _existing_path(EQUILIBRIUM_CANDIDATES)
    params = _small_params(params_source, tmp_path / "params_in.txt")
    numpy_mesh = tmp_path / "mesh_numpy.nc"
    cupy_mesh = tmp_path / "mesh_cupy.nc"

    common = dict(
        equilibrium_path=equilibrium,
        params_path=params,
        mesh_layout="compressed",
        audit_maps=True,
        zero_unmapped_fll=False,
    )
    generate_mesh_nc(
        output_mesh_path=numpy_mesh,
        geometry_backend="numpy",
        spline_backend_override="parallax-numpy",
        **common,
    )
    generate_mesh_nc(
        output_mesh_path=cupy_mesh,
        geometry_backend="cupy",
        spline_backend_override="parallax-cupy",
        **common,
    )

    with netCDF4.Dataset(numpy_mesh) as expected, netCDF4.Dataset(cupy_mesh) as actual:
        _assert_dimensions_match(expected, actual)
        _assert_group_variables_match(expected["RZ_grid"], actual["RZ_grid"])
        _assert_group_variables_match(
            expected["multigrid"]["multigrid_plane001"]["mesh_lvl_001"],
            actual["multigrid"]["multigrid_plane001"]["mesh_lvl_001"],
        )
        _assert_group_variables_match(expected["magnetic_field"], actual["magnetic_field"], atol=1.0e-9)
        _assert_group_variables_match(expected["parcon"], actual["parcon"], atol=1.0e-9)
        _assert_map_matrices_match(expected["map_matrices"], actual["map_matrices"])


def _existing_path(candidates: tuple[Path, ...]) -> Path:
    for path in candidates:
        if path.exists():
            return path
    pytest.skip(f"missing preprocessing test fixture; tried: {', '.join(str(path) for path in candidates)}")


def _small_params(source: Path, path: Path) -> Path:
    text = source.read_text()
    replacements = {
        "spacing_RZ": "0.02",
        "n_points_phi": "4",
        "n_points_vp": "4",
        "n_points_mu": "3",
        "n_levels": "2",
    }
    for key, value in replacements.items():
        text = re.sub(rf"({key}\s*=\s*)[^\n!]+", rf"\g<1>{value}", text)
    path.write_text(text)
    return path


def _assert_dimensions_match(expected, actual) -> None:
    assert set(expected.dimensions) == set(actual.dimensions)
    for name in expected.dimensions:
        assert int(expected.dimensions[name].size) == int(actual.dimensions[name].size)


def _assert_group_variables_match(expected, actual, *, atol: float = 0.0) -> None:
    assert set(expected.variables) == set(actual.variables)
    for name in expected.variables:
        expected_values = np.asarray(expected[name][:])
        actual_values = np.asarray(actual[name][:])
        assert expected_values.shape == actual_values.shape, name
        if np.issubdtype(expected_values.dtype, np.integer):
            np.testing.assert_array_equal(actual_values, expected_values, err_msg=name)
        else:
            np.testing.assert_allclose(actual_values, expected_values, rtol=0.0, atol=atol, err_msg=name)


def _assert_map_matrices_match(expected, actual) -> None:
    assert set(expected.groups) == set(actual.groups)
    for name in expected.groups:
        expected_group = expected[name]
        actual_group = actual[name]
        np.testing.assert_array_equal(np.asarray(actual_group["i"][:]), np.asarray(expected_group["i"][:]), err_msg=f"{name}/i")
        np.testing.assert_array_equal(np.asarray(actual_group["j"][:]), np.asarray(expected_group["j"][:]), err_msg=f"{name}/j")
        np.testing.assert_allclose(
            np.asarray(actual_group["val"][:]),
            np.asarray(expected_group["val"][:]),
            rtol=0.0,
            atol=1.0e-12,
            err_msg=f"{name}/val",
        )
