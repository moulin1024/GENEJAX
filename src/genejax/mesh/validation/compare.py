"""NetCDF mesh comparison for oracle audits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset


@dataclass(frozen=True)
class MeshComparison:
    """Structured result of comparing two NetCDF mesh files."""

    ok: bool
    differences: tuple[dict[str, Any], ...]

    def report(self) -> dict[str, Any]:
        """Serialize the comparison status and difference list to a JSON-friendly dict."""
        return {
            "ok": bool(self.ok),
            "difference_count": len(self.differences),
            "differences": list(self.differences),
        }


def compare_mesh_files(
    actual_path: Path,
    expected_path: Path,
    *,
    atol: float = 1.0e-9,
    rtol: float = 0.0,
) -> MeshComparison:
    """Recursively compare dimensions, attributes, variables, and groups of two mesh NetCDF files."""
    differences: list[dict[str, Any]] = []
    with Dataset(actual_path) as actual, Dataset(expected_path) as expected:
        _compare_group("/", actual, expected, differences, float(atol), float(rtol))
    return MeshComparison(ok=not differences, differences=tuple(differences))


def _compare_group(path: str, actual, expected, differences: list[dict[str, Any]], atol: float, rtol: float) -> None:
    _compare_mapping(path, "dimension", actual.dimensions, expected.dimensions, differences)
    for name in sorted(set(actual.dimensions).intersection(expected.dimensions)):
        actual_size = int(actual.dimensions[name].size)
        expected_size = int(expected.dimensions[name].size)
        if actual_size != expected_size:
            differences.append(
                {
                    "path": path,
                    "kind": "dimension_size",
                    "name": name,
                    "actual": actual_size,
                    "expected": expected_size,
                }
            )

    _compare_attrs(path, actual, expected, differences, atol, rtol)
    _compare_mapping(path, "variable", actual.variables, expected.variables, differences)
    for name in sorted(set(actual.variables).intersection(expected.variables)):
        _compare_variable(f"{path.rstrip('/')}/{name}", actual.variables[name], expected.variables[name], differences, atol, rtol)

    _compare_mapping(path, "group", actual.groups, expected.groups, differences)
    for name in sorted(set(actual.groups).intersection(expected.groups)):
        _compare_group(f"{path.rstrip('/')}/{name}", actual.groups[name], expected.groups[name], differences, atol, rtol)


def _compare_mapping(path: str, kind: str, actual: dict[str, Any], expected: dict[str, Any], differences: list[dict[str, Any]]) -> None:
    actual_names = set(actual)
    expected_names = set(expected)
    for name in sorted(expected_names - actual_names):
        differences.append({"path": path, "kind": f"missing_{kind}", "name": name})
    for name in sorted(actual_names - expected_names):
        differences.append({"path": path, "kind": f"extra_{kind}", "name": name})


def _compare_attrs(path: str, actual, expected, differences: list[dict[str, Any]], atol: float, rtol: float) -> None:
    actual_attrs = {name: actual.getncattr(name) for name in actual.ncattrs()}
    expected_attrs = {name: expected.getncattr(name) for name in expected.ncattrs()}
    _compare_mapping(path, "attribute", actual_attrs, expected_attrs, differences)
    for name in sorted(set(actual_attrs).intersection(expected_attrs)):
        if not _values_close(actual_attrs[name], expected_attrs[name], atol, rtol):
            differences.append(
                {
                    "path": path,
                    "kind": "attribute_value",
                    "name": name,
                    "actual": _json_value(actual_attrs[name]),
                    "expected": _json_value(expected_attrs[name]),
                }
            )


def _compare_variable(path: str, actual, expected, differences: list[dict[str, Any]], atol: float, rtol: float) -> None:
    if actual.dimensions != expected.dimensions:
        differences.append(
            {
                "path": path,
                "kind": "variable_dimensions",
                "actual": list(actual.dimensions),
                "expected": list(expected.dimensions),
            }
        )
    _compare_attrs(path, actual, expected, differences, atol, rtol)
    actual_values = np.asarray(actual[:])
    expected_values = np.asarray(expected[:])
    if actual_values.shape != expected_values.shape:
        differences.append(
            {
                "path": path,
                "kind": "variable_shape",
                "actual": list(actual_values.shape),
                "expected": list(expected_values.shape),
            }
        )
        return
    if _arrays_close(actual_values, expected_values, atol, rtol):
        return
    diff = _array_diff(actual_values, expected_values)
    differences.append({"path": path, "kind": "variable_value", **diff})


def _values_close(actual: Any, expected: Any, atol: float, rtol: float) -> bool:
    actual_arr = np.asarray(actual)
    expected_arr = np.asarray(expected)
    if actual_arr.shape != expected_arr.shape:
        return False
    return _arrays_close(actual_arr, expected_arr, atol, rtol)


def _arrays_close(actual: np.ndarray, expected: np.ndarray, atol: float, rtol: float) -> bool:
    if np.issubdtype(actual.dtype, np.floating) or np.issubdtype(expected.dtype, np.floating):
        return bool(np.allclose(actual, expected, atol=atol, rtol=rtol, equal_nan=True))
    return bool(np.array_equal(actual, expected))


def _array_diff(actual: np.ndarray, expected: np.ndarray) -> dict[str, Any]:
    if np.issubdtype(actual.dtype, np.floating) or np.issubdtype(expected.dtype, np.floating):
        delta = np.asarray(actual, dtype=np.float64) - np.asarray(expected, dtype=np.float64)
        finite = np.isfinite(delta)
        max_abs = float(np.max(np.abs(delta[finite]))) if np.any(finite) else None
        return {
            "dtype": str(actual.dtype),
            "shape": list(actual.shape),
            "max_abs": max_abs,
        }
    mismatch = np.asarray(actual) != np.asarray(expected)
    return {
        "dtype": str(actual.dtype),
        "shape": list(actual.shape),
        "mismatch_count": int(np.count_nonzero(mismatch)),
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
