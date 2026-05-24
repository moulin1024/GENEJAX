"""Compare two mesh.nc topology sections for strict GENEX alignment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset


TOPOLOGY_VARIABLES = (
    ("RZ_grid", "R"),
    ("RZ_grid", "Z"),
    ("RZ_grid", "not_ghost"),
    ("RZ_grid", "not_filler"),
    ("RZ_grid", "buf_zone"),
    ("RZ_grid", "x_ind"),
    ("RZ_grid", "z_ind"),
    ("RZ_grid", "RZ_ind"),
    ("multigrid/multigrid_plane001/mesh_lvl_001", "cart_i"),
    ("multigrid/multigrid_plane001/mesh_lvl_001", "cart_j"),
    ("multigrid/multigrid_plane001/mesh_lvl_001", "pinfo"),
    ("multigrid/multigrid_plane001/mesh_lvl_001", "district"),
    ("multigrid/multigrid_plane001/mesh_lvl_001", "inner_indices"),
    ("multigrid/multigrid_plane001/mesh_lvl_001", "boundary_indices"),
    ("multigrid/multigrid_plane001/mesh_lvl_001", "ghost_indices"),
    ("multigrid/multigrid_plane001/mesh_lvl_001", "index_neighbor"),
    ("multigrid/multigrid_plane001/mesh_lvl_001", "redblack_indices"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--rtol", type=float, default=0.0)
    parser.add_argument("--atol", type=float, default=1.0e-15)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report = compare_mesh_topology(
        reference_path=args.reference,
        candidate_path=args.candidate,
        rtol=float(args.rtol),
        atol=float(args.atol),
    )
    text = json.dumps(_json_value(report), indent=2, sort_keys=True)
    print(text)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n")
    return 0 if bool(report["ok"]) else 1


def compare_mesh_topology(
    *,
    reference_path: Path,
    candidate_path: Path,
    rtol: float = 0.0,
    atol: float = 0.0,
) -> dict[str, Any]:
    reference_path = Path(reference_path)
    candidate_path = Path(candidate_path)
    variables: dict[str, Any] = {}
    with Dataset(reference_path) as ref, Dataset(candidate_path) as cand:
        dimensions = _compare_dimensions(ref, cand)
        for group_path, variable in TOPOLOGY_VARIABLES:
            key = f"{group_path}/{variable}"
            variables[key] = _compare_variable(ref, cand, group_path, variable, rtol=rtol, atol=atol)
    ok = bool(dimensions["ok"] and all(item["ok"] for item in variables.values()))
    return {
        "schema": "genejax.refactor.preprocessing.topology_alignment.v1",
        "ok": ok,
        "reference": str(reference_path),
        "candidate": str(candidate_path),
        "dimensions": dimensions,
        "variables": variables,
    }


def _compare_dimensions(ref: Dataset, cand: Dataset) -> dict[str, Any]:
    ref_dims = {name: int(len(dim)) for name, dim in ref.dimensions.items()}
    cand_dims = {name: int(len(dim)) for name, dim in cand.dimensions.items()}
    keys = sorted(set(ref_dims) | set(cand_dims))
    mismatches = {
        key: {"reference": ref_dims.get(key), "candidate": cand_dims.get(key)}
        for key in keys
        if ref_dims.get(key) != cand_dims.get(key)
    }
    return {
        "ok": not mismatches,
        "reference": ref_dims,
        "candidate": cand_dims,
        "mismatches": mismatches,
    }


def _compare_variable(
    ref: Dataset,
    cand: Dataset,
    group_path: str,
    variable: str,
    *,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    ref_var = _variable(ref, group_path, variable)
    cand_var = _variable(cand, group_path, variable)
    if ref_var is None or cand_var is None:
        return {
            "ok": False,
            "missing": {
                "reference": ref_var is None,
                "candidate": cand_var is None,
            },
        }
    ref_arr = np.asarray(ref_var[:])
    cand_arr = np.asarray(cand_var[:])
    if ref_arr.shape != cand_arr.shape:
        return {
            "ok": False,
            "reference_shape": ref_arr.shape,
            "candidate_shape": cand_arr.shape,
        }
    if np.issubdtype(ref_arr.dtype, np.floating) or np.issubdtype(cand_arr.dtype, np.floating):
        equal = np.isclose(ref_arr, cand_arr, rtol=rtol, atol=atol, equal_nan=True)
        diff = np.abs(ref_arr.astype(np.float64) - cand_arr.astype(np.float64))
        max_abs = float(np.nanmax(diff)) if diff.size else 0.0
    else:
        equal = ref_arr == cand_arr
        max_abs = 0.0
    n_diff = int(np.count_nonzero(~equal))
    return {
        "ok": n_diff == 0,
        "shape": ref_arr.shape,
        "dtype": str(ref_arr.dtype),
        "n_diff": n_diff,
        "max_abs_diff": max_abs,
        "first_diff": _first_diff(ref_arr, cand_arr, equal),
    }


def _variable(root: Dataset, group_path: str, variable: str) -> Any | None:
    group: Any = root
    for part in group_path.split("/"):
        if part not in group.groups:
            return None
        group = group.groups[part]
    return group.variables.get(variable)


def _first_diff(ref_arr: np.ndarray, cand_arr: np.ndarray, equal: np.ndarray) -> dict[str, Any] | None:
    if np.all(equal):
        return None
    index = tuple(int(i) for i in np.argwhere(~equal)[0])
    return {
        "index": index,
        "reference": _json_value(ref_arr[index]),
        "candidate": _json_value(cand_arr[index]),
    }


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_value(v) for v in value]
    return value


if __name__ == "__main__":
    raise SystemExit(main())
