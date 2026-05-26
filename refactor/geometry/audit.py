"""Machine-precision audit for refactored numerical equilibria."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
from netCDF4 import Dataset

from refactor.mesh_variables import read_phi_variable
from .domain_grid import build_domain_grid
from .geometry_fields import sample_domain_geometry
from .mesh_products import (
    MAP_SPECS,
    build_equilibrium_mesh_products,
    read_equilibrium_reference_for_mesh,
)
from .numerical_2d import read_numerical_equilibrium_2d
from .types import DomainGrid, GeometryFields, NumericalEquilibrium2D


DEFAULT_ATOL = 1.0e-9
DEFAULT_RTOL = 0.0


def _json_value(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return [_json_value(v) for v in value]
    if isinstance(value, list):
        return [_json_value(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_value(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    return value


def _metadata_dict(metadata: tuple[tuple[str, Any], ...]) -> dict[str, Any]:
    return {str(k): _json_value(v) for k, v in metadata}


def _array_entries(prefix: str, obj: Any) -> dict[str, np.ndarray]:
    if not is_dataclass(obj):
        raise TypeError(f"{type(obj)!r} is not a dataclass instance")
    return {
        f"{prefix}.{field.name}": getattr(obj, field.name)
        for field in fields(obj)
        if isinstance(getattr(obj, field.name), np.ndarray)
    }


def _scalar_entries(prefix: str, obj: Any) -> dict[str, Any]:
    entries: dict[str, Any] = {}
    if not is_dataclass(obj):
        raise TypeError(f"{type(obj)!r} is not a dataclass instance")
    for field in fields(obj):
        value = getattr(obj, field.name)
        if isinstance(value, np.ndarray):
            continue
        if field.name == "metadata":
            entries[f"{prefix}.metadata"] = _metadata_dict(value)
        elif is_dataclass(value):
            entries[f"{prefix}.{field.name}"] = {
                subfield.name: _json_value(getattr(value, subfield.name))
                for subfield in fields(value)
            }
        elif isinstance(value, tuple) and value and all(is_dataclass(v) for v in value):
            entries[f"{prefix}.{field.name}"] = [
                {
                    subfield.name: _json_value(getattr(item, subfield.name))
                    for subfield in fields(item)
                    if not isinstance(getattr(item, subfield.name), np.ndarray)
                }
                for item in value
            ]
        else:
            entries[f"{prefix}.{field.name}"] = _json_value(value)
    return entries


def build_audit_payload(
    equilibrium: NumericalEquilibrium2D,
    domain: DomainGrid,
    geometry: GeometryFields,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return array/scalar payloads for an equilibrium initialization run."""

    arrays: dict[str, np.ndarray] = {}
    arrays.update(_array_entries("equilibrium", equilibrium))
    arrays.update(_array_entries("domain", domain))
    arrays.update(_array_entries("geometry", geometry))

    scalars: dict[str, Any] = {}
    scalars.update(_scalar_entries("equilibrium", equilibrium))
    scalars.update(_scalar_entries("domain", domain))
    scalars.update(_scalar_entries("geometry", geometry))
    return arrays, scalars


def _array_stats(array: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(array)
    stats: dict[str, Any] = {
        "dtype": str(arr.dtype),
        "shape": list(arr.shape),
        "size": int(arr.size),
    }
    if arr.size == 0:
        return stats
    if np.issubdtype(arr.dtype, np.floating):
        finite = np.isfinite(arr)
        stats["finite_count"] = int(np.count_nonzero(finite))
        if np.any(finite):
            values = arr[finite]
            stats["min"] = _json_value(np.min(values))
            stats["max"] = _json_value(np.max(values))
            stats["nan_count"] = int(np.count_nonzero(np.isnan(arr)))
            stats["inf_count"] = int(np.count_nonzero(np.isinf(arr)))
    elif np.issubdtype(arr.dtype, np.bool_):
        stats["true_count"] = int(np.count_nonzero(arr))
    else:
        stats["min"] = _json_value(np.min(arr))
        stats["max"] = _json_value(np.max(arr))
    return stats


def _comparison_stats(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    a = np.asarray(actual)
    e = np.asarray(expected)
    if a.shape != e.shape:
        return {
            "actual_shape": list(a.shape),
            "expected_shape": list(e.shape),
            "shape_match": False,
            "allclose": False,
        }

    result: dict[str, Any] = {
        "shape": list(a.shape),
        "dtype_actual": str(a.dtype),
        "dtype_expected": str(e.dtype),
        "shape_match": True,
    }

    if np.issubdtype(a.dtype, np.bool_) or np.issubdtype(e.dtype, np.bool_) or np.issubdtype(a.dtype, np.integer):
        mismatch = a != e
        result.update(
            {
                "exact": bool(not np.any(mismatch)),
                "allclose": bool(not np.any(mismatch)),
                "mismatch_count": int(np.count_nonzero(mismatch)),
            }
        )
        return result

    a_float = np.asarray(a, dtype=np.float64)
    e_float = np.asarray(e, dtype=np.float64)
    both_nan = np.isnan(a_float) & np.isnan(e_float)
    comparable = ~both_nan
    diff = np.abs(a_float[comparable] - e_float[comparable])
    denom = np.maximum(np.abs(e_float[comparable]), 1.0e-300)
    rel = diff / denom
    allclose = np.allclose(a_float, e_float, rtol=0.0, atol=atol, equal_nan=True)
    result.update(
        {
            "allclose": bool(allclose),
            "atol": float(atol),
            "rtol": 0.0,
            "max_abs": float(np.max(diff)) if diff.size else 0.0,
            "max_rel": float(np.max(rel)) if rel.size else 0.0,
            "nan_mismatch_count": int(np.count_nonzero(np.isnan(a_float) ^ np.isnan(e_float))),
            "inf_mismatch_count": int(np.count_nonzero(np.isinf(a_float) ^ np.isinf(e_float))),
        }
    )
    return result


def _mesh_comparison_stats(
    actual: np.ndarray,
    expected: np.ndarray,
    *,
    atol: float,
    rtol: float,
    mask: np.ndarray | None = None,
) -> dict[str, Any]:
    a = np.asarray(actual)
    e = np.asarray(expected)
    if a.shape != e.shape:
        return {
            "shape_match": False,
            "actual_shape": list(a.shape),
            "expected_shape": list(e.shape),
            "allclose": False,
        }

    if (
        np.issubdtype(a.dtype, np.bool_)
        or np.issubdtype(e.dtype, np.bool_)
        or np.issubdtype(a.dtype, np.integer)
        or np.issubdtype(e.dtype, np.integer)
    ):
        if mask is not None:
            mask_arr = np.asarray(mask, dtype=bool)
            if mask_arr.shape != a.shape:
                return {
                    "shape_match": True,
                    "mask_shape_match": False,
                    "actual_shape": list(a.shape),
                    "mask_shape": list(mask_arr.shape),
                    "allclose": False,
                }
            a = a[mask_arr]
            e = e[mask_arr]
        mismatch = a != e
        return {
            "shape_match": True,
            "shape": list(a.shape),
            "masked": bool(mask is not None),
            "mask_count": int(a.size),
            "exact": bool(not np.any(mismatch)),
            "allclose": bool(not np.any(mismatch)),
            "mismatch_count": int(np.count_nonzero(mismatch)),
        }

    a_float = np.asarray(a, dtype=np.float64)
    e_float = np.asarray(e, dtype=np.float64)
    if mask is not None:
        mask_arr = np.asarray(mask, dtype=bool)
        if mask_arr.shape != a_float.shape:
            return {
                "shape_match": True,
                "mask_shape_match": False,
                "actual_shape": list(a_float.shape),
                "mask_shape": list(mask_arr.shape),
                "allclose": False,
            }
        a_float = a_float[mask_arr]
        e_float = e_float[mask_arr]

    finite = np.isfinite(a_float) & np.isfinite(e_float)
    diff = np.abs(a_float[finite] - e_float[finite])
    denom = np.maximum(np.abs(e_float[finite]), 1.0e-300)
    rel = diff / denom
    abs_tol = np.full_like(e_float, float(atol), dtype=np.float64)
    mismatch = ~(np.abs(a_float - e_float) <= abs_tol)
    mismatch &= ~(np.isnan(a_float) & np.isnan(e_float))

    return {
        "shape_match": True,
        "shape": list(a_float.shape),
        "masked": bool(mask is not None),
        "mask_count": int(a_float.size),
        "allclose": bool(np.allclose(a_float, e_float, atol=atol, rtol=0.0, equal_nan=True)),
        "atol": float(atol),
        "rtol": 0.0,
        "max_abs": float(np.max(diff)) if diff.size else 0.0,
        "max_rel": float(np.max(rel)) if rel.size else 0.0,
        "mean_abs": float(np.mean(diff)) if diff.size else 0.0,
        "rms_abs": float(np.sqrt(np.mean(diff * diff))) if diff.size else 0.0,
        "mismatch_count": int(np.count_nonzero(mismatch)),
        "finite_count": int(np.count_nonzero(finite)),
        "nan_mismatch_count": int(np.count_nonzero(np.isnan(a_float) ^ np.isnan(e_float))),
        "inf_mismatch_count": int(np.count_nonzero(np.isinf(a_float) ^ np.isinf(e_float))),
    }


def _csr_comparison_stats(
    actual: dict[str, np.ndarray],
    expected: dict[str, np.ndarray],
    *,
    atol: float,
    rtol: float,
) -> dict[str, Any]:
    i_equal = actual["i"].shape == expected["i"].shape and bool(np.array_equal(actual["i"], expected["i"]))
    j_equal = actual["j"].shape == expected["j"].shape and bool(np.array_equal(actual["j"], expected["j"]))
    val_stats = _mesh_comparison_stats(actual["val"], expected["val"], atol=atol, rtol=rtol)
    return {
        "i_exact": i_equal,
        "j_exact": j_equal,
        "nnz_actual": int(actual["val"].size),
        "nnz_expected": int(expected["val"].size),
        "allclose": bool(i_equal and j_equal and val_stats["allclose"]),
        "val": val_stats,
    }


def _read_csr_group(group: Any) -> dict[str, np.ndarray]:
    return {
        "i": np.asarray(group["i"][:], dtype=np.int64),
        "j": np.asarray(group["j"][:], dtype=np.int64),
        "val": np.asarray(group["val"][:], dtype=np.float64),
    }


def read_normalization_from_params(path: Path) -> tuple[float | None, float | None]:
    """Read ``L_ref`` and ``B_ref`` from a GENEX/PARALLAX params file."""

    path = Path(path)
    if not path.exists():
        return None, None
    values: dict[str, float] = {}
    pattern = re.compile(r"^\s*(L_ref|B_ref)\s*=\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eEdD][+-]?\d+)?)")
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match:
            values[match.group(1)] = float(match.group(2).replace("D", "E").replace("d", "e"))
    return values.get("L_ref"), values.get("B_ref")


def read_int_order_from_params(path: Path, default: int = 3) -> int:
    """Read PARALLAX map interpolation order from a params file."""

    path = Path(path)
    if not path.exists():
        return default
    pattern = re.compile(r"^\s*int_order\s*=\s*([0-9]+)", re.IGNORECASE)
    for line in path.read_text(encoding="utf-8").splitlines():
        match = pattern.match(line)
        if match:
            return int(match.group(1))
    return default


def _legacy_reference(
    path: Path,
    *,
    spacing: float,
    ghost_layers: int,
    require_vessel: bool,
) -> dict[str, np.ndarray]:
    from equilibria.domain import build_equilibrium_domain

    legacy = build_equilibrium_domain(
        path,
        spacing=spacing,
        ghost_layers=ghost_layers,
        require_vessel=require_vessel,
    )
    return {name: np.asarray(value) for name, value in legacy.items() if isinstance(value, np.ndarray)}


def precision_audit_against_legacy(
    path: Path,
    *,
    spacing: float,
    ghost_layers: int = 2,
    require_vessel: bool = True,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> dict[str, Any]:
    """Compare refactored equilibrium initialization against current legacy output."""

    equilibrium = read_numerical_equilibrium_2d(path)
    domain = build_domain_grid(
        equilibrium,
        spacing=spacing,
        ghost_layers=ghost_layers,
        require_vessel=require_vessel,
    )
    geometry = sample_domain_geometry(equilibrium, domain)
    legacy = _legacy_reference(
        path,
        spacing=spacing,
        ghost_layers=ghost_layers,
        require_vessel=require_vessel,
    )

    refactor_arrays = {
        "r": domain.r,
        "z": domain.z,
        "rr": domain.rr,
        "zz": domain.zz,
        "rho": domain.rho,
        "psi_norm": geometry.psi_norm,
        "absB": geometry.abs_b,
        "normb_tor_times_r": geometry.normb_tor_times_r,
        "curl_normb_y": geometry.curl_normb_y,
        "normb_R": geometry.normb_r,
        "normb_Z": geometry.normb_z,
        "inv_g": geometry.inv_g,
        "dgyxdy_over_g": geometry.dgyxdy_over_g,
        "dgyzdy_over_g": geometry.dgyzdy_over_g,
        "dgyxdz_over_g": geometry.dgyxdz_over_g,
        "dgyzdx_over_g": geometry.dgyzdx_over_g,
        "dabsBdx": geometry.dabs_b_dr,
        "dabsBdy": geometry.dabs_b_dy,
        "dabsBdz": geometry.dabs_b_dz,
        "district": domain.district,
        "target_mask": domain.target_mask,
        "active_mask": domain.active_mask,
        "ghost_mask": domain.ghost_mask,
        "computational_mask": domain.computational_mask,
    }

    comparisons = {
        name: _comparison_stats(refactor_arrays[name], legacy[name], atol=atol, rtol=rtol)
        for name in sorted(refactor_arrays)
        if name in legacy
    }
    missing = sorted(set(refactor_arrays).difference(legacy))
    failed = {
        name: stats
        for name, stats in comparisons.items()
        if not bool(stats.get("allclose", False))
    }
    return {
        "schema": "genejax.refactor.geometry.precision_audit.v1",
        "input": str(path),
        "spacing": float(spacing),
        "ghost_layers": int(ghost_layers),
        "require_vessel": bool(require_vessel),
        "atol": float(atol),
        "rtol": 0.0,
        "passed": not failed and not missing,
        "failed_fields": sorted(failed),
        "missing_legacy_fields": missing,
        "summary": {
            "active_nodes": int(np.count_nonzero(domain.active_mask)),
            "ghost_nodes": int(np.count_nonzero(domain.ghost_mask)),
            "geometry_shape": list(geometry.abs_b.shape),
            "comparisons": int(len(comparisons)),
        },
        "comparisons": comparisons,
    }


def parallax_mesh_audit(
    *,
    mesh_path: Path,
    equilibrium_path: Path,
    params_path: Path,
    phi_index: int = 0,
    flip_z: bool = True,
    poloidal_field_factor: float = 1.0,
    l_ref: float | None = None,
    b_ref: float | None = None,
    equilibrium_l_ref_fallback: float = 1.0,
    equilibrium_b_ref_fallback: float = 1.0,
    spline_degree: int = 3,
    spline_backend: str = "parallax-numpy",
    rk4_substeps: int = 1,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    trace_atol: float = DEFAULT_ATOL,
    trace_rtol: float = DEFAULT_RTOL,
    derived_atol: float = DEFAULT_ATOL,
    derived_rtol: float = DEFAULT_RTOL,
    map_atol: float = DEFAULT_ATOL,
    map_rtol: float = DEFAULT_RTOL,
    audit_maps: bool = True,
    zero_unmapped_fll: bool = True,
) -> dict[str, Any]:
    """Audit equilibrium-derived products in a GENEX/PARALLAX ``mesh.nc`` dump.

    This is the package-level end-to-end audit from a numerical equilibrium NC
    file to PARALLAX-compatible mesh products.  The mesh topology is read from
    ``mesh.nc``; all equilibrium-derived fields, traces, map matrices, and
    parcon masks are rebuilt in Python/JAX-compatible code and compared.
    """

    mesh_path = Path(mesh_path)
    equilibrium_path = Path(equilibrium_path)
    params_path = Path(params_path)

    resolved_l_ref = l_ref
    resolved_b_ref = b_ref
    if resolved_l_ref is None or resolved_b_ref is None:
        l_ref_from_params, b_ref_from_params = read_normalization_from_params(params_path)
        resolved_l_ref = resolved_l_ref if resolved_l_ref is not None else l_ref_from_params
        resolved_b_ref = resolved_b_ref if resolved_b_ref is not None else b_ref_from_params

    if resolved_l_ref is None:
        resolved_l_ref = equilibrium_l_ref_fallback
    if resolved_b_ref is None:
        resolved_b_ref = equilibrium_b_ref_fallback

    reference = read_equilibrium_reference_for_mesh(
        equilibrium_path,
        l_ref=float(resolved_l_ref),
        b_ref=float(resolved_b_ref),
        flip_z=flip_z,
        poloidal_field_factor=poloidal_field_factor,
        spline_degree=spline_degree,
        spline_backend=spline_backend,
    )

    with Dataset(mesh_path) as mesh:
        products = build_equilibrium_mesh_products(
            mesh=mesh,
            reference=reference,
            phi_index=phi_index,
            intorder=read_int_order_from_params(params_path),
            rk4_substeps=rk4_substeps,
            audit_maps=audit_maps,
            zero_unmapped_fll=False,
        )
        magnetic_field = mesh["magnetic_field"]
        parcon = mesh["parcon"]

        field_comparisons = {
            name: _mesh_comparison_stats(
                read_phi_variable(magnetic_field[name], phi_index, dtype=np.float64),
                expected,
                atol=atol,
                rtol=rtol,
            )
            for name, expected in products.fields.items()
            if name in magnetic_field.variables
        }
        field_comparisons["jacobian"] = _mesh_comparison_stats(
            read_phi_variable(mesh["RZ_grid"]["jacobian"], phi_index, dtype=np.float64),
            products.fields["jacobian"],
            atol=atol,
            rtol=rtol,
        )

        derived_comparisons = {
            name: _mesh_comparison_stats(
                read_phi_variable(magnetic_field[name], phi_index, dtype=np.float64),
                expected,
                atol=derived_atol,
                rtol=derived_rtol,
            )
            for name, expected in products.derived_geometry.items()
            if name in magnetic_field.variables
        }

        trace_comparisons: dict[str, Any] = {}
        for _map_name, name, _parcon_name, _multiplier in MAP_SPECS:
            if name not in parcon.variables:
                continue
            actual_fll = read_phi_variable(parcon[name], phi_index, dtype=np.float64)
            expected_fll = products.fieldline_lengths[name]
            if zero_unmapped_fll:
                expected_fll = np.where(actual_fll == 0.0, 0.0, expected_fll)
            trace_comparisons[name] = {
                "all_points": _mesh_comparison_stats(
                    actual_fll,
                    expected_fll,
                    atol=trace_atol,
                    rtol=trace_rtol,
                ),
                "fortran_nonzero": _mesh_comparison_stats(
                    actual_fll,
                    expected_fll,
                    atol=trace_atol,
                    rtol=trace_rtol,
                    mask=actual_fll != 0.0,
                ),
                "maps_on_mesh": _mesh_comparison_stats(
                    actual_fll,
                    expected_fll,
                    atol=trace_atol,
                    rtol=trace_rtol,
                    mask=read_phi_variable(parcon["maps_on_mesh"], phi_index, dtype=np.float64) != 0.0,
                )
                if "maps_on_mesh" in parcon.variables
                else None,
            }

        map_comparisons: dict[str, Any] = {}
        if audit_maps and "map_matrices" in mesh.groups:
            map_group = mesh["map_matrices"]
            for group_name, _fll_name, _parcon_name, _multiplier in MAP_SPECS:
                if group_name not in map_group.groups:
                    continue
                actual = _read_csr_group(map_group[group_name])
                expected = products.map_matrices[group_name]
                map_comparisons[group_name] = _csr_comparison_stats(
                    actual,
                    expected,
                    atol=map_atol,
                    rtol=map_rtol,
                )

        parcon_comparisons: dict[str, Any] = {}
        if products.not_in_target is not None and products.maps_on_mesh is not None:
            parcon_comparisons["not_in_target"] = _mesh_comparison_stats(
                read_phi_variable(parcon["not_in_target"], phi_index, dtype=np.int64),
                products.not_in_target,
                atol=0.0,
                rtol=0.0,
            )
            parcon_comparisons["maps_on_mesh"] = _mesh_comparison_stats(
                read_phi_variable(parcon["maps_on_mesh"], phi_index, dtype=np.float64),
                products.maps_on_mesh,
                atol=0.0,
                rtol=0.0,
            )
            for _map_name, _fll_name, parcon_name, _multiplier in MAP_SPECS:
                parcon_comparisons[parcon_name] = _mesh_comparison_stats(
                    read_phi_variable(parcon[parcon_name], phi_index, dtype=np.int64),
                    products.parcon[parcon_name],
                    atol=0.0,
                    rtol=0.0,
                )

    groups = (
        field_comparisons,
        derived_comparisons,
        {name: stats["all_points"] for name, stats in trace_comparisons.items()},
        map_comparisons,
        parcon_comparisons,
    )
    failed = [
        name
        for group in groups
        for name, stats in group.items()
        if not bool(stats.get("allclose", False))
    ]

    return {
        "schema": "genejax.refactor.geometry.parallax_mesh_audit.v1",
        "passed": not failed,
        "failed_fields": sorted(failed),
        "inputs": {
            "mesh": mesh_path,
            "equilibrium": equilibrium_path,
            "params": params_path,
            "phi_index": phi_index,
            "flip_z": flip_z,
            "poloidal_field_factor": poloidal_field_factor,
            "spline_degree": spline_degree,
            "spline_backend": spline_backend,
            "rk4_substeps": rk4_substeps,
            "zero_unmapped_fll": zero_unmapped_fll,
            "audit_maps": audit_maps,
            "l_ref": float(resolved_l_ref),
            "b_ref": float(resolved_b_ref),
        },
        "reference": {
            "r0": reference.r0,
            "axis_btor": reference.axis_btor,
            "psi_axis": reference.psi_axis,
            "psi_separatrix": reference.psi_separatrix,
            "psi_dump_norm_fac": reference.psi_dump_norm_fac,
            "spline_limits": {
                "r_min": reference.spline_r_min,
                "r_max": reference.spline_r_max,
                "z_min": reference.spline_z_min,
                "z_max": reference.spline_z_max,
            },
        },
        "products": products.metadata,
        "field_comparisons": field_comparisons,
        "derived_comparisons": derived_comparisons,
        "trace_comparisons": trace_comparisons,
        "map_comparisons": map_comparisons,
        "parcon_comparisons": parcon_comparisons,
    }


def write_parallax_mesh_audit(report: dict[str, Any], output: Path) -> Path:
    """Write a PARALLAX mesh audit report as JSON."""

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(_json_value(report), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return output


def write_audit_output(
    output_dir: Path,
    *,
    equilibrium: NumericalEquilibrium2D,
    domain: DomainGrid,
    geometry: GeometryFields,
) -> dict[str, Any]:
    """Write refactor arrays and scalar metadata for manual precision inspection."""

    output_dir = Path(output_dir)
    arrays_dir = output_dir / "arrays"
    arrays, scalars = build_audit_payload(equilibrium, domain, geometry)
    manifest: dict[str, Any] = {
        "schema": "genejax.refactor.geometry.audit_payload.v1",
        "arrays": {},
        "scalars": scalars,
    }
    arrays_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(arrays):
        arr = np.ascontiguousarray(arrays[name])
        path = arrays_dir / (name.replace(".", "__") + ".npy")
        with path.open("wb") as handle:
            np.save(handle, arr, allow_pickle=False)
        manifest["arrays"][name] = {"path": str(path), **_array_stats(arr)}

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--spacing", type=float, required=True)
    parser.add_argument("--ghost-layers", type=int, default=2)
    parser.add_argument(
        "--no-vessel",
        action="store_true",
        help="Do not clip solved points to the file's divertor/vessel polygon.",
    )
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--write-arrays",
        action="store_true",
        help="Also write refactor output arrays and a manifest for manual inspection.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    require_vessel = not args.no_vessel
    report = precision_audit_against_legacy(
        args.input,
        spacing=args.spacing,
        ghost_layers=args.ghost_layers,
        require_vessel=require_vessel,
        atol=args.atol,
        rtol=args.rtol,
    )

    if args.output_dir is not None:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        report_path = output_dir / "precision_audit.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        report["report_path"] = str(report_path)

        if args.write_arrays:
            equilibrium = read_numerical_equilibrium_2d(args.input)
            domain = build_domain_grid(
                equilibrium,
                spacing=args.spacing,
                ghost_layers=args.ghost_layers,
                require_vessel=require_vessel,
            )
            geometry = sample_domain_geometry(equilibrium, domain)
            manifest = write_audit_output(
                output_dir / "refactor_payload",
                equilibrium=equilibrium,
                domain=domain,
                geometry=geometry,
            )
            report["payload_manifest"] = manifest["manifest_path"]

    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
