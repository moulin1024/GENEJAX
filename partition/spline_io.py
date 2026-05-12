"""Read trimmed spline HDF5 bundles and adapt them for partition stages."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.interpolate import BSpline


DISTRICT_TO_SEMANTIC = {
    "d813": "inner",
    "d817": "outer",
    "d818": "bottom",
    "d819_left": "divertor_left",
    "d819_right": "divertor_right",
}
SEMANTIC_TO_DISTRICT = {value: key for key, value in DISTRICT_TO_SEMANTIC.items()}


def _as_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {key: _as_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_jsonable(item) for item in value]
    return value


def _decode_json_dataset(group: h5py.Group, name: str) -> Any | None:
    if name not in group:
        return None
    value = group[name][()]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        return json.loads(value)
    return None


def read_boundary_splines_h5(path: Path) -> dict[str, Any]:
    """Load five semantic and district-name B-splines from a geometry HDF5 file."""

    splines: dict[str, BSpline] = {}
    metadata: dict[str, Any] = {
        "input": str(path),
        "source": "spectrax.partition.spline_io.read_boundary_splines_h5",
        "name_map": {
            "district_to_semantic": DISTRICT_TO_SEMANTIC,
            "semantic_to_district": SEMANTIC_TO_DISTRICT,
        },
        "segments": {},
    }
    with h5py.File(path, "r") as h5:
        if "boundary_splines" not in h5:
            raise KeyError(f"{path} does not contain /boundary_splines")
        boundary = h5["boundary_splines"]
        bundle_metadata = _decode_json_dataset(boundary, "metadata_json")
        if bundle_metadata is not None:
            metadata["source_metadata"] = bundle_metadata

        for district_name, semantic_name in DISTRICT_TO_SEMANTIC.items():
            if district_name not in boundary:
                raise KeyError(f"{path} missing /boundary_splines/{district_name}")
            group = boundary[district_name]
            knots = np.asarray(group["knots"], dtype=float)
            control_points = np.asarray(group["control_points"], dtype=float)
            degree = int(group.attrs["degree"])
            extrapolate: bool | str = "periodic" if district_name == "d813" else False
            curve = BSpline(knots, control_points, degree, extrapolate=extrapolate)
            splines[district_name] = curve
            splines[semantic_name] = curve
            domain = np.asarray(group.attrs.get("domain", [knots[degree], knots[-degree - 1]]), dtype=float)
            segment_metadata = _decode_json_dataset(group, "metadata_json") or {}
            metadata["segments"][district_name] = {
                **segment_metadata,
                "semantic_name": semantic_name,
                "degree": degree,
                "domain": domain.tolist(),
                "bspline_coefficients": int(control_points.shape[0]),
            }

    return {"splines": splines, "metadata": metadata}


def write_boundary_splines_h5(
    path: Path,
    bundle: dict[str, Any],
    *,
    sample_count: int = 1000,
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Write the standard five-boundary spline HDF5 bundle.

    The partition package treats this format as the canonical boundary input:
    ``/boundary_splines`` contains the district-name groups used by the raw
    tokamak labels, and each group stores the complete scipy ``BSpline`` data.
    Semantic names in ``bundle["splines"]`` are accepted and translated to the
    district names on output.
    """

    splines = bundle["splines"]
    path.parent.mkdir(parents=True, exist_ok=True)
    string_dtype = h5py.string_dtype("utf-8")
    with h5py.File(path, "w") as h5:
        h5.attrs["spectrax_schema"] = "spectrax.boundary_splines.v1"
        group = h5.create_group("boundary_splines")
        combined_metadata = dict(bundle.get("metadata", {}))
        if metadata:
            combined_metadata.update(metadata)
        group.create_dataset(
            "metadata_json",
            data=json.dumps(_as_jsonable(combined_metadata), indent=2),
            dtype=string_dtype,
        )
        for district_name, semantic_name in DISTRICT_TO_SEMANTIC.items():
            curve = splines.get(district_name) or splines.get(semantic_name)
            if curve is None:
                raise KeyError(f"missing spline for {semantic_name} ({district_name})")
            curve_group = group.create_group(district_name)
            degree = int(curve.k)
            domain = np.array([curve.t[degree], curve.t[-degree - 1]], dtype=float)
            sample_u = np.linspace(float(domain[0]), float(domain[1]), sample_count)
            segment_metadata = {
                "semantic_name": semantic_name,
                "district_name": district_name,
                "degree": degree,
                "domain": domain.tolist(),
                "bspline_coefficients": int(curve.c.shape[0]),
            }
            source_segments = combined_metadata.get("segments")
            if isinstance(source_segments, dict):
                source_meta = source_segments.get(district_name) or source_segments.get(semantic_name)
                if isinstance(source_meta, dict):
                    segment_metadata["source_segment_metadata"] = source_meta
            curve_group.attrs["degree"] = degree
            curve_group.attrs["domain"] = domain
            curve_group.create_dataset("knots", data=np.asarray(curve.t, dtype=float))
            curve_group.create_dataset("control_points", data=np.asarray(curve.c, dtype=float))
            curve_group.create_dataset("sample_u", data=sample_u)
            curve_group.create_dataset("sample_xy", data=np.asarray(curve(sample_u), dtype=float))
            curve_group.create_dataset(
                "metadata_json",
                data=json.dumps(_as_jsonable(segment_metadata), indent=2),
                dtype=string_dtype,
            )
    return path


def write_stage_pickle_from_h5(input_h5: Path, output_pickle: Path) -> Path:
    """Write a temporary pickle bundle for package-local geometry stages."""

    output_pickle.parent.mkdir(parents=True, exist_ok=True)
    bundle = read_boundary_splines_h5(input_h5)
    with output_pickle.open("wb") as handle:
        pickle.dump(bundle, handle)
    return output_pickle
