"""Boundary point loading and initial B-spline reconstruction."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import pickle

from .common import (
    DISTRICT_TO_SEMANTIC_NAMES,
    SEMANTIC_TO_DISTRICT_NAMES,
    TARGET_DISTRICTS,
    OutputPaths,
    clean_path,
    curve_domain,
    nearest_neighbor_path,
    snap,
    sort_by_angle_gap,
    sort_by_x,
    write_json,
)
import matplotlib.pyplot as plt
import netCDF4
import numpy as np
from scipy.interpolate import BSpline, splprep

def load_boundary(input_path: Path, level: int = 1) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    group_name = f"mesh_lvl_{level:03d}"
    with netCDF4.Dataset(input_path, "r") as ds:
        group = ds.groups[group_name]
        boundary = group.variables["boundary_indices"][:].astype(np.int64)
        cart_i = group.variables["cart_i"][boundary]
        cart_j = group.variables["cart_j"][boundary]
        district = group.variables["district"][boundary].astype(np.int64)
        xmin = float(group.getncattr("xmin"))
        ymin = float(group.getncattr("ymin"))
        spacing = float(group.getncattr("spacing_c"))
        attrs = {
            "group": group_name,
            "level": int(group.getncattr("lvl")),
            "lvst": int(group.getncattr("lvst")),
            "spacing": spacing,
            "boundary_points": int(boundary.size),
        }
    x = xmin + cart_i * spacing
    y = ymin + cart_j * spacing
    return np.column_stack((x, y)), district, attrs


def make_smooth_bspline(points: np.ndarray, *, smoothing: float, closed: bool = False, degree: int = 3):
    points = clean_path(points)
    k = min(degree, points.shape[0] - 1)
    if closed:
        tck, _ = splprep([points[:, 0], points[:, 1]], s=smoothing, per=True, k=k)
        t, coeffs, degree = tck
        return BSpline(t, np.column_stack(coeffs), degree, extrapolate="periodic"), points
    weights = np.ones(points.shape[0])
    weights[0] = 1.0e6
    weights[-1] = 1.0e6
    tck, _ = splprep([points[:, 0], points[:, 1]], w=weights, s=smoothing, per=False, k=k)
    t, coeffs, degree = tck
    return BSpline(t, np.column_stack(coeffs), degree), points


def build_boundary_splines(input_path: Path, level: int, out: OutputPaths, make_plots: bool) -> dict[str, Any]:
    points, district, attrs = load_boundary(input_path, level)
    by_district = {label: points[district == label] for label in TARGET_DISTRICTS}
    missing = [label for label, pts in by_district.items() if pts.size == 0]
    if missing:
        raise ValueError(f"missing boundary districts: {missing}")

    d819_left_raw = by_district[819][by_district[819][:, 0] < 0.8]
    d819_right_raw = by_district[819][by_district[819][:, 0] >= 0.8]
    d819_left = sort_by_x(d819_left_raw)
    d818 = sort_by_x(by_district[818])
    d819_right = sort_by_x(d819_right_raw)

    d817 = nearest_neighbor_path(by_district[817], d819_left[0])
    if np.linalg.norm(d817[-1] - d819_right[-1]) > np.linalg.norm(d817[0] - d819_right[-1]):
        d817 = d817[::-1]
    d817 = snap(d817, start=d819_left[0], end=d819_right[-1])
    d819_left = snap(d819_left, start=d817[0], end=d818[0])
    d818 = snap(d818, start=d819_left[-1], end=d819_right[0])
    d819_right = snap(d819_right, start=d818[-1], end=d817[-1])
    d813 = sort_by_angle_gap(by_district[813], center=(0.95, -0.02))

    raw_paths = {"d813": d813, "d817": d817, "d818": d818, "d819_left": d819_left, "d819_right": d819_right}
    smoothing = {"d813": 5.0e-4, "d817": 2.0e-3, "d818": 2.0e-4, "d819_left": 5.0e-5, "d819_right": 1.0e-5}
    degrees = {"d813": 3, "d817": 3, "d818": 3, "d819_left": 2, "d819_right": 3}
    splines, controls, samples = {}, {}, {}
    u = np.linspace(0.0, 1.0, 500)
    for name, path in raw_paths.items():
        splines[name], controls[name] = make_smooth_bspline(
            path,
            smoothing=smoothing[name],
            closed=name == "d813",
            degree=degrees[name],
        )
        samples[name] = splines[name](u)

    metadata = {
        "input": str(input_path),
        "mesh": attrs,
        "districts": {"d813": 813, "d817": 817, "d818": 818, "d819_left": 819, "d819_right": 819},
        "notes": [
            "d819 is split at x = 0.8 into two disconnected pieces.",
            "d813 is fitted as a closed periodic B-spline.",
            "Splines are smooth approximations, not exact interpolants through all grid boundary points.",
        ],
        "segments": {},
    }
    for name, curve in splines.items():
        metadata["segments"][name] = {
            "raw_points": int(controls[name].shape[0]),
            "bspline_coefficients": int(curve.c.shape[0]),
            "start": curve(0.0).tolist(),
            "end": curve(1.0).tolist(),
            "degree": int(curve.k),
            "requested_degree": degrees[name],
            "smoothing": smoothing[name],
            "closed": name == "d813",
        }

    with (out.boundary_stem.with_suffix(".pkl")).open("wb") as handle:
        pickle.dump({"splines": splines, "metadata": metadata}, handle)
    write_json(out.boundary_stem.with_suffix(".json"), metadata)
    np.savez(out.boundary_stem.with_suffix(".npz"), **samples)

    if make_plots:
        fig, ax = plt.subplots(figsize=(10, 10), dpi=180)
        for label in sorted(set(district.astype(int))):
            mask = district == label
            ax.scatter(points[mask, 0], points[mask, 1], s=0.8 if label in TARGET_DISTRICTS else 0.35, alpha=0.65, linewidths=0)
        colors = {"d813": "#d62728", "d817": "#1f77b4", "d818": "#2ca02c", "d819_left": "#111111", "d819_right": "#111111"}
        for name, values in samples.items():
            ax.plot(values[:, 0], values[:, 1], color=colors[name], lw=2.0, label=name)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.35)
        ax.legend()
        ax.set_title("district boundary B-splines")
        fig.tight_layout()
        fig.savefig(out.boundary_stem.with_suffix(".png"))
        plt.close(fig)

    return {"splines": splines, "metadata": metadata, "raw_points": points, "district": district}


def load_initial_splines(input_path: Path, out: OutputPaths, make_plots: bool) -> dict[str, Any]:
    """Load an existing five-curve spline bundle as the pipeline starting point."""
    with input_path.open("rb") as handle:
        source = pickle.load(handle)
    source_splines = source["splines"]

    if all(name in source_splines for name in SEMANTIC_TO_DISTRICT_NAMES):
        splines = {district: source_splines[semantic] for semantic, district in SEMANTIC_TO_DISTRICT_NAMES.items()}
        source_names = dict(SEMANTIC_TO_DISTRICT_NAMES)
    elif all(name in source_splines for name in DISTRICT_TO_SEMANTIC_NAMES):
        splines = {name: source_splines[name] for name in DISTRICT_TO_SEMANTIC_NAMES}
        source_names = {name: name for name in splines}
    else:
        required = sorted(SEMANTIC_TO_DISTRICT_NAMES)
        raise ValueError(f"{input_path} must contain either semantic spline names {required} or district-style names")

    u = np.linspace(0.0, 1.0, 500)
    samples = {name: curve(u) for name, curve in splines.items()}
    metadata = {
        "input": str(input_path),
        "source_metadata": source.get("metadata", {}),
        "name_map": {
            "semantic_to_internal": SEMANTIC_TO_DISTRICT_NAMES,
            "internal_to_semantic": DISTRICT_TO_SEMANTIC_NAMES,
            "loaded_source_names": source_names,
        },
        "notes": [
            "Boundary splines were loaded directly and not refitted from NetCDF boundary point clouds.",
            "The loaded bundle is expected to be in the y-flipped coordinate system.",
            "The inner periodic curve opening point is selected from minimum y after the flip.",
        ],
        "segments": {},
    }
    for name, curve in splines.items():
        values = samples[name]
        metadata["segments"][name] = {
            "semantic_name": DISTRICT_TO_SEMANTIC_NAMES[name],
            "bspline_coefficients": int(curve.c.shape[0]),
            "start": values[0].tolist(),
            "end": values[-1].tolist(),
            "degree": int(curve.k),
            "closed": name == "d813",
            "domain": list(curve_domain(curve)),
        }

    with (out.boundary_stem.with_suffix(".pkl")).open("wb") as handle:
        pickle.dump({"splines": splines, "metadata": metadata}, handle)
    write_json(out.boundary_stem.with_suffix(".json"), metadata)
    np.savez(out.boundary_stem.with_suffix(".npz"), **samples)

    if make_plots:
        fig, ax = plt.subplots(figsize=(10, 10), dpi=180)
        colors = {"d813": "#d62728", "d817": "#1f77b4", "d818": "#2ca02c", "d819_left": "#111111", "d819_right": "#111111"}
        for name, values in samples.items():
            label = f"{name} ({DISTRICT_TO_SEMANTIC_NAMES[name]})"
            ax.plot(values[:, 0], values[:, 1], color=colors[name], lw=2.0, label=label)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.35)
        ax.legend()
        ax.set_title("loaded initial boundary B-splines")
        fig.tight_layout()
        fig.savefig(out.boundary_stem.with_suffix(".png"))
        plt.close(fig)

    return {"splines": splines, "metadata": metadata}

