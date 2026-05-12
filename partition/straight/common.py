"""Common constants and curve utilities for straight-cut partitioning."""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_cache_root = Path(os.environ.get("SPECTRAX_MPL_CACHE", tempfile.gettempdir())) / "spectrax_mpl_cache"
(_cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg" / "fontconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

from scipy.interpolate import BSpline, make_interp_spline

TARGET_DISTRICTS = (813, 817, 818, 819)
SEMANTIC_TO_DISTRICT_NAMES = {
    "inner": "d813",
    "outer": "d817",
    "bottom": "d818",
    "divertor_left": "d819_left",
    "divertor_right": "d819_right",
}
DISTRICT_TO_SEMANTIC_NAMES = {value: key for key, value in SEMANTIC_TO_DISTRICT_NAMES.items()}


@dataclass
class OutputPaths:
    output_dir: Path

    @property
    def boundary_stem(self) -> Path:
        return self.output_dir / "boundary_splines"

    @property
    def split_stem(self) -> Path:
        return self.output_dir / "boundary_splines_split"

    @property
    def cad_stem(self) -> Path:
        return self.output_dir / "cad_geometry"

    @property
    def quads_stem(self) -> Path:
        return self.output_dir / "l5_l7_quads"

    @property
    def faces_stem(self) -> Path:
        return self.output_dir / "faces_16"


def as_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {k: as_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [as_jsonable(v) for v in value]
    return value


def write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(as_jsonable(obj), indent=2), encoding="utf-8")


def curve_domain(curve) -> tuple[float, float]:
    return float(curve.t[curve.k]), float(curve.t[-curve.k - 1])


def evaluate_unit(curve, u: np.ndarray | float):
    u0, u1 = curve_domain(curve)
    return curve(u0 + (u1 - u0) * np.asarray(u))


def derivative_unit(curve, order: int, u: np.ndarray | float):
    u0, u1 = curve_domain(curve)
    scale = (u1 - u0) ** order
    return curve.derivative(order)(u0 + (u1 - u0) * np.asarray(u)) * scale


def curve_speed(curve, u: np.ndarray) -> np.ndarray:
    return np.linalg.norm(curve.derivative(1)(u), axis=1)


def unique_points(points: np.ndarray) -> np.ndarray:
    _, keep = np.unique(points, axis=0, return_index=True)
    return points[np.sort(keep)]


def clean_path(points: np.ndarray) -> np.ndarray:
    points = unique_points(points)
    keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 0]
    return points[keep]


def nearest_neighbor_path(points: np.ndarray, start: np.ndarray) -> np.ndarray:
    points = unique_points(points)
    unused = np.ones(points.shape[0], dtype=bool)
    current = int(np.argmin(np.sum((points - start) ** 2, axis=1)))
    order = []
    for _ in range(points.shape[0]):
        order.append(current)
        unused[current] = False
        remaining = np.flatnonzero(unused)
        if remaining.size == 0:
            break
        distances = np.sum((points[remaining] - points[current]) ** 2, axis=1)
        current = int(remaining[np.argmin(distances)])
    return points[np.array(order)]


def sort_by_x(points: np.ndarray) -> np.ndarray:
    points = unique_points(points)
    return points[np.argsort(points[:, 0], kind="mergesort")]


def sort_by_angle_gap(points: np.ndarray, center: tuple[float, float]) -> np.ndarray:
    points = unique_points(points)
    center_array = np.asarray(center)
    angle = np.mod(np.arctan2(points[:, 1] - center_array[1], points[:, 0] - center_array[0]), 2.0 * np.pi)
    order = np.argsort(angle, kind="mergesort")
    sorted_angle = angle[order]
    gaps = np.diff(np.r_[sorted_angle, sorted_angle[0] + 2.0 * np.pi])
    split = int(np.argmax(gaps))
    return points[order[np.r_[np.arange(split + 1, order.size), np.arange(0, split + 1)]]]


def snap(path: np.ndarray, start=None, end=None) -> np.ndarray:
    path = path.copy()
    if start is not None:
        path[0] = start
    if end is not None:
        path[-1] = end
    return path


def line_bspline(start: np.ndarray, end: np.ndarray):
    return make_interp_spline(np.array([0.0, 1.0]), np.vstack((start, end)), k=1)


def quadratic_bezier_bspline(start: np.ndarray, control: np.ndarray, end: np.ndarray):
    """Represent one quadratic Bezier edge as an equivalent clamped B-spline."""
    knots = np.array([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=float)
    coeffs = np.vstack((start, control, end)).astype(float)
    return BSpline(knots, coeffs, 2)


def signed_area(points: np.ndarray) -> float:
    return float(0.5 * np.sum(points[:, 0] * np.roll(points[:, 1], -1) - np.roll(points[:, 0], -1) * points[:, 1]))


def natural_face_key(name: str) -> tuple[int, str]:
    if name.startswith("F") and name[1:].isdigit():
        return int(name[1:]), name
    return 10**9, name

