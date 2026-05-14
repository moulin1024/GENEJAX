#!/usr/bin/env python3
"""Generate GLL block meshes or Cartesian finite-difference grids."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from numpy.polynomial.legendre import Legendre
from scipy.interpolate import BSpline

_cache_root = Path(os.environ.get("PACCX_MPL_CACHE", tempfile.gettempdir())) / "paccx_mpl_cache"
(_cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.path import Path as MplPath

try:
    from .basis import differentiation_matrix
except ImportError:  # pragma: no cover - supports direct `python mesh/gll.py`
    from basis import differentiation_matrix


@dataclass(frozen=True)
class GLLRule:
    x: np.ndarray
    d: np.ndarray


def gll_rule(order: int) -> GLLRule:
    """Legendre-Gauss-Lobatto nodes and differentiation matrix on [0, 1]."""
    if order < 2:
        raise ValueError("--order must be >= 2")
    poly = Legendre.basis(order)
    x_ref = np.r_[-1.0, np.sort(poly.deriv().roots()), 1.0]
    return GLLRule(x=0.5 * (x_ref + 1.0), d=2.0 * differentiation_matrix(x_ref))


def uniform_rule(order: int) -> GLLRule:
    """Equispaced nodes and Lagrange differentiation matrix on [0, 1]."""
    if order < 2:
        raise ValueError("--order must be >= 2")
    x_ref = np.linspace(-1.0, 1.0, order + 1)
    return GLLRule(x=0.5 * (x_ref + 1.0), d=2.0 * differentiation_matrix(x_ref))


def node_rule(order: int, nodes: str) -> GLLRule:
    if nodes == "gll":
        return gll_rule(order)
    if nodes == "uniform":
        return uniform_rule(order)
    raise ValueError(f"unknown nodes: {nodes}")


def read_curve(group: h5py.Group) -> BSpline:
    return BSpline(
        np.asarray(group["knots"], dtype=float),
        np.asarray(group["control_points"], dtype=float),
        int(group.attrs["degree"]),
    )


def curve_domain_from_group(group: h5py.Group) -> tuple[float, float]:
    if "domain" in group.attrs:
        domain = np.asarray(group.attrs["domain"], dtype=float)
        return float(domain[0]), float(domain[1])
    degree = int(group.attrs["degree"])
    knots = np.asarray(group["knots"], dtype=float)
    return float(knots[degree]), float(knots[-degree - 1])


def sample_curve_group(group: h5py.Group, samples: int, *, reverse: bool = False) -> np.ndarray:
    curve = read_curve(group)
    u0, u1 = curve_domain_from_group(group)
    u = np.linspace(u0, u1, samples)
    if reverse:
        u = u[::-1]
    return np.asarray(curve(u), dtype=float)


def oriented_value(curve: BSpline, orientation: int, u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    return curve(u if orientation > 0 else 1.0 - u)


def oriented_arclength_value(curve: BSpline, orientation: int, u: np.ndarray, samples: int = 2001) -> np.ndarray:
    """Evaluate an oriented curve at normalized arc-length parameters."""
    u = np.asarray(u, dtype=float)
    dense_u = np.linspace(0.0, 1.0, samples)
    dense_xy = oriented_value(curve, orientation, dense_u)
    segment_lengths = np.linalg.norm(np.diff(dense_xy, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(segment_lengths)]
    if s[-1] <= 0.0:
        raise ValueError("zero-length spline side")
    s /= s[-1]
    return np.column_stack((
        np.interp(u, s, dense_xy[:, 0]),
        np.interp(u, s, dense_xy[:, 1]),
    ))


def read_sstruct_sides(h5: h5py.File, face: str) -> list[tuple[BSpline, int, str, str]]:
    sides: list[tuple[BSpline, int, str, str]] = []
    base = f"topology/faces/{face}/spline_face/sstruct_sides"
    if base not in h5:
        raise ValueError(f"partition does not contain {base}")
    for index in range(4):
        side = h5[f"{base}/side_{index}"]
        edge_name = str(side.attrs["edge"])
        curve = read_curve(h5[f"topology/edges/{edge_name}"])
        sides.append((curve, int(side.attrs["orientation"]), edge_name, str(side.attrs["side_name"])))
    return sides


def load_sstruct_sides(path: Path, face: str) -> list[tuple[BSpline, int, str, str]]:
    with h5py.File(path, "r") as h5:
        return read_sstruct_sides(h5, face)


def natural_face_key(face: str) -> tuple[str, int]:
    prefix = "".join(ch for ch in face if not ch.isdigit())
    suffix = "".join(ch for ch in face if ch.isdigit())
    return prefix, int(suffix or 0)


def list_faces(path: Path) -> list[str]:
    with h5py.File(path, "r") as h5:
        return sorted(h5["topology/faces"].keys(), key=natural_face_key)


def _close_polygon(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"expected polygon with shape (n, 2), got {points.shape}")
    if len(points) < 3:
        raise ValueError("polygon needs at least three points")
    if np.linalg.norm(points[0] - points[-1]) < 1.0e-12:
        return points
    return np.vstack((points, points[0]))


def polygon_area(points: np.ndarray) -> float:
    points = _close_polygon(points)
    return float(
        0.5 * np.sum(points[:-1, 0] * points[1:, 1] - points[1:, 0] * points[:-1, 1])
    )


def load_boundary_spline_area(
    path: Path,
    *,
    samples_per_curve: int = 2000,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build the plasma-domain area directly from the five boundary splines."""
    with h5py.File(path, "r") as h5:
        if "boundary_splines" not in h5:
            raise ValueError(f"{path} does not contain /boundary_splines")
        boundary = h5["boundary_splines"]
        required = ("d813", "d817", "d818", "d819_left", "d819_right")
        missing = [name for name in required if name not in boundary]
        if missing:
            raise ValueError(f"{path} is missing boundary spline groups: {missing}")
        outer_segments = [
            sample_curve_group(boundary["d817"], samples_per_curve),
            sample_curve_group(boundary["d819_right"], samples_per_curve, reverse=True),
            sample_curve_group(boundary["d818"], samples_per_curve, reverse=True),
            sample_curve_group(boundary["d819_left"], samples_per_curve, reverse=True),
        ]
        outer = _close_polygon(np.vstack([segment[:-1] for segment in outer_segments]))
        inner = _close_polygon(sample_curve_group(boundary["d813"], samples_per_curve))
    return {"boundary_outer": outer}, {"boundary_inner": inner}


def load_area_geometry(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], str]:
    """Load area include/exclude polygons from splines, public partition, or topology HDF5."""
    include: dict[str, np.ndarray] = {}
    exclude: dict[str, np.ndarray] = {}
    with h5py.File(path, "r") as h5:
        if "boundary_splines" in h5:
            pass
        elif "subfaces" in h5:
            for name in sorted(h5["subfaces"].keys(), key=natural_face_key):
                include[name] = _close_polygon(
                    np.asarray(h5[f"subfaces/{name}/polygon"], dtype=float)
                )
            return include, exclude, "subfaces"
        elif "topology/faces" in h5:
            for name in sorted(h5["topology/faces"].keys(), key=natural_face_key):
                face = h5[f"topology/faces/{name}"]
                if "boundary_sample_xy" not in face:
                    raise ValueError(f"topology face {name} does not contain boundary_sample_xy")
                include[name] = _close_polygon(np.asarray(face["boundary_sample_xy"], dtype=float))
            return include, exclude, "topology/faces"
        else:
            raise ValueError(f"{path} contains neither /boundary_splines, /subfaces, nor /topology/faces")
    include, exclude = load_boundary_spline_area(path)
    return include, exclude, "boundary_splines"


def _cartesian_dimensions(
    bounds: tuple[float, float, float, float],
    *,
    spacing: float | None,
    nx: int | None,
    ny: int | None,
) -> tuple[int, int]:
    xmin, ymin, xmax, ymax = bounds
    width = xmax - xmin
    height = ymax - ymin
    if width <= 0.0 or height <= 0.0:
        raise ValueError("partition area has empty bounding box")
    if spacing is not None:
        if spacing <= 0.0:
            raise ValueError("--cartesian-spacing must be positive")
        return max(1, int(np.ceil(width / spacing))), max(1, int(np.ceil(height / spacing)))
    if nx is None and ny is None:
        nx = 64
    if nx is None:
        if ny is None or ny <= 0:
            raise ValueError("--cartesian-ny must be positive")
        dx = height / ny
        nx = max(1, int(np.ceil(width / dx)))
    if ny is None:
        if nx <= 0:
            raise ValueError("--cartesian-nx must be positive")
        dx = width / nx
        ny = max(1, int(np.ceil(height / dx)))
    if nx <= 0 or ny <= 0:
        raise ValueError("cartesian grid dimensions must be positive")
    return int(nx), int(ny)


def cartesian_node_mask(
    include_polygons: dict[str, np.ndarray],
    exclude_polygons: dict[str, np.ndarray],
    x: np.ndarray,
    y: np.ndarray,
) -> np.ndarray:
    xx, yy = np.meshgrid(x, y, indexing="ij")
    points = np.column_stack((xx.ravel(), yy.ravel()))
    inside = np.zeros(points.shape[0], dtype=bool)
    for polygon in include_polygons.values():
        inside |= MplPath(polygon).contains_points(points, radius=1.0e-12)
    for polygon in exclude_polygons.values():
        inside &= ~MplPath(polygon).contains_points(points, radius=-1.0e-12)
    return inside.reshape(len(x), len(y))


def ghost_node_mask(active: np.ndarray, layers: int) -> np.ndarray:
    if layers < 0:
        raise ValueError("--ghost-layers must be non-negative")
    if layers == 0:
        return np.zeros_like(active, dtype=bool)
    padded = np.pad(active, layers, mode="constant", constant_values=False)
    expanded = np.zeros_like(active, dtype=bool)
    nx, ny = active.shape
    for di in range(-layers, layers + 1):
        for dj in range(-layers, layers + 1):
            expanded |= padded[
                layers + di : layers + di + nx,
                layers + dj : layers + dj + ny,
            ]
    return expanded & ~active


def build_cartesian_fd_grid(
    path: Path,
    *,
    spacing: float | None = None,
    nx: int | None = None,
    ny: int | None = None,
    ghost_layers: int = 1,
) -> dict[str, np.ndarray | dict]:
    include_polygons, exclude_polygons, area_source = load_area_geometry(path)
    points = np.concatenate(list(include_polygons.values()), axis=0)
    xmin, ymin = np.min(points, axis=0)
    xmax, ymax = np.max(points, axis=0)
    cell_nx, cell_ny = _cartesian_dimensions(
        (float(xmin), float(ymin), float(xmax), float(ymax)),
        spacing=spacing,
        nx=None if nx is None else max(1, nx - 1),
        ny=None if ny is None else max(1, ny - 1),
    )
    core_x = np.linspace(float(xmin), float(xmax), cell_nx + 1)
    core_y = np.linspace(float(ymin), float(ymax), cell_ny + 1)
    dx = float(core_x[1] - core_x[0])
    dy = float(core_y[1] - core_y[0])
    x = np.linspace(
        float(xmin) - ghost_layers * dx,
        float(xmax) + ghost_layers * dx,
        cell_nx + 1 + 2 * ghost_layers,
    )
    y = np.linspace(
        float(ymin) - ghost_layers * dy,
        float(ymax) + ghost_layers * dy,
        cell_ny + 1 + 2 * ghost_layers,
    )
    xx, yy = np.meshgrid(x, y, indexing="ij")
    active = cartesian_node_mask(include_polygons, exclude_polygons, x, y)
    if not np.any(active):
        raise ValueError("cartesian grid did not select any nodes inside the spline-defined area")
    ghost = ghost_node_mask(active, ghost_layers)
    computational = active | ghost
    metadata = {
        "mode": "cartesian_fd",
        "area_source": area_source,
        "nx": int(len(x)),
        "ny": int(len(y)),
        "dx": dx,
        "dy": dy,
        "requested_spacing": None if spacing is None else float(spacing),
        "ghost_layers": int(ghost_layers),
        "physical_xmin": float(xmin),
        "physical_xmax": float(xmax),
        "physical_ymin": float(ymin),
        "physical_ymax": float(ymax),
        "grid_xmin": float(x[0]),
        "grid_xmax": float(x[-1]),
        "grid_ymin": float(y[0]),
        "grid_ymax": float(y[-1]),
        "active_nodes": int(np.count_nonzero(active)),
        "ghost_nodes": int(np.count_nonzero(ghost)),
        "computational_nodes": int(np.count_nonzero(computational)),
        "total_nodes": int(active.size),
        "include_polygons": len(include_polygons),
        "exclude_polygons": len(exclude_polygons),
    }
    return {
        "x": x,
        "y": y,
        "xx": xx,
        "yy": yy,
        "active_mask": active,
        "ghost_mask": ghost,
        "computational_mask": computational,
        "include_polygons": include_polygons,
        "exclude_polygons": exclude_polygons,
        "metadata": metadata,
    }


def write_cartesian_grid_h5(path: Path, grid: dict[str, np.ndarray | dict], *, source: Path) -> None:
    metadata = dict(grid["metadata"])
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "genejax.cartesian_fd_grid.v1"
        h5.attrs["source_geometry"] = str(source)
        h5.attrs["mesh_mode"] = "cartesian_fd"
        h5.attrs["nx"] = metadata["nx"]
        h5.attrs["ny"] = metadata["ny"]
        h5.attrs["dx"] = metadata["dx"]
        h5.attrs["dy"] = metadata["dy"]
        h5.create_dataset("x", data=np.asarray(grid["x"]))
        h5.create_dataset("y", data=np.asarray(grid["y"]))
        h5.create_dataset("xx", data=np.asarray(grid["xx"]))
        h5.create_dataset("yy", data=np.asarray(grid["yy"]))
        h5.create_dataset("active_mask", data=np.asarray(grid["active_mask"], dtype=np.uint8))
        h5.create_dataset("ghost_mask", data=np.asarray(grid["ghost_mask"], dtype=np.uint8))
        h5.create_dataset("computational_mask", data=np.asarray(grid["computational_mask"], dtype=np.uint8))
        boundaries = h5.create_group("boundaries")
        for name, polygon in grid["include_polygons"].items():
            boundaries.create_dataset(f"include_{name}", data=np.asarray(polygon))
        for name, polygon in grid["exclude_polygons"].items():
            boundaries.create_dataset(f"exclude_{name}", data=np.asarray(polygon))
        h5.create_dataset("metadata_json", data=json.dumps(metadata, indent=2), dtype=h5py.string_dtype("utf-8"))


def plot_cartesian_grid(path: Path, grid: dict[str, np.ndarray | dict]) -> None:
    active = np.asarray(grid["active_mask"], dtype=bool)
    ghost = np.asarray(grid["ghost_mask"], dtype=bool)
    inactive = ~(active | ghost)
    xx = np.asarray(grid["xx"], dtype=float)
    yy = np.asarray(grid["yy"], dtype=float)
    fig, ax = plt.subplots(figsize=(8.0, 8.0), dpi=220, constrained_layout=True)
    ax.scatter(xx[inactive], yy[inactive], s=0.6, color="#d0d0d0", linewidths=0)
    ax.scatter(xx[ghost], yy[ghost], s=1.0, color="#ff7f0e", linewidths=0)
    ax.scatter(xx[active], yy[active], s=1.2, color="#1f77b4", linewidths=0)
    for polygon in grid["include_polygons"].values():
        ax.plot(polygon[:, 0], polygon[:, 1], color="#111111", lw=0.8)
    for polygon in grid["exclude_polygons"].values():
        ax.plot(polygon[:, 0], polygon[:, 1], color="#d62728", lw=0.8)
    metadata = grid["metadata"]
    ax.set_title(f"Cartesian FD grid {metadata['nx']} x {metadata['ny']}, ghosts={metadata['ghost_layers']}")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, lw=0.25, alpha=0.35)
    fig.savefig(path)
    plt.close(fig)


def harmonic_smooth(x: np.ndarray, y: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Solve a tensor-product harmonic map with fixed boundary GLL nodes."""
    n = x.shape[0]
    if n <= 2:
        return x.copy(), y.copy()
    d2 = d @ d
    interior = slice(1, -1)
    interior_d2 = d2[interior, interior]
    eye = np.eye(n - 2)
    matrix = np.kron(interior_d2, eye) + np.kron(eye, interior_d2)

    boundary_x = x.copy()
    boundary_y = y.copy()
    boundary_x[interior, interior] = 0.0
    boundary_y[interior, interior] = 0.0
    rhs_x = -(d2 @ boundary_x + boundary_x @ d2.T)[interior, interior].ravel()
    rhs_y = -(d2 @ boundary_y + boundary_y @ d2.T)[interior, interior].ravel()

    sol_x = np.linalg.solve(matrix, rhs_x).reshape(n - 2, n - 2)
    sol_y = np.linalg.solve(matrix, rhs_y).reshape(n - 2, n - 2)
    xs = x.copy()
    ys = y.copy()
    xs[interior, interior] = sol_x
    ys[interior, interior] = sol_y
    return xs, ys


def build_gll_mesh_from_sides(
    sides: list[tuple[BSpline, int, str, str]],
    rule: GLLRule,
    *,
    side_parameter: str = "arclength",
    smoothing: str = "harmonic",
    nodes: str = "gll",
) -> dict[str, np.ndarray | dict]:
    u = rule.x
    if side_parameter not in {"native", "arclength"}:
        raise ValueError(f"unknown side_parameter: {side_parameter}")
    if smoothing not in {"none", "harmonic"}:
        raise ValueError(f"unknown smoothing: {smoothing}")

    evaluator = oriented_value if side_parameter == "native" else oriented_arclength_value

    # The stored side order is the SStruct logical order [j_min, i_max, j_max, i_min].
    # Traversal remains the face-clockwise convention:
    # bottom: left->right, right: bottom->top, top: right->left, left: top->bottom.
    bottom = evaluator(sides[0][0], sides[0][1], u)
    right = evaluator(sides[1][0], sides[1][1], u)
    top = evaluator(sides[2][0], sides[2][1], 1.0 - u)
    left = evaluator(sides[3][0], sides[3][1], 1.0 - u)

    p00 = bottom[0]
    p10 = bottom[-1]
    p11 = right[-1]
    p01 = left[-1]
    xi, eta = np.meshgrid(u, u, indexing="ij")
    xy = (
        (1.0 - eta)[..., None] * bottom[:, None, :]
        + eta[..., None] * top[:, None, :]
        + (1.0 - xi)[..., None] * left[None, :, :]
        + xi[..., None] * right[None, :, :]
        - (
            ((1.0 - xi) * (1.0 - eta))[..., None] * p00
            + (xi * (1.0 - eta))[..., None] * p10
            + (xi * eta)[..., None] * p11
            + ((1.0 - xi) * eta)[..., None] * p01
        )
    )
    x = xy[:, :, 0]
    y = xy[:, :, 1]
    if smoothing == "harmonic":
        x, y = harmonic_smooth(x, y, rule.d)

    x_xi = rule.d @ x
    y_xi = rule.d @ y
    x_eta = x @ rule.d.T
    y_eta = y @ rule.d.T
    signed_jacobian = x_xi * y_eta - x_eta * y_xi
    jacobian = np.abs(signed_jacobian)
    tangent_xi = np.hypot(x_xi, y_xi)
    tangent_eta = np.hypot(x_eta, y_eta)
    aspect = np.maximum(tangent_xi, tangent_eta) / np.maximum(np.minimum(tangent_xi, tangent_eta), 1.0e-300)
    shear = np.abs(x_xi * x_eta + y_xi * y_eta) / np.maximum(tangent_xi * tangent_eta, 1.0e-300)

    corner_residuals = {
        "bottom_left": float(np.linalg.norm(bottom[0] - left[0])),
        "bottom_right": float(np.linalg.norm(bottom[-1] - right[0])),
        "top_right": float(np.linalg.norm(top[-1] - right[-1])),
        "top_left": float(np.linalg.norm(top[0] - left[-1])),
    }
    return {
        "x": x,
        "y": y,
        "signed_jacobian": signed_jacobian,
        "jacobian": jacobian,
        "aspect_ratio": aspect,
        "shear_cosine": shear,
        "corner_residuals": corner_residuals,
        "side_metadata": {
            f"side_{i}": {"edge": edge, "orientation": orientation, "side_name": name}
            for i, (_, orientation, edge, name) in enumerate(sides)
        },
        "mesh_options": {
            "nodes": nodes,
            "side_parameter": side_parameter,
            "smoothing": smoothing,
        },
    }


def build_gll_mesh(
    path: Path,
    face: str,
    order: int,
    *,
    side_parameter: str = "arclength",
    smoothing: str = "harmonic",
    nodes: str = "gll",
) -> dict[str, np.ndarray | dict]:
    rule = node_rule(order, nodes)
    sides = load_sstruct_sides(path, face)
    return build_gll_mesh_from_sides(sides, rule, side_parameter=side_parameter, smoothing=smoothing, nodes=nodes)


def write_h5(path: Path, mesh: dict[str, np.ndarray | dict], *, source: Path, face: str, order: int) -> None:
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "spectrax.single_face_gll_mesh.v1"
        h5.attrs["source_partition"] = str(source)
        h5.attrs["face"] = face
        h5.attrs["order"] = order
        for name in ("x", "y", "signed_jacobian", "jacobian", "aspect_ratio", "shear_cosine"):
            h5.create_dataset(name, data=np.asarray(mesh[name]))
        h5.create_dataset("metadata_json", data=json.dumps({
            "corner_residuals": mesh["corner_residuals"],
            "side_metadata": mesh["side_metadata"],
            "mesh_options": mesh["mesh_options"],
        }, indent=2), dtype=h5py.string_dtype("utf-8"))


def write_bundle_h5(
    path: Path,
    meshes: dict[str, dict[str, np.ndarray | dict]],
    *,
    source: Path,
    order: int,
    side_parameter: str,
    smoothing: str,
    extra_metadata: dict | None = None,
) -> None:
    with h5py.File(path, "w") as h5:
        h5.attrs["schema"] = "spectrax.gll_mesh_bundle.v1"
        h5.attrs["source_partition"] = str(source)
        h5.attrs["order"] = order
        h5.attrs["side_parameter"] = side_parameter
        h5.attrs["smoothing"] = smoothing
        sample_options = next(iter(meshes.values())).get("mesh_options", {}) if meshes else {}
        h5.attrs["mesh_mode"] = str(sample_options.get("mode", "curved"))
        h5.attrs["nodes"] = str(sample_options.get("nodes", "gll"))
        faces_group = h5.create_group("faces")
        face_summaries = {}
        for face, mesh in meshes.items():
            face_group = faces_group.create_group(face)
            for name in ("x", "y", "signed_jacobian", "jacobian", "aspect_ratio", "shear_cosine"):
                face_group.create_dataset(name, data=np.asarray(mesh[name]))
            summary = summarize(mesh)
            face_summaries[face] = summary
            face_group.create_dataset("metadata_json", data=json.dumps({
                "summary": summary,
                "corner_residuals": mesh["corner_residuals"],
                "side_metadata": mesh["side_metadata"],
                "mesh_options": mesh["mesh_options"],
            }, indent=2), dtype=h5py.string_dtype("utf-8"))
        h5.create_dataset("metadata_json", data=json.dumps({
            "faces": list(meshes.keys()),
            "summary": summarize_bundle(meshes),
            "face_summaries": face_summaries,
            **({"cartesian": extra_metadata} if extra_metadata is not None else {}),
        }, indent=2), dtype=h5py.string_dtype("utf-8"))


def plot_mesh(path: Path, mesh: dict[str, np.ndarray | dict], *, face: str, order: int) -> None:
    x = np.asarray(mesh["x"])
    y = np.asarray(mesh["y"])
    jac = np.asarray(mesh["jacobian"])
    aspect = np.asarray(mesh["aspect_ratio"])
    shear = np.asarray(mesh["shear_cosine"])

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 9.0), dpi=220, constrained_layout=True)
    ax = axes[0, 0]
    ax.plot(x.T, y.T, color="#222222", lw=0.8, alpha=0.85)
    ax.plot(x, y, color="#222222", lw=0.8, alpha=0.85)
    ax.scatter(x, y, s=9, color="#d62728", zorder=3)
    opts = mesh.get("mesh_options", {})
    ax.set_title(
        f"{face} {opts.get('nodes', 'gll')} mesh, p={order}\n"
        f"{opts.get('side_parameter', '')} + {opts.get('smoothing', '')}"
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, lw=0.25, alpha=0.45)

    def panel(ax, values: np.ndarray, title: str, *, log: bool = False) -> None:
        if log:
            positive = values[values > 0.0]
            norm = LogNorm(vmin=float(np.min(positive)), vmax=float(np.max(positive)))
            pc = ax.pcolormesh(x, y, values, shading="gouraud", cmap="viridis", norm=norm)
        else:
            pc = ax.pcolormesh(x, y, values, shading="gouraud", cmap="magma")
        ax.set_title(title)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.25, alpha=0.35)
        fig.colorbar(pc, ax=ax, format="%.2e")

    panel(axes[0, 1], jac, "|Jacobian|", log=True)
    panel(axes[1, 0], aspect, "aspect ratio")
    panel(axes[1, 1], shear, "shear cosine")
    fig.savefig(path)
    plt.close(fig)


def metric_high_mode_energy(values: np.ndarray) -> float:
    centered = values - float(np.mean(values))
    total = float(np.sum(centered * centered))
    if total <= 1.0e-300:
        return 0.0
    coeff = np.fft.rfft2(centered)
    power = np.abs(coeff) ** 2
    nx, ny = values.shape
    kx = np.fft.fftfreq(nx)[:, None]
    ky = np.fft.rfftfreq(ny)[None, :]
    high = (np.abs(kx) > 0.30) | (np.abs(ky) > 0.30)
    return float(np.sum(power[high]) / np.sum(power))


def gll_risk_metrics(mesh: dict[str, np.ndarray | dict]) -> dict[str, float]:
    x = np.asarray(mesh["x"])
    y = np.asarray(mesh["y"])
    order = x.shape[0] - 1
    d = gll_rule(order).d
    x_xi = d @ x
    y_xi = d @ y
    x_eta = x @ d.T
    y_eta = y @ d.T
    jac = np.abs(x_xi * y_eta - x_eta * y_xi)
    g11 = (x_eta * x_eta + y_eta * y_eta) / np.maximum(jac, 1.0e-300)
    g12 = -(x_xi * x_eta + y_xi * y_eta) / np.maximum(jac, 1.0e-300)
    g22 = (x_xi * x_xi + y_xi * y_xi) / np.maximum(jac, 1.0e-300)
    metric_cos = np.abs(g12 / np.sqrt(np.maximum(g11 * g22, 1.0e-300)))
    scaled_jac = 1.0 / np.sqrt(np.maximum(1.0 + (g12 * g12) / np.maximum(g11 * g22 - g12 * g12, 1.0e-300), 1.0))
    high_mode = max(
        metric_high_mode_energy(jac),
        metric_high_mode_energy(g11),
        metric_high_mode_energy(g12),
        metric_high_mode_energy(g22),
    )
    return {
        "min_scaled_jacobian": float(np.min(scaled_jac)),
        "max_metric_cosine": float(np.max(metric_cos)),
        "jacobian_ratio": float(np.max(jac) / np.min(jac)),
        "metric_high_mode_energy": high_mode,
    }


def gll_risk_score(metrics: dict[str, float], interface_ratio: float = 1.0) -> float:
    scaled_jacobian_penalty = max(0.0, 0.65 - metrics["min_scaled_jacobian"])
    return (
        2.0 * metrics["max_metric_cosine"]
        + 0.45 * np.log(max(metrics["jacobian_ratio"], 1.0))
        + 2.5 * metrics["metric_high_mode_energy"]
        + 2.0 * scaled_jacobian_penalty
        + 1.5 * max(0.0, interface_ratio - 2.0)
    )


def plot_bundle(path: Path, meshes: dict[str, dict[str, np.ndarray | dict]], *, order: int) -> None:
    jac_all = np.concatenate([np.asarray(mesh["jacobian"]).ravel() for mesh in meshes.values()])
    shear_all = np.concatenate([np.asarray(mesh["shear_cosine"]).ravel() for mesh in meshes.values()])
    positive_jac = jac_all[jac_all > 0.0]
    risk_by_face = {face: gll_risk_score(gll_risk_metrics(mesh)) for face, mesh in meshes.items()}

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 12.0), dpi=220, constrained_layout=True)
    mesh_ax, jac_ax, risk_ax, shear_ax = axes.ravel()
    sample_opts = next(iter(meshes.values())).get("mesh_options", {})
    nodes_label = sample_opts.get("nodes", "gll")
    mesh_ax.set_title(f"all-part {nodes_label} mesh, p={order}")
    jac_ax.set_title("|Jacobian|")
    risk_ax.set_title("SEM/GLL risk score")
    shear_ax.set_title("shear cosine")

    jac_norm = LogNorm(vmin=float(np.min(positive_jac)), vmax=float(np.max(positive_jac)))
    shear_vmin = float(np.percentile(shear_all, 1.0))
    shear_vmax = float(np.percentile(shear_all, 99.5))
    risk_vmin = float(min(risk_by_face.values()))
    risk_vmax = float(max(risk_by_face.values()))
    jac_pc = risk_pc = shear_pc = None

    for face, mesh in meshes.items():
        x = np.asarray(mesh["x"])
        y = np.asarray(mesh["y"])
        mesh_ax.plot(x.T, y.T, color="#222222", lw=0.35, alpha=0.85)
        mesh_ax.plot(x, y, color="#222222", lw=0.35, alpha=0.85)
        mesh_ax.text(
            float(np.mean(x)),
            float(np.mean(y)),
            face[1:],
            ha="center",
            va="center",
            fontsize=5.5,
            color="#d62728",
        )
        jac_pc = jac_ax.pcolormesh(x, y, np.asarray(mesh["jacobian"]), shading="gouraud", cmap="viridis", norm=jac_norm)
        risk_pc = risk_ax.pcolormesh(
            x,
            y,
            np.full_like(x, risk_by_face[face]),
            shading="gouraud",
            cmap="magma",
            vmin=risk_vmin,
            vmax=risk_vmax,
        )
        shear_pc = shear_ax.pcolormesh(
            x,
            y,
            np.asarray(mesh["shear_cosine"]),
            shading="gouraud",
            cmap="plasma",
            vmin=shear_vmin,
            vmax=shear_vmax,
        )

    for ax in axes.ravel():
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.25, alpha=0.35)
    if jac_pc is not None:
        fig.colorbar(jac_pc, ax=jac_ax, format="%.2e")
    if risk_pc is not None:
        fig.colorbar(risk_pc, ax=risk_ax, format="%.2e")
    if shear_pc is not None:
        fig.colorbar(shear_pc, ax=shear_ax, format="%.2e")
    fig.savefig(path)
    plt.close(fig)


def summarize(mesh: dict[str, np.ndarray | dict]) -> dict[str, float | dict]:
    out: dict[str, float | dict] = {"corner_residuals": mesh["corner_residuals"]}
    for name in ("signed_jacobian", "jacobian", "aspect_ratio", "shear_cosine"):
        values = np.asarray(mesh[name])
        out[name] = {
            "min": float(np.min(values)),
            "p50": float(np.percentile(values, 50.0)),
            "p95": float(np.percentile(values, 95.0)),
            "max": float(np.max(values)),
        }
    return out


def summarize_bundle(meshes: dict[str, dict[str, np.ndarray | dict]]) -> dict[str, dict[str, float | str | int]]:
    summary: dict[str, dict[str, float | str | int]] = {}
    for name in ("jacobian", "aspect_ratio", "shear_cosine"):
        values_by_face = {face: np.asarray(mesh[name]) for face, mesh in meshes.items()}
        values = np.concatenate([value.ravel() for value in values_by_face.values()])
        if name == "jacobian":
            worst_face = min(values_by_face, key=lambda face: float(np.min(values_by_face[face])))
        else:
            worst_face = max(values_by_face, key=lambda face: float(np.max(values_by_face[face])))
        summary[name] = {
            "min": float(np.min(values)),
            "p50": float(np.percentile(values, 50.0)),
            "p95": float(np.percentile(values, 95.0)),
            "max": float(np.max(values)),
            "worst_face": worst_face,
        }

    mixed = []
    for face, mesh in meshes.items():
        signed = np.asarray(mesh["signed_jacobian"])
        if float(np.min(signed)) < 0.0 < float(np.max(signed)):
            mixed.append(face)
    summary["orientation"] = {"mixed_signed_jacobian_faces": len(mixed), "faces": ",".join(mixed)}
    return summary


def load_cli_config(path: Path) -> dict:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"{path} must contain a JSON object")
    aliases = {
        "cartesian_spacing": "cartesian_spacing",
        "spacing": "cartesian_spacing",
        "input_splines": "input_splines",
        "input-splines": "input_splines",
        "ghost_layers": "ghost_layers",
        "ghost-layers": "ghost_layers",
        "output_h5": "output_h5",
        "output-h5": "output_h5",
        "side_parameter": "side_parameter",
        "side-parameter": "side_parameter",
    }
    path_keys = {"partition", "input_splines", "output_h5", "plot"}
    config = {}
    for key, value in raw.items():
        normalized = aliases.get(key, key.replace("-", "_"))
        if normalized in path_keys and value is not None:
            config[normalized] = Path(value)
        else:
            config[normalized] = value
    return config


def main() -> None:
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=Path, help="JSON mesh configuration file.")
    pre_args, _ = pre_parser.parse_known_args()

    parser = argparse.ArgumentParser(description=__doc__, parents=[pre_parser])
    parser.add_argument("--partition", type=Path, help="Partition HDF5 path.")
    parser.add_argument("--input-splines", type=Path, help="Boundary spline HDF5 path for --mode cartesian.")
    parser.add_argument(
        "--mode",
        choices=("curved", "cartesian"),
        default="curved",
        help="curved uses per-face spline sides; cartesian writes a finite-difference grid and domain mask.",
    )
    parser.add_argument("--face", default="F9")
    parser.add_argument("--all", action="store_true", help="generate GLL meshes for every face in the partition")
    parser.add_argument("--order", type=int, default=10)
    parser.add_argument("--side-parameter", choices=("native", "arclength"), default="arclength")
    parser.add_argument("--smoothing", choices=("none", "harmonic"), default="harmonic")
    parser.add_argument(
        "--nodes",
        choices=("gll", "uniform"),
        default="gll",
        help="Reference-element node distribution: GLL (default) or equispaced.",
    )
    parser.add_argument(
        "--spacing",
        "--cartesian-spacing",
        dest="cartesian_spacing",
        type=float,
        help="Target Cartesian grid spacing for --mode cartesian.",
    )
    parser.add_argument(
        "--ghost-layers",
        type=int,
        choices=(0, 1, 2),
        default=1,
        help="Number of inactive ghost-node layers around the physical FD domain.",
    )
    parser.add_argument("--output-h5", type=Path)
    parser.add_argument("--plot", type=Path)
    if pre_args.config is not None:
        parser.set_defaults(**load_cli_config(pre_args.config))
    args = parser.parse_args()

    source_path = args.input_splines or args.partition
    if source_path is None:
        parser.error("pass --partition, or pass --input-splines with --mode cartesian")
    if args.mode == "curved" and args.partition is None:
        parser.error("--mode curved requires --partition")

    suffix = f"{args.nodes}_{args.side_parameter}_{args.smoothing}"
    if args.mode == "cartesian":
        if args.cartesian_spacing is None:
            parser.error("--mode cartesian requires --spacing")
        grid = build_cartesian_fd_grid(
            source_path,
            spacing=args.cartesian_spacing,
            ghost_layers=args.ghost_layers,
        )
        cartesian_metadata = grid["metadata"]
        grid_suffix = f"spacing{args.cartesian_spacing:.4g}_ghost{args.ghost_layers}"
        output_h5 = args.output_h5 or Path(f"cartesian_fd_grid_{grid_suffix}.h5")
        plot_path = args.plot or Path(f"cartesian_fd_grid_{grid_suffix}.png")
        write_cartesian_grid_h5(output_h5, grid, source=source_path)
        plot_cartesian_grid(plot_path, grid)
        print(json.dumps({
            "grid": str(output_h5),
            "plot": str(plot_path),
            "cartesian": cartesian_metadata,
        }, indent=2))
        return

    if args.all:
        rule = node_rule(args.order, args.nodes)
        with h5py.File(args.partition, "r") as h5:
            faces = sorted(h5["topology/faces"].keys(), key=natural_face_key)
            meshes = {
                face: build_gll_mesh_from_sides(
                    read_sstruct_sides(h5, face),
                    rule,
                    side_parameter=args.side_parameter,
                    smoothing=args.smoothing,
                    nodes=args.nodes,
                )
                for face in faces
            }
        output_h5 = args.output_h5 or args.partition.with_name(f"gll_mesh_p{args.order}_{suffix}.h5")
        plot_path = args.plot or args.partition.with_name(f"gll_mesh_p{args.order}_{suffix}_quality.png")
        write_bundle_h5(
            output_h5,
            meshes,
            source=args.partition,
            order=args.order,
            side_parameter=args.side_parameter,
            smoothing=args.smoothing,
        )
        plot_bundle(plot_path, meshes, order=args.order)
        print(json.dumps({
            "mesh": str(output_h5),
            "plot": str(plot_path),
            "summary": summarize_bundle(meshes),
        }, indent=2))
        return

    mesh = build_gll_mesh(
        args.partition,
        args.face,
        args.order,
        side_parameter=args.side_parameter,
        smoothing=args.smoothing,
        nodes=args.nodes,
    )
    output_h5 = args.output_h5 or args.partition.with_name(f"{args.face.lower()}_gll_p{args.order}_{suffix}.h5")
    plot_path = args.plot or args.partition.with_name(f"{args.face.lower()}_gll_p{args.order}_{suffix}_quality.png")
    write_h5(output_h5, mesh, source=args.partition, face=args.face, order=args.order)
    plot_mesh(plot_path, mesh, face=args.face, order=args.order)
    print(json.dumps({
        "mesh": str(output_h5),
        "plot": str(plot_path),
        "summary": summarize(mesh),
    }, indent=2))


if __name__ == "__main__":
    main()
