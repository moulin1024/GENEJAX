"""Center CAD curve construction and optional optimized center-quad injection."""

from __future__ import annotations

from pathlib import Path
from typing import Any
import pickle

from .common import OutputPaths, line_bspline, quadratic_bezier_bspline, write_json
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import minimize

def nearest_intersection(curve_a, domain_a, curve_b, domain_b, samples=300) -> dict[str, Any]:
    ua = np.linspace(domain_a[0], domain_a[1], samples)
    ub = np.linspace(domain_b[0], domain_b[1], samples)
    pa = curve_a(ua)
    pb = curve_b(ub)
    d2 = np.sum((pa[:, None, :] - pb[None, :, :]) ** 2, axis=2)
    ia, ib = np.unravel_index(int(np.argmin(d2)), d2.shape)

    def objective(x):
        p = curve_a(float(x[0])) - curve_b(float(x[1]))
        return float(np.dot(p, p))

    result = minimize(
        objective,
        np.array([ua[ia], ub[ib]]),
        method="L-BFGS-B",
        bounds=[tuple(domain_a), tuple(domain_b)],
        options={"ftol": 1.0e-16, "gtol": 1.0e-12, "maxiter": 300},
    )
    u, v = map(float, result.x)
    xy = 0.5 * (curve_a(u) + curve_b(v))
    return {"u_a": u, "u_b": v, "xy": np.asarray(xy, dtype=float), "gap": float(np.sqrt(objective(result.x)))}


def reparameterize(source, u0: float, u1: float, n_samples: int = 180, start_point=None, end_point=None):
    t = np.linspace(0.0, 1.0, n_samples)
    u = u0 + (u1 - u0) * t
    values = source(u)
    if start_point is not None:
        values[0] = np.asarray(start_point, dtype=float)
    if end_point is not None:
        values[-1] = np.asarray(end_point, dtype=float)
    du_dt = u1 - u0
    return make_interp_spline(t, values, k=min(3, n_samples - 1), bc_type=([(1, source.derivative(1)(u0) * du_dt)], [(1, source.derivative(1)(u1) * du_dt)]))


def reverse_bspline(source, n_samples: int = 180):
    t = np.linspace(0.0, 1.0, n_samples)
    values = source(1.0 - t)
    return make_interp_spline(
        t,
        values,
        k=min(3, n_samples - 1),
        bc_type=([(1, -source.derivative(1)(1.0))], [(1, -source.derivative(1)(0.0))]),
    )


def build_cad_geometry(split_obj: dict[str, Any], features: dict[str, dict[str, Any]], out: OutputPaths, make_plots: bool) -> dict[str, Any]:
    source = split_obj["splines"]
    domains = split_obj["metadata"]["domains"]
    intersection_specs = {
        "i0": ("d819_left", "d817_a"),
        "i1": ("d819_left", "d818_a"),
        "i2": ("d818_b", "d819_right"),
        "i3": ("d819_right", "d817_c"),
    }
    intersections = {}
    for name, (a, b) in intersection_specs.items():
        intersections[name] = nearest_intersection(source[a], domains[a], source[b], domains[b])

    points = {
        "q0": intersections["i0"]["xy"],
        "q1": intersections["i1"]["xy"],
        "q2": features["p1"]["xy"],
        "q3": intersections["i2"]["xy"],
        "q4": intersections["i3"]["xy"],
        "q5": features["p4"]["xy"],
        "q6": features["p3"]["xy"],
        "q7": features["p2"]["xy"],
    }
    line_specs = {
        "L0": {"source": "d819_left", "u0": intersections["i0"]["u_a"], "u1": intersections["i1"]["u_a"], "start": "q0", "end": "q1"},
        "L1": {"source": "d818_a", "u0": intersections["i1"]["u_b"], "u1": domains["d818_a"][1], "start": "q1", "end": "q2"},
        "L2": {"source": "d818_b", "u0": domains["d818_b"][0], "u1": intersections["i2"]["u_a"], "start": "q2", "end": "q3"},
        "L3": {"source": "d819_right", "u0": intersections["i2"]["u_b"], "u1": intersections["i3"]["u_a"], "start": "q3", "end": "q4"},
        "L4": {"source": "d817_c", "u0": intersections["i3"]["u_b"], "u1": domains["d817_c"][0], "start": "q4", "end": "q5"},
        "L5": {"source": "d817_b", "u0": domains["d817_b"][1], "u1": domains["d817_b"][0], "start": "q5", "end": "q6"},
        "L6": {"source": "d817_a", "u0": domains["d817_a"][1], "u1": intersections["i0"]["u_b"], "start": "q6", "end": "q0"},
        "L7": {"source": "d813", "u0": 1.0, "u1": 0.0, "start": "q7", "end": "q7"},
        "L8": {"source": "line", "start": "q6", "end": "q2"},
        "L9": {"source": "line", "start": "q2", "end": "q5"},
        "L10": {"source": "line", "start": "q5", "end": "q7"},
        "L11": {"source": "line", "start": "q7", "end": "q6"},
    }
    curves, samples, curve_meta = {}, {}, {}
    for name, spec in line_specs.items():
        curves[name] = (
            line_bspline(points[spec["start"]], points[spec["end"]])
            if spec["source"] == "line"
            else reparameterize(
                source[spec["source"]],
                spec["u0"],
                spec["u1"],
                start_point=points[spec["start"]],
                end_point=points[spec["end"]],
            )
        )
        samples[name] = curves[name](np.linspace(0.0, 1.0, 500))
        curve_meta[name] = {**spec, "degree": int(curves[name].k), "coefficients": int(curves[name].c.shape[0])}

    metadata = {
        "format": "paccx_hypre.geometry.cad.v2",
        "points": {name: {"xy": xy} for name, xy in points.items()},
        "curves": curve_meta,
        "intersections": intersections,
    }
    with out.cad_stem.with_suffix(".pkl").open("wb") as handle:
        pickle.dump({"curves": curves, "points": points, "metadata": metadata}, handle)
    write_json(out.cad_stem.with_suffix(".json"), metadata)
    np.savez(out.cad_stem.with_suffix(".npz"), **samples, **points)

    if make_plots:
        fig, ax = plt.subplots(figsize=(10, 10), dpi=180)
        for name, p in samples.items():
            ax.plot(p[:, 0], p[:, 1], lw=2.0, label=name)
        for name, xy in points.items():
            ax.scatter([xy[0]], [xy[1]], s=42, c="gold", edgecolors="black", zorder=5)
            ax.text(xy[0], xy[1], f" {name}", fontsize=9)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.35)
        ax.legend(ncols=2)
        fig.tight_layout()
        fig.savefig(out.cad_stem.with_suffix(".png"))
        plt.close(fig)

    return {"curves": curves, "points": points, "metadata": metadata}


def load_center_quad_edges(path: Path) -> dict[str, Any]:
    """Load mouse-optimized center-quadrilateral Bezier edges."""
    import h5py

    edges: dict[str, Any] = {}
    metadata: dict[str, Any] = {"input": str(path), "edges": {}}
    with h5py.File(path, "r") as h5:
        h5_edges = h5["edges"]
        for name in ("C0", "C1", "C2", "C3"):
            group = h5_edges[name]
            start = np.asarray(group["start_xy"], dtype=float)
            control = np.asarray(group["control_xy"], dtype=float)
            end = np.asarray(group["end_xy"], dtype=float)
            edges[name] = quadratic_bezier_bspline(start, control, end)
            metadata["edges"][name] = {
                "start": start,
                "control": control,
                "end": end,
                "source": "center_quad_bent_edges",
            }
        if "metadata_json" in h5.attrs:
            metadata["source_metadata_json"] = h5.attrs["metadata_json"]
    return {"curves": edges, "metadata": metadata}


def apply_center_quad_edges(cad: dict[str, Any], center_quad_path: Path) -> dict[str, Any]:
    """Replace L8-L11 with optimized center-quadrilateral curve edges."""
    center = load_center_quad_edges(center_quad_path)
    replacements = {
        "C0": ("L8", "q6", "q2"),
        "C1": ("L9", "q2", "q5"),
        "C2": ("L10", "q5", "q7"),
        "C3": ("L11", "q7", "q6"),
    }
    tolerance = 5.0e-5
    for source_name, (target_name, start_name, end_name) in replacements.items():
        curve = center["curves"][source_name]
        start_error = float(np.linalg.norm(np.asarray(curve(0.0), dtype=float) - np.asarray(cad["points"][start_name], dtype=float)))
        end_error = float(np.linalg.norm(np.asarray(curve(1.0), dtype=float) - np.asarray(cad["points"][end_name], dtype=float)))
        if start_error > tolerance or end_error > tolerance:
            raise ValueError(
                f"{center_quad_path} edge {source_name} does not match {target_name}: "
                f"start error {start_error:.3e}, end error {end_error:.3e}"
            )
        cad["curves"][target_name] = curve
        cad["metadata"]["curves"][target_name] = {
            "source": "optimized_center_quad",
            "center_quad_edge": source_name,
            "center_quad_path": str(center_quad_path),
            "start": start_name,
            "end": end_name,
            "degree": int(curve.k),
            "coefficients": int(curve.c.shape[0]),
            "endpoint_check": {"start_error": start_error, "end_error": end_error},
        }
    cad["metadata"]["center_quad_override"] = center["metadata"]
    return center

