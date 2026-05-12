"""Feature-point detection and boundary curve splitting."""

from __future__ import annotations

from typing import Any
import pickle

from .common import OutputPaths, curve_domain, curve_speed, write_json
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline
from scipy.optimize import minimize

def curvature(curve, u: np.ndarray) -> np.ndarray:
    d1 = curve.derivative(1)(u)
    d2 = curve.derivative(2)(u)
    denom = np.maximum(np.linalg.norm(d1, axis=1) ** 3, 1.0e-14)
    return (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]) / denom


def refine_scalar(seed: float, objective, bounds=(0.0, 1.0), radius=0.03) -> float:
    lo = max(bounds[0], seed - radius)
    hi = min(bounds[1], seed + radius)
    result = minimize(lambda x: float(objective(float(x[0]))), np.array([seed]), method="L-BFGS-B", bounds=[(lo, hi)])
    return float(result.x[0])


def find_feature_points(
    splines: dict[str, Any],
    *,
    inner_open_kind: str = "min_y",
    outer_curvature_kind: str = "positive",
    outer_peak_speed_floor_quantile: float = 0.05,
    restrict_outer_below_inner_open_point: bool = True,
    optimize_p4_equal_angle: bool = True,
) -> dict[str, dict[str, Any]]:
    grid = np.linspace(0.0, 1.0, 6000)

    k818 = np.abs(curvature(splines["d818"], grid))
    u_p1 = refine_scalar(float(grid[int(np.argmax(k818))]), lambda u: -abs(curvature(splines["d818"], np.array([u]))[0]))

    y813 = splines["d813"](grid)[:, 1]
    if inner_open_kind == "min_y":
        u_p2 = refine_scalar(float(grid[int(np.argmin(y813))]), lambda u: float(splines["d813"](u)[1]))
    elif inner_open_kind == "max_y":
        u_p2 = refine_scalar(float(grid[int(np.argmax(y813))]), lambda u: -float(splines["d813"](u)[1]))
    else:
        raise ValueError(f"unknown inner_open_kind: {inner_open_kind}")
    p2_xy = np.asarray(splines["d813"](u_p2), dtype=float)

    k817 = curvature(splines["d817"], grid)
    speed817 = curve_speed(splines["d817"], grid)
    finite_speed = speed817[np.isfinite(speed817)]
    speed_floor = float(np.quantile(finite_speed, outer_peak_speed_floor_quantile)) if finite_speed.size else 0.0
    valid_outer = speed817 >= speed_floor
    if restrict_outer_below_inner_open_point:
        valid_outer &= splines["d817"](grid)[:, 1] <= float(p2_xy[1])
    if outer_curvature_kind == "negative":
        local = np.flatnonzero((k817[1:-1] < k817[:-2]) & (k817[1:-1] < k817[2:]) & (k817[1:-1] < 0.0) & valid_outer[1:-1]) + 1
        candidates = np.array([idx for idx in np.argsort(k817) if valid_outer[idx] and k817[idx] < 0.0])[:50] if local.size < 2 else local[np.argsort(k817[local])]
        refine_objective = lambda x: curvature(splines["d817"], np.array([x]))[0]
    elif outer_curvature_kind == "positive":
        local = np.flatnonzero((k817[1:-1] > k817[:-2]) & (k817[1:-1] > k817[2:]) & (k817[1:-1] > 0.0) & valid_outer[1:-1]) + 1
        candidates = np.array([idx for idx in np.argsort(-k817) if valid_outer[idx] and k817[idx] > 0.0])[:50] if local.size < 2 else local[np.argsort(-k817[local])]
        refine_objective = lambda x: -curvature(splines["d817"], np.array([x]))[0]
    else:
        raise ValueError(f"unknown outer_curvature_kind: {outer_curvature_kind}")
    chosen = []
    for idx in candidates:
        u = float(grid[idx])
        if all(abs(u - prev) > 0.12 for prev in chosen):
            chosen.append(u)
        if len(chosen) == 2:
            break
    if len(chosen) < 2:
        raise RuntimeError(f"could not find two separated {outer_curvature_kind}-curvature extrema on d817")

    refined = []
    for u in chosen:
        def bounded_objective(x):
            xy = np.asarray(splines["d817"](x), dtype=float)
            speed = float(np.linalg.norm(splines["d817"].derivative(1)(x)))
            penalty = 0.0
            if speed < speed_floor:
                penalty += 1.0e6 * (speed_floor - speed) ** 2
            if restrict_outer_below_inner_open_point and xy[1] > p2_xy[1]:
                penalty += 1.0e6 * float(xy[1] - p2_xy[1]) ** 2
            return refine_objective(x) + penalty

        refined.append(refine_scalar(u, bounded_objective, radius=0.05))
    u_p3, u_p4 = sorted(refined)

    features = {
        "p1": {"curve": "d818", "kind": "max_abs_curvature", "u": u_p1, "xy": splines["d818"](u_p1)},
        "p2": {"curve": "d813", "kind": f"{inner_open_kind}_open_point", "u": u_p2, "xy": p2_xy},
        "p3": {"curve": "d817", "kind": f"{outer_curvature_kind}_curvature_extremum", "u": u_p3, "xy": splines["d817"](u_p3)},
        "p4": {"curve": "d817", "kind": f"{outer_curvature_kind}_curvature_extremum", "u": u_p4, "xy": splines["d817"](u_p4)},
    }

    p4_optimization = None
    if optimize_p4_equal_angle:
        p1 = np.asarray(features["p1"]["xy"], dtype=float)
        p2 = np.asarray(features["p2"]["xy"], dtype=float)
        p3 = np.asarray(features["p3"]["xy"], dtype=float)
        initial_u_p4 = float(features["p4"]["u"])

        def unit(v):
            norm = np.linalg.norm(v)
            return v / norm if norm > 1.0e-14 else v * 0.0

        def angle_objective(u):
            p4 = np.asarray(splines["d817"](float(u)), dtype=float)
            tangent = unit(np.asarray(splines["d817"].derivative(1)(float(u)), dtype=float))
            dot_14 = abs(float(np.dot(unit(p1 - p4), tangent)))
            dot_24 = abs(float(np.dot(unit(p2 - p4), tangent)))
            value = (dot_14 - dot_24) ** 2
            penalty = 0.0
            if restrict_outer_below_inner_open_point and p4[1] > p2[1]:
                penalty += 1.0e5 * float(p4[1] - p2[1]) ** 2
            # Keep the point on the same physical branch; this is a local
            # equal-angle correction, not a new feature search.
            penalty += 0.005 * ((float(u) - initial_u_p4) / 0.12) ** 2
            return value + penalty

        bounds = (max(u_p3 + 0.35, initial_u_p4 - 0.20), min(1.0, initial_u_p4 + 0.07))
        result = minimize(lambda x: angle_objective(float(x[0])), np.array([initial_u_p4]), method="L-BFGS-B", bounds=[bounds])
        optimized_u_p4 = float(result.x[0])
        if result.success and bounds[0] <= optimized_u_p4 <= bounds[1]:
            initial_xy = np.asarray(features["p4"]["xy"], dtype=float)
            optimized_xy = np.asarray(splines["d817"](optimized_u_p4), dtype=float)
            features["p4"] = {
                "curve": "d817",
                "kind": f"{outer_curvature_kind}_curvature_extremum_equal_angle_optimized",
                "u": optimized_u_p4,
                "xy": optimized_xy,
            }
            p4_optimization = {
                "enabled": True,
                "success": True,
                "initial_u": initial_u_p4,
                "optimized_u": optimized_u_p4,
                "initial_xy": initial_xy,
                "optimized_xy": optimized_xy,
                "bounds": bounds,
                "objective_initial": float(angle_objective(initial_u_p4)),
                "objective_optimized": float(angle_objective(optimized_u_p4)),
            }
        else:
            p4_optimization = {
                "enabled": True,
                "success": False,
                "initial_u": initial_u_p4,
                "bounds": bounds,
                "message": str(result.message),
            }
    metadata = {
        "outer_peak_speed_floor": speed_floor,
        "outer_peak_speed_floor_quantile": outer_peak_speed_floor_quantile,
        "outer_peak_restricted_below_inner_open_point": restrict_outer_below_inner_open_point,
        "p4_equal_angle_optimization": p4_optimization or {"enabled": False},
    }
    for info in features.values():
        info["x"] = float(info["xy"][0])
        info["y"] = float(info["xy"][1])
        info["xy"] = np.asarray(info["xy"], dtype=float)
    features["_metadata"] = metadata
    return features


def split_spline(source, start: float, end: float, n_samples: int = 100):
    us = np.linspace(start, end, n_samples)
    values = source(us)
    deriv = source.derivative(1)
    return make_interp_spline(us, values, k=min(3, n_samples - 1), bc_type=([(1, deriv(start))], [(1, deriv(end))]))


def split_periodic_spline(source, start: float, n_samples: int = 180):
    local_u = np.linspace(0.0, 1.0, n_samples)
    source_u = np.mod(start + local_u, 1.0)
    values = source(source_u)
    tangent = source.derivative(1)(start)
    values[-1] = values[0]
    return make_interp_spline(local_u, values, k=min(3, n_samples - 1), bc_type=([(1, tangent)], [(1, tangent)]))


def split_boundary_splines(splines: dict[str, Any], features: dict[str, dict[str, Any]], out: OutputPaths, make_plots: bool) -> dict[str, Any]:
    u_d818 = features["p1"]["u"]
    u_d813 = features["p2"]["u"]
    u_d817_left = features["p3"]["u"]
    u_d817_right = features["p4"]["u"]
    split = {
        "d813": split_periodic_spline(splines["d813"], u_d813),
        "d817_a": split_spline(splines["d817"], 0.0, u_d817_left),
        "d817_b": split_spline(splines["d817"], u_d817_left, u_d817_right),
        "d817_c": split_spline(splines["d817"], u_d817_right, 1.0),
        "d818_a": split_spline(splines["d818"], 0.0, u_d818),
        "d818_b": split_spline(splines["d818"], u_d818, 1.0),
        "d819_left": splines["d819_left"],
        "d819_right": splines["d819_right"],
    }
    domains = {
        "d813": [0.0, 1.0],
        "d817_a": [0.0, u_d817_left],
        "d817_b": [u_d817_left, u_d817_right],
        "d817_c": [u_d817_right, 1.0],
        "d818_a": [0.0, u_d818],
        "d818_b": [u_d818, 1.0],
        "d819_left": [0.0, 1.0],
        "d819_right": [0.0, 1.0],
    }
    feature_points = {name: value for name, value in features.items() if name.startswith("p")}
    metadata = {"features": feature_points, "feature_detection": features.get("_metadata", {}), "domains": domains}
    with out.split_stem.with_suffix(".pkl").open("wb") as handle:
        pickle.dump({"splines": split, "metadata": metadata}, handle)
    write_json(out.split_stem.with_suffix(".json"), metadata)
    np.savez(out.split_stem.with_suffix(".npz"), **{k: v(np.linspace(domains[k][0], domains[k][1], 500)) for k, v in split.items()})

    if make_plots:
        fig, ax = plt.subplots(figsize=(10, 10), dpi=180)
        for name, curve in split.items():
            u = np.linspace(domains[name][0], domains[name][1], 500)
            p = curve(u)
            ax.plot(p[:, 0], p[:, 1], lw=2.0, label=name)
        for name, info in feature_points.items():
            xy = info["xy"]
            ax.scatter([xy[0]], [xy[1]], s=42, c="gold", edgecolors="black", zorder=5)
            ax.text(xy[0], xy[1], name, fontsize=8)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.35)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out.split_stem.with_suffix(".png"))
        plt.close(fig)

    return {"splines": split, "metadata": metadata}

