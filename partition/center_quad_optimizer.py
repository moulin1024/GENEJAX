#!/usr/bin/env python3
"""Optimize center-quadrilateral curved edges for the straight partition.

The optimizer reads a generated ``partition.h5`` geometry bundle, bends the
four center-quadrilateral interface edges with quadratic curves, evaluates a
GLL Gordon-Hall grid on the center face plus its four neighbors, and writes the
result in the ``center_quad_edges.h5`` format consumed directly by
``spectrax.partition``.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from numpy.polynomial.legendre import Legendre
from scipy.interpolate import BSpline

_cache_root = Path(os.environ.get("SPECTRAX_MPL_CACHE", tempfile.gettempdir())) / "spectrax_mpl_cache"
(_cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
(_cache_root / "xdg" / "fontconfig").mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_cache_root / "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", str(_cache_root / "xdg"))

import matplotlib.pyplot as plt  # noqa: E402

from .config import repo_root


CENTER_FACE = "F8"
CENTER_EDGE_NAMES = ("E4", "E13", "E49", "E26")
CENTER_EDGE_TO_C = {
    "E4": ("C0", "q6", "q2", 1),
    "E13": ("C1", "q2", "q5", 1),
    "E49": ("C2", "q5", "q7", 1),
    "E26": ("C3", "q7", "q6", -1),
}


@dataclass(frozen=True)
class GLLRule:
    x: np.ndarray
    w: np.ndarray
    d: np.ndarray


@dataclass
class Block:
    x: np.ndarray
    y: np.ndarray
    jacobian: np.ndarray
    g11: np.ndarray
    g12: np.ndarray
    g22: np.ndarray


@dataclass
class Quality:
    objective: float
    min_jacobian: float
    jacobian_ratio: float
    max_metric_cosine: float
    mean_metric_cosine: float
    max_aspect: float
    min_angle_sin: float
    penalty: float


def differentiation_matrix(nodes: np.ndarray) -> np.ndarray:
    nodes = np.asarray(nodes, dtype=float)
    bary = np.empty_like(nodes)
    for j, xj in enumerate(nodes):
        bary[j] = 1.0 / np.prod(xj - np.delete(nodes, j))
    d = np.empty((nodes.size, nodes.size), dtype=float)
    for i, xi in enumerate(nodes):
        for j, xj in enumerate(nodes):
            d[i, j] = 0.0 if i == j else bary[j] / (bary[i] * (xi - xj))
        d[i, i] = -np.sum(d[i, np.arange(nodes.size) != i])
    return d


def read_json_dataset(group: h5py.Group, name: str) -> dict[str, Any]:
    value = group[name][()]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    return json.loads(value)


def read_curve(group: h5py.Group) -> BSpline:
    return BSpline(
        np.asarray(group["knots"], dtype=float),
        np.asarray(group["control_points"], dtype=float),
        int(group.attrs["degree"]),
    )


def gll_rule(order: int) -> GLLRule:
    if order < 2:
        raise ValueError("order must be >= 2")
    poly = Legendre.basis(order)
    x_ref = np.r_[-1.0, np.sort(poly.deriv().roots()), 1.0]
    pvals = poly(x_ref)
    w_ref = 2.0 / (order * (order + 1) * pvals**2)
    return GLLRule(x=0.5 * (x_ref + 1.0), w=0.5 * w_ref, d=2.0 * differentiation_matrix(x_ref))


def oriented_curve_value(curve: BSpline, orientation: int, u: np.ndarray) -> np.ndarray:
    u = np.asarray(u, dtype=float)
    return np.asarray(curve(u if orientation > 0 else 1.0 - u), dtype=float)


def face_tfi_xy(edges: list[tuple[BSpline, int, str]], xi: np.ndarray, eta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bottom = oriented_curve_value(edges[0][0], edges[0][1], xi)
    right = oriented_curve_value(edges[1][0], edges[1][1], eta)
    top = oriented_curve_value(edges[2][0], edges[2][1], 1.0 - xi)
    left = oriented_curve_value(edges[3][0], edges[3][1], 1.0 - eta)
    p00 = oriented_curve_value(edges[0][0], edges[0][1], np.asarray([0.0]))[0]
    p10 = oriented_curve_value(edges[0][0], edges[0][1], np.asarray([1.0]))[0]
    p11 = oriented_curve_value(edges[1][0], edges[1][1], np.asarray([1.0]))[0]
    p01 = oriented_curve_value(edges[3][0], edges[3][1], np.asarray([0.0]))[0]
    XI, ETA = np.meshgrid(xi, eta, indexing="ij")
    xy = (
        (1.0 - ETA)[..., None] * bottom[:, None, :]
        + ETA[..., None] * top[:, None, :]
        + (1.0 - XI)[..., None] * left[None, :, :]
        + XI[..., None] * right[None, :, :]
        - (
            ((1.0 - XI) * (1.0 - ETA))[..., None] * p00
            + (XI * (1.0 - ETA))[..., None] * p10
            + (XI * ETA)[..., None] * p11
            + ((1.0 - XI) * ETA)[..., None] * p01
        )
    )
    return xy[:, :, 0], xy[:, :, 1]


def make_block_from_xy(x: np.ndarray, y: np.ndarray, d: np.ndarray) -> Block:
    x_xi = d @ x
    y_xi = d @ y
    x_eta = x @ d.T
    y_eta = y @ d.T
    jac = x_xi * y_eta - x_eta * y_xi
    abs_jac = np.abs(jac)
    if float(np.min(abs_jac)) <= 1.0e-12:
        raise RuntimeError(f"near-singular center-quad map: min |J|={float(np.min(abs_jac)):.3e}")
    return Block(
        x=x,
        y=y,
        jacobian=abs_jac,
        g11=(x_eta * x_eta + y_eta * y_eta) / abs_jac,
        g12=-(x_xi * x_eta + y_xi * y_eta) / abs_jac,
        g22=(x_xi * x_xi + y_xi * y_xi) / abs_jac,
    )


def quadratic_edge(p0: np.ndarray, pmid: np.ndarray, p1: np.ndarray) -> BSpline:
    return BSpline(np.asarray([0.0, 0.0, 0.0, 1.0, 1.0, 1.0]), np.vstack([p0, pmid, p1]), 2)


def read_edge_curve(path: Path, edge_name: str) -> BSpline:
    with h5py.File(path, "r") as h5:
        return read_curve(h5[f"topology/edges/{edge_name}"])


def edge_endpoints(path: Path, edge_names: tuple[str, ...]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    endpoints = {}
    for edge_name in edge_names:
        curve = read_edge_curve(path, edge_name)
        endpoints[edge_name] = (np.asarray(curve(0.0), dtype=float), np.asarray(curve(1.0), dtype=float))
    return endpoints


def load_topology(path: Path) -> dict[str, Any]:
    with h5py.File(path, "r") as h5:
        return read_json_dataset(h5["topology"], "metadata_json")


def face_neighbors(topology: dict[str, Any], center_face: str, center_edges: tuple[str, ...]) -> list[str]:
    neighbors = []
    for edge_name in center_edges:
        for use in topology["edges"][edge_name].get("uses", []):
            face = use["face"]
            if face != center_face and face not in neighbors:
                neighbors.append(face)
    return neighbors


def load_face_edges(path: Path, face_id: str, overrides: dict[str, BSpline]) -> list[tuple[BSpline, int, str]]:
    with h5py.File(path, "r") as h5:
        topology = read_json_dataset(h5["topology"], "metadata_json")
        specs = topology["faces"][face_id]["edges_clockwise"]
        edges = []
        for spec in specs:
            edge_name = spec["edge"]
            curve = overrides.get(edge_name) or read_curve(h5[f"topology/edges/{edge_name}"])
            edges.append((curve, int(spec["orientation"]), edge_name))
    return edges


def make_curved_edges(
    endpoints: dict[str, tuple[np.ndarray, np.ndarray]],
    displacement: np.ndarray,
) -> dict[str, BSpline]:
    curves = {}
    for edge_index, edge_name in enumerate(CENTER_EDGE_NAMES):
        p0, p1 = endpoints[edge_name]
        curves[edge_name] = quadratic_edge(p0, 0.5 * (p0 + p1) + displacement[edge_index], p1)
    return curves


def build_face_block(path: Path, face_id: str, order: int, overrides: dict[str, BSpline]) -> Block:
    rule = gll_rule(order)
    x, y = face_tfi_xy(load_face_edges(path, face_id, overrides), rule.x, rule.x)
    return make_block_from_xy(x, y, rule.d)


def metric_cosine(block: Block) -> np.ndarray:
    return np.abs(block.g12 / np.sqrt(np.maximum(block.g11 * block.g22, 1.0e-300)))


def aspect_proxy(block: Block) -> np.ndarray:
    return np.sqrt(np.maximum(block.g11, block.g22) / np.maximum(np.minimum(block.g11, block.g22), 1.0e-300))


def build_reference_lengths(path: Path, edge_names: tuple[str, ...]) -> dict[str, float]:
    lengths = {}
    u = np.linspace(0.0, 1.0, 128)
    for edge_name in edge_names:
        xy = np.asarray(read_edge_curve(path, edge_name)(u), dtype=float)
        lengths[edge_name] = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
    return lengths


def edge_length_variation_penalty(curves: dict[str, BSpline], reference_lengths: dict[str, float]) -> float:
    penalty = 0.0
    u = np.linspace(0.0, 1.0, 128)
    for edge_name, curve in curves.items():
        xy = np.asarray(curve(u), dtype=float)
        length = float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1)))
        ratio = length / max(reference_lengths[edge_name], 1.0e-14)
        penalty += (np.log(ratio) / np.log(1.35)) ** 2
    return float(penalty)


def evaluate_quality(
    geometry: Path,
    face_ids: list[str],
    order: int,
    endpoints: dict[str, tuple[np.ndarray, np.ndarray]],
    reference_lengths: dict[str, float],
    displacement: np.ndarray,
    max_displacement: float,
) -> tuple[Quality, dict[str, Any]]:
    if float(np.max(np.linalg.norm(displacement, axis=1))) > max_displacement:
        overshoot = float(np.max(np.linalg.norm(displacement, axis=1)) / max_displacement - 1.0)
        return Quality(1.0e6 * (1.0 + overshoot), 0.0, np.inf, 1.0, 1.0, np.inf, 0.0, 1.0e6 * overshoot), {}

    curves = make_curved_edges(endpoints, displacement)
    try:
        blocks = {face_id: build_face_block(geometry, face_id, order, curves) for face_id in face_ids}
    except RuntimeError:
        return Quality(1.0e9, 0.0, np.inf, 1.0, 1.0, np.inf, 0.0, 1.0e9), {}

    jac = np.concatenate([block.jacobian.ravel() for block in blocks.values()])
    cos = np.concatenate([metric_cosine(block).ravel() for block in blocks.values()])
    asp = np.concatenate([aspect_proxy(block).ravel() for block in blocks.values()])
    min_j = float(np.min(jac))
    max_j = float(np.max(jac))
    max_cos = float(np.max(cos))
    mean_cos = float(np.mean(cos))
    max_aspect = float(np.max(asp))
    length_penalty = edge_length_variation_penalty(curves, reference_lengths)
    displacement_penalty = float(np.sum((displacement / max_displacement) ** 2))
    objective = (
        4.0 * max_cos**2
        + 0.35 * mean_cos
        + 0.18 * np.log(max_j / max(min_j, 1.0e-14))
        + 0.03 * np.log(max_aspect)
        + 0.015 * length_penalty
        + 0.02 * displacement_penalty
    )
    if min_j <= 1.0e-8:
        objective += 100.0 * (1.0e-8 / max(min_j, 1.0e-16))
    return (
        Quality(
            objective=float(objective),
            min_jacobian=min_j,
            jacobian_ratio=float(max_j / max(min_j, 1.0e-300)),
            max_metric_cosine=max_cos,
            mean_metric_cosine=mean_cos,
            max_aspect=max_aspect,
            min_angle_sin=float(np.sqrt(max(0.0, 1.0 - max_cos * max_cos))),
            penalty=float(0.015 * length_penalty + 0.02 * displacement_penalty),
        ),
        {"blocks": blocks, "curves": curves},
    )


def optimize(
    geometry: Path,
    face_ids: list[str],
    order: int,
    endpoints: dict[str, tuple[np.ndarray, np.ndarray]],
    reference_lengths: dict[str, float],
    iterations: int,
    seed: int,
    max_displacement: float,
    step: float,
    perturbation: float,
    random_starts: int,
) -> tuple[np.ndarray, Quality, list[dict[str, Any]]]:
    rng = np.random.default_rng(seed)
    displacement = np.zeros((len(CENTER_EDGE_NAMES), 2), dtype=float)
    best_displacement = displacement.copy()
    best_quality, _ = evaluate_quality(geometry, face_ids, order, endpoints, reference_lengths, displacement, max_displacement)
    current_quality = best_quality
    history = [
        {
            "iteration": 0,
            "accepted": True,
            "objective": best_quality.objective,
            "best_objective": best_quality.objective,
            "max_metric_cosine": best_quality.max_metric_cosine,
            "jacobian_ratio": best_quality.jacobian_ratio,
            "min_jacobian": best_quality.min_jacobian,
        }
    ]
    for sample in range(1, random_starts + 1):
        candidate = rng.normal(0.0, 0.35 * max_displacement, size=displacement.shape)
        norms = np.linalg.norm(candidate, axis=1)
        too_large = norms > max_displacement
        if np.any(too_large):
            candidate[too_large] *= (max_displacement / norms[too_large])[:, None]
        candidate_quality, _ = evaluate_quality(geometry, face_ids, order, endpoints, reference_lengths, candidate, max_displacement)
        if candidate_quality.objective < best_quality.objective:
            best_displacement = candidate.copy()
            best_quality = candidate_quality
            current_quality = candidate_quality
            displacement = candidate.copy()
        if sample == random_starts or sample % max(1, random_starts // 20) == 0:
            history.append(
                {
                    "iteration": -sample,
                    "phase": "random_start",
                    "accepted": bool(candidate_quality.objective <= current_quality.objective),
                    "objective": float(current_quality.objective),
                    "trial_objective": float(candidate_quality.objective),
                    "best_objective": float(best_quality.objective),
                    "max_metric_cosine": float(current_quality.max_metric_cosine),
                    "best_max_metric_cosine": float(best_quality.max_metric_cosine),
                    "jacobian_ratio": float(current_quality.jacobian_ratio),
                    "min_jacobian": float(current_quality.min_jacobian),
                }
            )
    for iteration in range(1, iterations + 1):
        delta = rng.choice([-1.0, 1.0], size=displacement.shape)
        ck = perturbation / (iteration**0.101)
        ak = step / (iteration**0.602)
        plus_quality, _ = evaluate_quality(geometry, face_ids, order, endpoints, reference_lengths, displacement + ck * delta, max_displacement)
        minus_quality, _ = evaluate_quality(geometry, face_ids, order, endpoints, reference_lengths, displacement - ck * delta, max_displacement)
        grad = ((plus_quality.objective - minus_quality.objective) / (2.0 * ck)) * delta
        trial = displacement - ak * grad
        norms = np.linalg.norm(trial, axis=1)
        too_large = norms > max_displacement
        if np.any(too_large):
            trial[too_large] *= (max_displacement / norms[too_large])[:, None]
        trial_quality, _ = evaluate_quality(geometry, face_ids, order, endpoints, reference_lengths, trial, max_displacement)
        accepted = trial_quality.objective < current_quality.objective or rng.random() < min(
            0.08, np.exp((current_quality.objective - trial_quality.objective) / max(0.02, 0.2 * current_quality.objective))
        )
        if accepted:
            displacement = trial
            current_quality = trial_quality
        if trial_quality.objective < best_quality.objective:
            best_displacement = trial.copy()
            best_quality = trial_quality
        history.append(
            {
                "iteration": iteration,
                "accepted": bool(accepted),
                "objective": float(current_quality.objective),
                "trial_objective": float(trial_quality.objective),
                "best_objective": float(best_quality.objective),
                "max_metric_cosine": float(current_quality.max_metric_cosine),
                "best_max_metric_cosine": float(best_quality.max_metric_cosine),
                "jacobian_ratio": float(current_quality.jacobian_ratio),
                "min_jacobian": float(current_quality.min_jacobian),
                "step": float(ak),
                "perturbation": float(ck),
            }
        )
    return best_displacement, best_quality, history


def quadratic_bezier_points(start: np.ndarray, control: np.ndarray, end: np.ndarray, samples: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, samples)[:, None]
    return (1.0 - t) ** 2 * start + 2.0 * (1.0 - t) * t * control + t**2 * end


def center_quad_grid(edge_states: list[dict[str, Any]], nx: int, ny: int) -> np.ndarray:
    xi = np.linspace(0.0, 1.0, nx)
    eta = np.linspace(0.0, 1.0, ny)
    curves = [quadratic_bezier_points(e["start"], e["control"], e["end"], max(nx, ny)) for e in edge_states]
    curve_u = np.linspace(0.0, 1.0, max(nx, ny))
    bottom = np.column_stack([np.interp(xi, curve_u, curves[0][:, k]) for k in range(2)])
    right = np.column_stack([np.interp(eta, curve_u, curves[1][:, k]) for k in range(2)])
    top = np.column_stack([np.interp(1.0 - xi, curve_u, curves[2][:, k]) for k in range(2)])
    left = np.column_stack([np.interp(1.0 - eta, curve_u, curves[3][:, k]) for k in range(2)])
    p00, p10, p11, p01 = bottom[0], bottom[-1], right[-1], left[-1]
    XI, ETA = np.meshgrid(xi, eta, indexing="ij")
    return (
        (1.0 - ETA)[..., None] * bottom[:, None, :]
        + ETA[..., None] * top[:, None, :]
        + (1.0 - XI)[..., None] * left[None, :, :]
        + XI[..., None] * right[None, :, :]
        - (
            ((1.0 - XI) * (1.0 - ETA))[..., None] * p00
            + (XI * (1.0 - ETA))[..., None] * p10
            + (XI * ETA)[..., None] * p11
            + ((1.0 - XI) * ETA)[..., None] * p01
        )
    )


def center_quad_boundary(edge_states: list[dict[str, Any]], samples_per_edge: int) -> np.ndarray:
    pieces = []
    for edge in edge_states:
        pts = quadratic_bezier_points(edge["start"], edge["control"], edge["end"], samples_per_edge)
        pieces.append(pts[:-1])
    return np.vstack(pieces)


def write_center_quad_edges(
    output: Path,
    geometry: Path,
    curves: dict[str, BSpline],
    summary: dict[str, Any],
    samples_per_edge: int,
    mesh_n: int,
) -> None:
    edge_states = []
    for source_edge in CENTER_EDGE_NAMES:
        c_name, start_name, end_name, orientation = CENTER_EDGE_TO_C[source_edge]
        control_points = np.asarray(curves[source_edge].c, dtype=float)
        if orientation < 0:
            control_points = control_points[::-1]
        edge_states.append(
            {
                "name": c_name,
                "source_edge": source_edge,
                "start_name": start_name,
                "end_name": end_name,
                "start": control_points[0],
                "control": control_points[1],
                "end": control_points[2],
                "label": f"{start_name} -> {end_name}",
            }
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as h5:
        h5.attrs["metadata_json"] = json.dumps(
            {
                "description": "Spectrax optimized quadratic Bezier center quadrilateral.",
                "source_geometry": str(geometry),
                "edge_order": [edge["name"] for edge in edge_states],
                "source_edge_order": list(CENTER_EDGE_NAMES),
                "control_model": "quadratic_bezier",
                "samples_per_edge": samples_per_edge,
                "coarse_mesh_shape": [mesh_n, mesh_n],
                "optimizer_summary": summary,
            },
            indent=2,
        )
        h5.create_dataset("boundary_sample_xy", data=center_quad_boundary(edge_states, samples_per_edge))
        h5.create_dataset("coarse_grid_xy", data=center_quad_grid(edge_states, mesh_n, mesh_n))
        points = h5.create_group("points")
        edges = h5.create_group("edges")
        for edge in edge_states:
            if edge["start_name"] not in points:
                points.create_dataset(edge["start_name"], data=edge["start"])
            if edge["end_name"] not in points:
                points.create_dataset(edge["end_name"], data=edge["end"])
            group = edges.create_group(edge["name"])
            sample_xy = quadratic_bezier_points(edge["start"], edge["control"], edge["end"], samples_per_edge)
            group.attrs["metadata_json"] = json.dumps(
                {
                    "label": edge["label"],
                    "start": edge["start_name"],
                    "end": edge["end_name"],
                    "source_edge": edge["source_edge"],
                    "degree": 2,
                    "control_model": "quadratic_bezier",
                },
                indent=2,
            )
            group.create_dataset("start_xy", data=edge["start"])
            group.create_dataset("control_xy", data=edge["control"])
            group.create_dataset("end_xy", data=edge["end"])
            group.create_dataset("sample_t", data=np.linspace(0.0, 1.0, samples_per_edge))
            group.create_dataset("sample_xy", data=sample_xy)


def plot_result(
    output: Path,
    history_png: Path,
    geometry: Path,
    face_ids: list[str],
    order: int,
    endpoints: dict[str, tuple[np.ndarray, np.ndarray]],
    reference_lengths: dict[str, float],
    best_displacement: np.ndarray,
    max_displacement: float,
    history: list[dict[str, Any]],
) -> dict[str, Any]:
    baseline_q, baseline_data = evaluate_quality(
        geometry, face_ids, order, endpoints, reference_lengths, np.zeros_like(best_displacement), max_displacement
    )
    best_q, best_data = evaluate_quality(geometry, face_ids, order, endpoints, reference_lengths, best_displacement, max_displacement)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.4), dpi=240, constrained_layout=True)
    colors = {CENTER_FACE: "#d62728", "F3": "#9467bd", "F4": "#ff7f0e", "F9": "#1f77b4", "F31": "#2ca02c"}
    for ax, title, data, quality in [
        (axes[0], "baseline center edges", baseline_data, baseline_q),
        (axes[1], "optimized center edges", best_data, best_q),
    ]:
        for face_id, block in data["blocks"].items():
            color = colors.get(face_id, "0.35")
            ax.plot(block.x.T, block.y.T, color=color, lw=0.55, alpha=0.8)
            ax.plot(block.x, block.y, color=color, lw=0.55, alpha=0.8)
            ax.text(float(np.mean(block.x)), float(np.mean(block.y)), face_id, color=color, fontsize=7, ha="center", va="center")
        u = np.linspace(0.0, 1.0, 160)
        for edge_name, curve in data["curves"].items():
            xy = np.asarray(curve(u), dtype=float)
            ax.plot(xy[:, 0], xy[:, 1], color="black", lw=1.6)
        ax.set_title(f"{title}\nmax cos={quality.max_metric_cosine:.3f}, J ratio={quality.jacobian_ratio:.2f}", fontsize=9)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.25, alpha=0.35)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), dpi=220, constrained_layout=True)
    idx = np.arange(len(history))
    axes[0].plot(idx, [row["best_objective"] for row in history], lw=1.5)
    axes[0].set_xlabel("history sample")
    axes[0].set_ylabel("best objective")
    axes[0].grid(True, lw=0.3)
    axes[1].plot(idx, [row.get("best_max_metric_cosine", row["max_metric_cosine"]) for row in history], lw=1.5)
    axes[1].set_xlabel("history sample")
    axes[1].set_ylabel("best max metric cosine")
    axes[1].grid(True, lw=0.3)
    fig.savefig(history_png)
    plt.close(fig)
    return {
        "baseline": baseline_q.__dict__,
        "optimized": best_q.__dict__,
        "control_points_by_source_edge": {
            edge_name: np.asarray(best_data["curves"][edge_name].c, dtype=float).tolist() for edge_name in CENTER_EDGE_NAMES
        },
    }


def default_geometry(case: str) -> Path:
    return repo_root() / "data" / case / "partition.h5"


def default_output(_case: str) -> Path:
    return Path.cwd() / "center_quad_edges.h5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", choices=("iter", "aug"), help="Use spectrax/data/<case>/partition.h5.")
    parser.add_argument("--geometry", type=Path, help="Input partition HDF5.")
    parser.add_argument("--output", type=Path, help="Output center_quad_edges.h5 path.")
    parser.add_argument("--center-face", default=CENTER_FACE)
    parser.add_argument("--order", type=int, default=8)
    parser.add_argument("--iterations", type=int, default=250)
    parser.add_argument("--random-starts", type=int, default=512)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-displacement", type=float, default=0.06)
    parser.add_argument("--step", type=float, default=0.018)
    parser.add_argument("--perturbation", type=float, default=0.004)
    parser.add_argument("--plot", type=Path, help="Optimizer comparison plot path.")
    parser.add_argument("--history-plot", type=Path, help="Optimizer history plot path.")
    parser.add_argument("--samples-per-edge", type=int, default=160)
    parser.add_argument("--preview-mesh-n", type=int, default=9)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.geometry is None:
        if args.data is None:
            raise SystemExit("pass either --data iter|aug or --geometry")
        geometry = default_geometry(args.data)
    else:
        geometry = args.geometry
    if args.output is None:
        if args.data is None:
            raise SystemExit("--output is required when --geometry is used without --data")
        output = default_output(args.data)
    else:
        output = args.output

    topology = load_topology(geometry)
    face_ids = [args.center_face, *face_neighbors(topology, args.center_face, CENTER_EDGE_NAMES)]
    endpoints = edge_endpoints(geometry, CENTER_EDGE_NAMES)
    reference_lengths = build_reference_lengths(geometry, CENTER_EDGE_NAMES)
    best_displacement, best_quality, history = optimize(
        geometry,
        face_ids,
        args.order,
        endpoints,
        reference_lengths,
        args.iterations,
        args.seed,
        args.max_displacement,
        args.step,
        args.perturbation,
        args.random_starts,
    )
    plot_path = args.plot or output.with_suffix(".png")
    history_path = args.history_plot or output.with_name(output.stem + "_history.png")
    plot_summary = plot_result(
        plot_path,
        history_path,
        geometry,
        face_ids,
        args.order,
        endpoints,
        reference_lengths,
        best_displacement,
        args.max_displacement,
        history,
    )
    curves = make_curved_edges(endpoints, best_displacement)
    summary = {
        **plot_summary,
        "schema": "spectrax.center_quad_optimizer.v1",
        "geometry": str(geometry),
        "output": str(output),
        "plot": str(plot_path),
        "history_plot": str(history_path),
        "center_face": args.center_face,
        "faces": face_ids,
        "source_center_edges": list(CENTER_EDGE_NAMES),
        "output_center_edges": [CENTER_EDGE_TO_C[name][0] for name in CENTER_EDGE_NAMES],
        "order": args.order,
        "iterations": args.iterations,
        "random_starts": args.random_starts,
        "seed": args.seed,
        "max_displacement": args.max_displacement,
        "best_midpoint_displacements": best_displacement.tolist(),
        "best_quality": best_quality.__dict__,
    }
    write_center_quad_edges(output, geometry, curves, summary, args.samples_per_edge, args.preview_mesh_n)
    output.with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
