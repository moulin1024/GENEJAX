"""Cut-midpoint labels used by the self-intersecting partition cut."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.interpolate import make_interp_spline

from .straight.common import as_jsonable


def natural_edge_key(name: str) -> tuple[int, str]:
    if name.startswith("E") and name[1:].isdigit():
        return int(name[1:]), name
    return 10**9, name


def chord_parameter(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if float(length[-1]) <= 1.0e-14:
        return np.linspace(0.0, 1.0, len(pts))
    return length / length[-1]


def open_chord_spline(points: np.ndarray, samples: int) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    spline = make_interp_spline(chord_parameter(pts), pts, k=min(3, len(pts) - 1), axis=0)
    return np.asarray(spline(np.linspace(0.0, 1.0, samples)), dtype=float)


def arclength_midpoint(curve, samples: int = 1001) -> tuple[np.ndarray, float]:
    u = np.linspace(0.0, 1.0, samples)
    pts = np.asarray(curve(u), dtype=float)
    length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    if float(length[-1]) <= 1.0e-14:
        return pts[0], 0.0
    umid = float(np.interp(0.5 * length[-1], length, u))
    return np.asarray(curve(umid), dtype=float), umid


def select_cut_edges(edge_meta: dict[str, Any], sources: set[str]) -> list[str]:
    edges = [name for name, meta in edge_meta.items() if meta.get("source") in sources]
    return sorted(edges, key=natural_edge_key)


def select_ring_cut_edges(edge_meta: dict[str, Any], n_ring: int) -> list[str]:
    edges = []
    for name, meta in edge_meta.items():
        source = str(meta.get("source", ""))
        if source.startswith("C") and source[1:].isdigit():
            edges.append(name)
    edges = sorted(edges, key=lambda name: int(edge_meta[name]["source"][1:]))
    if len(edges) != n_ring + 1:
        raise RuntimeError(f"expected {n_ring + 1} ring cut edges, got {len(edges)}")
    return edges


def build_midpoint_records(faces: dict[str, Any], n_ring: int, n_divertor: int | None = None) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    edge_meta = faces["metadata"]["edges"]
    edges = faces["edges"]
    left_cuts = select_cut_edges(edge_meta, {"L0", "left_divertor_cut", "L8"})
    right_cuts = select_cut_edges(edge_meta, {"L9", "right_divertor_cut", "L3"})
    ring_cuts = select_ring_cut_edges(edge_meta, n_ring)
    if n_divertor is not None:
        if len(left_cuts) != n_divertor + 1:
            raise RuntimeError(f"expected {n_divertor + 1} left divertor cuts, got {left_cuts}")
        if len(right_cuts) != n_divertor + 1:
            raise RuntimeError(f"expected {n_divertor + 1} right divertor cuts, got {right_cuts}")

    records: list[dict[str, Any]] = []

    def add(label: str, edge: str, group: str) -> None:
        xy, u = arclength_midpoint(edges[edge])
        records.append(
            {
                "label": label,
                "edge": edge,
                "source": edge_meta[edge]["source"],
                "group": group,
                "parameter": u,
                "xy": xy,
            }
        )

    add("k0", left_cuts[0], "left_divertor_endpoint")
    add("k1", left_cuts[-1], "center_quad_edge")
    add("k2", right_cuts[0], "center_quad_edge")
    add("k3", right_cuts[-1], "right_divertor_endpoint")
    next_id = 4
    for edge in left_cuts[1:-1]:
        add(f"k{next_id}", edge, "left_divertor_internal")
        next_id += 1
    left_internal_end = next_id
    for edge in right_cuts[1:-1]:
        add(f"k{next_id}", edge, "right_divertor_internal")
        next_id += 1
    ring_start_id = next_id
    for edge in ring_cuts:
        add(f"k{next_id}", edge, "ring_cut")
        next_id += 1
    return records, {
        "left_divertor_cuts": left_cuts,
        "right_divertor_cuts": right_cuts,
        "ring_cuts": ring_cuts,
        "ring_labels": [f"k{i}" for i in range(ring_start_id, next_id)],
        "left_internal_labels": [f"k{i}" for i in range(4, left_internal_end)],
        "right_internal_labels": [f"k{i}" for i in range(left_internal_end, ring_start_id)],
    }


def build_midpoint_splines(records: list[dict[str, Any]], groups: dict[str, list[str]]) -> dict[str, Any]:
    by_label = {record["label"]: record for record in records}
    ring_labels = groups["ring_labels"]
    if not ring_labels:
        raise RuntimeError("ring_labels is empty")
    main_order = ["k0", *groups["left_internal_labels"], "k1", *ring_labels, "k2", *groups["right_internal_labels"], "k3"]
    if len(main_order) != len(records):
        raise RuntimeError(f"main path does not use all midpoints: {len(main_order)} order vs {len(records)} records")
    main_points = np.vstack([by_label[label]["xy"] for label in main_order])
    divertor_labels = ["k0", *groups["left_internal_labels"], "k1", "k2", *groups["right_internal_labels"], "k3"]
    return {
        "main_order": main_order,
        "ring_labels": ring_labels,
        "divertor_labels": divertor_labels,
        "curves": {
            "MAIN_ALL_MIDPOINTS_k0_k3": {
                "sampled": open_chord_spline(main_points, 1600),
                "start": "k0",
                "end": "k3",
            },
        },
    }


def write_midpoint_bundle(
    json_path: Path,
    h5_path: Path,
    *,
    records: list[dict[str, Any]],
    groups: dict[str, list[str]],
    splines: dict[str, Any],
    summary: dict[str, Any],
) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summary, "midpoints": records, "cut_edge_groups": groups, "splines": splines}
    json_path.write_text(json.dumps(as_jsonable(payload), indent=2), encoding="utf-8")
    with h5py.File(h5_path, "w") as h5:
        h5.attrs["schema"] = "spectrax.partition.midpoints.v1"
        h5.create_dataset("summary_json", data=json.dumps(as_jsonable(summary), indent=2), dtype=h5py.string_dtype("utf-8"))
        h5.create_dataset("midpoints/labels", data=np.asarray([record["label"] for record in records], dtype=h5py.string_dtype("utf-8")))
        h5.create_dataset("midpoints/xy", data=np.vstack([record["xy"] for record in records]))
        h5.create_dataset("midpoints/metadata_json", data=json.dumps(as_jsonable(records), indent=2), dtype=h5py.string_dtype("utf-8"))
        for name, curve in splines["curves"].items():
            group = h5.create_group(f"curves/{name}")
            group.create_dataset("sampled", data=np.asarray(curve["sampled"], dtype=float))
            for key, value in curve.items():
                if key != "sampled":
                    group.attrs[key] = json.dumps(as_jsonable(value)) if isinstance(value, (list, dict)) else str(value)
        h5.create_dataset("main_order", data=np.asarray(splines["main_order"], dtype=h5py.string_dtype("utf-8")))
        h5.create_dataset("ring_labels", data=np.asarray(splines["ring_labels"], dtype=h5py.string_dtype("utf-8")))
        h5.create_dataset("divertor_labels", data=np.asarray(splines["divertor_labels"], dtype=h5py.string_dtype("utf-8")))
