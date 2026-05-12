"""Self-intersecting midpoint-spline cuts for straight base partitions.

This module implements the earlier AUG-style cut rule:

    k0 -> left divertor midpoints -> k1 -> reversed ring midpoints
       -> k2 -> right divertor midpoints -> k3

The resulting spline intentionally self-intersects in the x-point block.  It
cuts each straight base block once, except the center block, which is cut twice.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.interpolate import BSpline, make_interp_spline


def _setup_matplotlib_cache() -> None:
    cache_root = Path(os.environ.get("PACCX_MPL_CACHE", tempfile.gettempdir())) / "paccx_mpl_cache"
    (cache_root / "matplotlib").mkdir(parents=True, exist_ok=True)
    (cache_root / "xdg").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_root / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(cache_root / "xdg"))


def _as_jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _as_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_as_jsonable(item) for item in value]
    return value


@dataclass(frozen=True)
class BaseGeometry:
    vertices: dict[str, Any]
    edges: dict[str, BSpline]
    faces: dict[str, np.ndarray]
    metadata: dict[str, Any]


def load_base_geometry(path: Path) -> BaseGeometry:
    obj = pickle.loads(path.read_bytes())
    return BaseGeometry(
        vertices=obj["vertices"],
        edges=obj["edges"],
        faces={name: np.asarray(points, dtype=float) for name, points in obj["faces"].items()},
        metadata=obj["metadata"],
    )


def self_intersecting_order(tunefree: dict[str, Any]) -> list[str]:
    summary = tunefree["summary"]
    divertor_labels = list(summary["divertor_labels"])
    ring_labels = list(summary["ring_labels"])
    k1_index = divertor_labels.index("k1")
    k2_index = divertor_labels.index("k2")
    left_internal = divertor_labels[1:k1_index]
    right_internal = divertor_labels[k2_index + 1 : -1]
    return ["k0", *left_internal, "k1", *reversed(ring_labels), "k2", *right_internal, "k3"]


def build_interp_spline(points_by_label: dict[str, np.ndarray], order: list[str]) -> tuple[BSpline, np.ndarray]:
    points = np.vstack([points_by_label[label] for label in order])
    chord = np.linalg.norm(np.diff(points, axis=0), axis=1)
    parameter = np.r_[0.0, np.cumsum(chord)]
    if np.any(np.diff(parameter) <= 1.0e-14):
        raise RuntimeError("duplicate consecutive midpoint labels in self-intersecting path")
    parameter /= parameter[-1]
    return make_interp_spline(parameter, points, k=2), parameter


def write_self_intersecting_spline(
    tunefree_json: Path,
    output_json: Path,
    *,
    sample_count: int = 2400,
) -> dict[str, Any]:
    tunefree = json.loads(tunefree_json.read_text())
    records = {record["label"]: record for record in tunefree["midpoints"]}
    order = self_intersecting_order(tunefree)
    points_by_label = {label: np.asarray(records[label]["xy"], dtype=float) for label in order}
    spline, parameter = build_interp_spline(points_by_label, order)
    sampled = spline(np.linspace(0.0, 1.0, sample_count))
    output = {
        "source_midpoints": str(tunefree_json),
        "description": (
            "Self-intersecting midpoint spline built by directly connecting all "
            "straight-cut arclength midpoints."
        ),
        "path_order": order,
        "start": order[0],
        "end": order[-1],
        "self_intersection_intent": (
            "The path intentionally crosses itself in the x-point center block "
            "to split every base block once, except the center block twice."
        ),
        "points": [records[label] for label in order],
        "spline_parameter": parameter.tolist(),
        "sampled_spline": sampled.tolist(),
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(_as_jsonable(output), indent=2) + "\n", encoding="utf-8")
    return output


def edge_use_faces(geometry: BaseGeometry, edge: str) -> set[str]:
    return {use["face"] for use in geometry.metadata["edges"][edge].get("uses", [])}


def infer_segment_face(geometry: BaseGeometry, label_to_edge: dict[str, str], a: str, b: str) -> str:
    faces_a = edge_use_faces(geometry, label_to_edge[a])
    faces_b = edge_use_faces(geometry, label_to_edge[b])
    common = faces_a & faces_b
    if len(common) == 1:
        return next(iter(common))
    if len(common) > 1:
        return sorted(common, key=lambda name: int(name[1:]))[0]
    raise RuntimeError(f"could not infer parent face for cut segment {a}->{b}: {faces_a=} {faces_b=}")


def build_cut_preview(
    geometry: BaseGeometry,
    spline_data: dict[str, Any],
    *,
    samples_per_segment: int = 140,
) -> dict[str, Any]:
    order = list(spline_data["path_order"])
    midpoint_records = {item["label"]: item for item in spline_data["points"]}
    midpoints = {label: np.asarray(record["xy"], dtype=float) for label, record in midpoint_records.items()}
    label_to_edge = {label: record["edge"] for label, record in midpoint_records.items()}
    spline, knots = build_interp_spline(midpoints, order)

    segments = []
    for index, (start, end) in enumerate(zip(order[:-1], order[1:])):
        face = infer_segment_face(geometry, label_to_edge, start, end)
        points = spline(np.linspace(float(knots[index]), float(knots[index + 1]), samples_per_segment))
        segments.append(
            {
                "index": index,
                "start": start,
                "end": end,
                "parent_face": face,
                "points": points,
            }
        )

    face_to_segments: dict[str, list[dict[str, Any]]] = {}
    for segment in segments:
        face_to_segments.setdefault(segment["parent_face"], []).append(segment)
    expected_subblocks = sum(
        4 if len(face_to_segments.get(face, [])) == 2 else 2 if len(face_to_segments.get(face, [])) == 1 else 1
        for face in geometry.faces
    )
    return {
        "description": "Preview mapping of each consecutive self-intersecting midpoint-spline segment.",
        "path_order": order,
        "n_segments": len(segments),
        "faces_cut": sorted(face_to_segments, key=lambda name: int(name[1:])),
        "expected_subblocks": expected_subblocks,
        "segments": segments,
        "face_to_segments": {
            face: [segment["index"] for segment in face_segments]
            for face, face_segments in sorted(face_to_segments.items(), key=lambda item: int(item[0][1:]))
        },
    }


def plot_cut_preview(geometry: BaseGeometry, spline_data: dict[str, Any], preview: dict[str, Any], output: Path) -> None:
    _setup_matplotlib_cache()
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection

    order = spline_data["path_order"]
    records = {record["label"]: record for record in spline_data["points"]}
    midpoints = {label: np.asarray(record["xy"], dtype=float) for label, record in records.items()}
    points_by_label = {label: midpoints[label] for label in order}
    spline, _ = build_interp_spline(points_by_label, order)

    fig, ax = plt.subplots(figsize=(8.4, 10.4), dpi=240, constrained_layout=True)
    for face in sorted(geometry.faces, key=lambda name: int(name[1:])):
        polygon = geometry.faces[face]
        ax.fill(polygon[:, 0], polygon[:, 1], facecolor="0.94", edgecolor="0.72", lw=0.45, zorder=1)
        center = polygon[:-1].mean(axis=0)
        ax.text(center[0], center[1], face, fontsize=4.2, color="0.35", ha="center", va="center")

    lines = [np.asarray(segment["points"], dtype=float) for segment in preview["segments"]]
    colors = [int(segment["parent_face"][1:]) for segment in preview["segments"]]
    collection = LineCollection(lines, array=np.asarray(colors), cmap="turbo", linewidths=1.8, zorder=4)
    ax.add_collection(collection)

    full_curve = spline(np.linspace(0.0, 1.0, 2400))
    ax.plot(full_curve[:, 0], full_curve[:, 1], color="black", lw=0.55, alpha=0.55, zorder=5)
    for label in order:
        point = midpoints[label]
        ax.scatter([point[0]], [point[1]], s=14, color="white", edgecolor="black", lw=0.45, zorder=6)
        ax.text(point[0], point[1], f" {label}", fontsize=3.8, zorder=7)

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, lw=0.25, alpha=0.4)
    ax.set_title(f"Self-intersecting midpoint spline cuts, expected subfaces={preview['expected_subblocks']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def oriented_parameter(label_record: dict[str, Any], face_spec: dict[str, Any]) -> float:
    parameter = float(label_record["parameter"])
    return parameter if int(face_spec["orientation"]) > 0 else 1.0 - parameter


def sample_side(geometry: BaseGeometry, spec: dict[str, Any], v0: float, v1: float, samples: int) -> np.ndarray:
    curve = geometry.edges[spec["edge"]]
    v = np.linspace(float(v0), float(v1), samples)
    u = v if int(spec["orientation"]) > 0 else 1.0 - v
    return np.asarray(curve(u), dtype=float)


def find_face_side(geometry: BaseGeometry, face: str, edge: str) -> tuple[int, dict[str, Any]]:
    for side, spec in enumerate(geometry.metadata["faces"][face]["edges_clockwise"]):
        if spec["edge"] == edge:
            return side, spec
    raise RuntimeError(f"{face} does not use edge {edge}")


def boundary_arc(
    geometry: BaseGeometry,
    face: str,
    start: dict[str, Any],
    end: dict[str, Any],
    *,
    samples: int,
) -> np.ndarray:
    specs = geometry.metadata["faces"][face]["edges_clockwise"]
    side0, spec0 = find_face_side(geometry, face, start["edge"])
    side1, spec1 = find_face_side(geometry, face, end["edge"])
    v0 = oriented_parameter(start, spec0)
    v1 = oriented_parameter(end, spec1)

    pieces: list[np.ndarray] = []
    side = side0
    first = True
    while True:
        spec = specs[side]
        if side == side0 and side == side1:
            if v0 <= v1:
                part = sample_side(geometry, spec, v0, v1, samples)
                pieces.append(part if first else part[1:])
                break
            part = sample_side(geometry, spec, v0, 1.0, samples)
        elif side == side0:
            part = sample_side(geometry, spec, v0, 1.0, samples)
        elif side == side1:
            part = sample_side(geometry, spec, 0.0, v1, samples)
            pieces.append(part if first else part[1:])
            break
        else:
            part = sample_side(geometry, spec, 0.0, 1.0, samples)
        pieces.append(part if first else part[1:])
        first = False
        side = (side + 1) % 4
    return np.vstack(pieces)


def close_poly(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if np.linalg.norm(points[0] - points[-1]) < 1.0e-12:
        return points
    return np.vstack([points, points[0]])


def polygon_area(points: np.ndarray) -> float:
    points = close_poly(points)
    return float(0.5 * np.sum(points[:-1, 0] * points[1:, 1] - points[1:, 0] * points[:-1, 1]))


def line_intersection(a0: np.ndarray, a1: np.ndarray, b0: np.ndarray, b1: np.ndarray) -> tuple[np.ndarray, float, float] | None:
    r = a1 - a0
    s = b1 - b0
    denom = r[0] * s[1] - r[1] * s[0]
    if abs(denom) < 1.0e-14:
        return None
    q = b0 - a0
    t = (q[0] * s[1] - q[1] * s[0]) / denom
    u = (q[0] * r[1] - q[1] * r[0]) / denom
    if -1.0e-10 <= t <= 1.0 + 1.0e-10 and -1.0e-10 <= u <= 1.0 + 1.0e-10:
        return np.asarray(a0 + t * r, dtype=float), float(t), float(u)
    return None


def split_polyline_at_intersection(
    a: np.ndarray,
    b: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    best = None
    for i in range(len(a) - 1):
        for j in range(len(b) - 1):
            hit = line_intersection(a[i], a[i + 1], b[j], b[j + 1])
            if hit is None:
                continue
            point, ta, tb = hit
            distance_to_ends = min(i + ta, len(a) - 2 - i - ta, j + tb, len(b) - 2 - j - tb)
            if distance_to_ends <= 2.0:
                continue
            best = (point, i, j)
            break
        if best is not None:
            break
    if best is None:
        raise RuntimeError("could not find center cut self-intersection")
    point, ia, ib = best
    a0 = np.vstack([a[: ia + 1], point])
    a1 = np.vstack([point, a[ia + 1 :]])
    b0 = np.vstack([b[: ib + 1], point])
    b1 = np.vstack([point, b[ib + 1 :]])
    return point, a0, a1, b0, b1


def one_cut_subfaces(
    geometry: BaseGeometry,
    face: str,
    segment: dict[str, Any],
    labels: dict[str, dict[str, Any]],
    *,
    samples: int,
) -> list[np.ndarray]:
    start = labels[segment["start"]]
    end = labels[segment["end"]]
    cut = np.asarray(segment["points"], dtype=float)
    return [
        close_poly(np.vstack([boundary_arc(geometry, face, start, end, samples=samples), cut[::-1][1:]])),
        close_poly(np.vstack([boundary_arc(geometry, face, end, start, samples=samples), cut[1:]])),
    ]


def center_subfaces(
    geometry: BaseGeometry,
    face: str,
    segments: list[dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    *,
    samples: int,
) -> list[np.ndarray]:
    if len(segments) != 2:
        raise RuntimeError(f"center face expects two cut segments, got {len(segments)}")
    seg_a, seg_b = segments
    cut_a = np.asarray(seg_a["points"], dtype=float)
    cut_b = np.asarray(seg_b["points"], dtype=float)
    _, a0, a1, b0, b1 = split_polyline_at_intersection(cut_a, cut_b)
    la0, la1 = labels[seg_a["start"]], labels[seg_a["end"]]
    lb0, lb1 = labels[seg_b["start"]], labels[seg_b["end"]]
    return [
        close_poly(np.vstack([boundary_arc(geometry, face, la0, lb1, samples=samples), b1[::-1][1:], a0[::-1][1:]])),
        close_poly(np.vstack([boundary_arc(geometry, face, lb1, la1, samples=samples), a1[::-1][1:], b1[1:]])),
        close_poly(np.vstack([boundary_arc(geometry, face, la1, lb0, samples=samples), b0[1:], a1[1:]])),
        close_poly(np.vstack([boundary_arc(geometry, face, lb0, la0, samples=samples), a0[1:], b0[::-1][1:]])),
    ]


def build_subfaces(
    geometry: BaseGeometry,
    spline_data: dict[str, Any],
    preview: dict[str, Any],
    *,
    samples: int = 80,
) -> dict[str, Any]:
    labels = {item["label"]: item for item in spline_data["points"]}
    segments_by_index = {segment["index"]: segment for segment in preview["segments"]}
    face_to_segments = {
        face: [segments_by_index[index] for index in indices] for face, indices in preview["face_to_segments"].items()
    }
    center_candidates = [face for face, segments in face_to_segments.items() if len(segments) == 2]
    if len(center_candidates) != 1:
        raise RuntimeError(f"expected one center face candidate, got {center_candidates}")
    center_face = center_candidates[0]

    missing = []
    subfaces = []
    for face in sorted(geometry.faces, key=lambda name: int(name[1:])):
        segments = face_to_segments.get(face, [])
        if face == center_face:
            polygons = center_subfaces(geometry, face, segments, labels, samples=samples)
        elif len(segments) == 1:
            polygons = one_cut_subfaces(geometry, face, segments[0], labels, samples=samples)
        elif len(segments) == 0:
            missing.append(face)
            continue
        else:
            raise RuntimeError(f"{face} has unsupported number of cuts: {len(segments)}")
        for local_index, polygon in enumerate(polygons):
            subfaces.append(
                {
                    "name": f"S{len(subfaces)}",
                    "parent_face": face,
                    "local_index": local_index,
                    "area": abs(polygon_area(polygon)),
                    "centroid": np.mean(polygon[:-1], axis=0).tolist(),
                    "polygon": polygon,
                }
            )
    if missing:
        raise RuntimeError(f"faces not cut by the self-intersecting spline: {missing}")
    return {"center_face": center_face, "n_subfaces": len(subfaces), "subfaces": subfaces}


def plot_subfaces(subface_data: dict[str, Any], output: Path) -> None:
    _setup_matplotlib_cache()
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.4, 10.4), dpi=240, constrained_layout=True)
    cmap = plt.get_cmap("tab20")
    for index, subface in enumerate(subface_data["subfaces"]):
        polygon = np.asarray(subface["polygon"], dtype=float)
        ax.fill(
            polygon[:, 0],
            polygon[:, 1],
            facecolor=cmap(index % 20),
            edgecolor="0.12",
            linewidth=0.42,
            alpha=0.72,
            zorder=2,
        )
        centroid = np.asarray(subface["centroid"], dtype=float)
        ax.text(centroid[0], centroid[1], subface["name"], ha="center", va="center", fontsize=4.0, weight="bold")
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, lw=0.25, alpha=0.4)
    ax.set_title(f"Subfaces from self-intersecting midpoint spline, n={subface_data['n_subfaces']}")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output)
    plt.close(fig)


def run(
    *,
    tunefree_json: Path,
    base_geometry_pickle: Path,
    output_dir: Path,
    plot: bool = True,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    spline_json = output_dir / "self_intersecting_you_spline_through_cut_midpoints.json"
    preview_json = output_dir / "self_intersecting_you_spline_cut_preview.json"
    subfaces_json = output_dir / "self_intersecting_you_spline_subfaces_numbered.json"
    preview_png = output_dir / "self_intersecting_you_spline_cut_preview.png"
    subfaces_png = output_dir / "self_intersecting_you_spline_subfaces_numbered.png"

    spline_data = write_self_intersecting_spline(tunefree_json, spline_json)
    geometry = load_base_geometry(base_geometry_pickle)
    preview = build_cut_preview(geometry, spline_data)
    preview_json.write_text(
        json.dumps(
            _as_jsonable(
                {
                    "geometry": str(base_geometry_pickle),
                    "spline_json": str(spline_json),
                    **preview,
                }
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    subfaces = build_subfaces(geometry, spline_data, preview)
    subfaces_json.write_text(
        json.dumps(
            _as_jsonable(
                {
                    "geometry": str(base_geometry_pickle),
                    "spline_json": str(spline_json),
                    "cut_preview_json": str(preview_json),
                    **subfaces,
                }
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if plot:
        plot_cut_preview(geometry, spline_data, preview, preview_png)
        plot_subfaces(subfaces, subfaces_png)
    return {
        "spline_json": str(spline_json),
        "preview_json": str(preview_json),
        "subfaces_json": str(subfaces_json),
        "preview_png": str(preview_png) if plot else None,
        "subfaces_png": str(subfaces_png) if plot else None,
        "n_base_faces": len(geometry.faces),
        "n_segments": preview["n_segments"],
        "faces_cut": len(preview["faces_cut"]),
        "center_face": subfaces["center_face"],
        "expected_subfaces": preview["expected_subblocks"],
        "n_subfaces": subfaces["n_subfaces"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tunefree-json", type=Path, required=True)
    parser.add_argument("--base-geometry-pickle", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--no-plot", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = run(
        tunefree_json=args.tunefree_json,
        base_geometry_pickle=args.base_geometry_pickle,
        output_dir=args.output_dir,
        plot=not args.no_plot,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
