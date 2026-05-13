"""Spline-quad topology for the self-intersecting subface partition.

The base 16-quad partition writes face/edge B-splines that the GLL mesher
consumes (``topology/edges/E*`` and
``topology/faces/F*/spline_face/sstruct_sides``).  The self-intersecting
partition refines each base quad into either two (non-center) or four (center)
subfaces; geometrically every subface is still a 4-sided spline-quad, but the
public ``partition.h5`` only stores them as sampled polygons.

This module re-emits the subface partition in the same H5 schema as
``partition_base.h5`` so the GLL mesher can consume it directly.  Each cut
endpoint splits its parent edge into two sub-edges; each consecutive midpoint
pair becomes a cut edge, and the two center-face cut segments are further
split at their figure-8 intersection point.  The resulting topology has 84
(ITER) or 66 (AUG) 4-sided spline faces.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.interpolate import BSpline, make_interp_spline

from .xpoint.self_intersecting import (
    build_interp_spline,
    edge_use_faces,
    infer_segment_face,
    line_intersection,
    self_intersecting_order,
)


def _line_bspline(p0: np.ndarray, p1: np.ndarray) -> BSpline:
    return BSpline(
        np.array([0.0, 0.0, 1.0, 1.0]),
        np.array([p0, p1], dtype=float),
        1,
        extrapolate=False,
    )


def _reparam_bspline(curve: BSpline, u_start: float, u_end: float, *, n_samples: int = 200) -> BSpline:
    """Clip ``curve`` to the parameter window [u_start, u_end] (possibly reversed) and reparameterize to [0, 1].

    Degree-1 curves are clipped exactly as line segments; higher-degree curves
    are densely sampled and refit at the same degree.
    """
    u_start = float(u_start)
    u_end = float(u_end)
    if abs(u_end - u_start) < 1.0e-14:
        raise ValueError(f"degenerate edge segment: u_start={u_start}, u_end={u_end}")
    if curve.k == 1:
        p_start = np.asarray(curve(u_start), dtype=float)
        p_end = np.asarray(curve(u_end), dtype=float)
        return _line_bspline(p_start, p_end)
    u = np.linspace(u_start, u_end, n_samples)
    pts = np.asarray(curve(u), dtype=float)
    s = np.linspace(0.0, 1.0, n_samples)
    return make_interp_spline(s, pts, k=int(curve.k), axis=0)


_SIDE_NAMES = ("j_min", "i_max", "j_max", "i_min")


def _sub_edge_for_corner(
    edge_split_map: dict[str, tuple[str, str]],
    parent_edge: str,
    parent_orientation: int,
    side_of_cut: str,
) -> tuple[str, int]:
    """Pick the half of a split edge that lies on a given side of the cut endpoint.

    ``side_of_cut`` is "pre" for the part of the edge from the side's CW start
    corner up to the cut endpoint, and "post" for the part from the cut endpoint
    to the side's CW end corner.  This combines with the edge's orientation
    inside the face to select either the ``_a`` (parameter [0, u]) or ``_b``
    (parameter [u, 1]) half.
    """

    pre_name, post_name = edge_split_map[parent_edge]
    if parent_orientation > 0:
        # CW along side = forward along edge.  pre corner = E(0), post corner = E(1).
        if side_of_cut == "pre":
            return pre_name, +1
        return post_name, +1
    # CW along side = reversed along edge.  pre corner = E(1), post corner = E(0).
    if side_of_cut == "pre":
        return post_name, -1
    return pre_name, -1


def _full_side_edge(parent_edge: str, parent_orientation: int) -> tuple[str, int]:
    return parent_edge, int(parent_orientation)


def _segment_parameter_window(knots: np.ndarray, segment_index: int) -> tuple[float, float]:
    return float(knots[segment_index]), float(knots[segment_index + 1])


def _polyline_arclength_fraction_at_index(polyline: np.ndarray, i: int, t: float) -> float:
    """Fraction of the polyline arclength up to index ``i + t`` for ``t in [0, 1]``."""
    seg_lengths = np.linalg.norm(np.diff(polyline, axis=0), axis=1)
    total = float(seg_lengths.sum())
    if total <= 0.0:
        return 0.0
    cum = np.r_[0.0, np.cumsum(seg_lengths)]
    return float((cum[i] + t * seg_lengths[i]) / total)


def _write_edge(group: h5py.Group, curve: BSpline, *, source: str) -> None:
    knots = np.asarray(curve.t, dtype=float)
    ctrl = np.asarray(curve.c, dtype=float)
    sample_u = np.linspace(0.0, 1.0, 400)
    sample_xy = np.asarray(curve(sample_u), dtype=float)
    group.create_dataset("control_points", data=ctrl)
    group.create_dataset("knots", data=knots)
    group.create_dataset("sample_u", data=sample_u)
    group.create_dataset("sample_xy", data=sample_xy)
    group.create_dataset(
        "metadata_json",
        data=json.dumps({"source": source}, indent=2),
        dtype=h5py.string_dtype("utf-8"),
    )
    group.attrs["degree"] = int(curve.k)
    group.attrs["domain"] = np.array([0.0, 1.0], dtype=float)


def _write_face(
    group: h5py.Group,
    sides: list[tuple[str, int]],
    *,
    parent_face: str,
    local_index: int,
) -> None:
    """Write a 4-sided spline face.  ``sides[i] = (edge_name, orientation)``."""
    if len(sides) != 4:
        raise ValueError(f"expected 4 sides, got {len(sides)}: {sides}")
    group.attrs["preferred_mesh_representation"] = "spline_face"
    group.attrs["spline_face_path"] = f"/topology/faces/{group.name.rsplit('/', 1)[-1]}/spline_face"
    spline_face = group.create_group("spline_face")
    spline_face.attrs["description"] = (
        "Face-local oriented BSpline side references derived from the "
        "self-intersecting subface partition."
    )
    spline_face.attrs["schema"] = "spectrax.spline_face.v1"
    spline_face.create_dataset(
        "metadata_json",
        data=json.dumps({"parent_face": parent_face, "local_index": int(local_index)}, indent=2),
        dtype=h5py.string_dtype("utf-8"),
    )
    sstruct = spline_face.create_group("sstruct_sides")
    clockwise = spline_face.create_group("clockwise_sides")
    for i, (edge_name, orientation) in enumerate(sides):
        side = sstruct.create_group(f"side_{i}")
        side.attrs["edge"] = edge_name
        side.attrs["edge_path"] = f"/topology/edges/{edge_name}"
        side.attrs["orientation"] = np.int64(orientation)
        side.attrs["side_index"] = np.int64(i)
        side.attrs["side_name"] = _SIDE_NAMES[i]
        cw = clockwise.create_group(f"side_{i}")
        cw.attrs["edge"] = edge_name
        cw.attrs["orientation"] = np.int64(orientation)
        cw.attrs["side_index"] = np.int64(i)


def _face_side_of_label(face_meta: dict[str, Any], label_record: dict[str, Any]) -> int:
    edge_target = label_record["edge"]
    for side_index, spec in enumerate(face_meta["edges_clockwise"]):
        if spec["edge"] == edge_target:
            return side_index
    raise RuntimeError(f"label edge {edge_target} not found in face")


def _opposite_side(side_index: int) -> int:
    return (side_index + 2) % 4


def _adjacent_side_cw(side_index: int) -> int:
    return (side_index + 1) % 4


def _adjacent_side_ccw(side_index: int) -> int:
    return (side_index - 1) % 4


def build_subface_topology(
    base_geometry: dict[str, Any],
    midpoint_records: list[dict[str, Any]],
    *,
    output_h5: Path,
) -> dict[str, Any]:
    """Write a spline-quad H5 for the self-intersecting subface partition.

    ``base_geometry`` is the loaded ``faces_16.pkl`` (with ``vertices``,
    ``edges`` (BSpline objects), ``faces`` (sampled polygons), and
    ``metadata``).  ``midpoint_records`` is the list emitted by
    :func:`partition.midpoints.build_midpoint_records` (each entry has
    ``label``, ``edge``, ``parameter``, ``xy``, ``group``).
    """

    base_edges: dict[str, BSpline] = base_geometry["edges"]
    base_face_meta: dict[str, Any] = base_geometry["metadata"]["faces"]
    base_edge_meta: dict[str, Any] = base_geometry["metadata"]["edges"]

    records_by_label = {rec["label"]: rec for rec in midpoint_records}
    summary_groups = {
        "ring_labels": sorted(
            (rec["label"] for rec in midpoint_records if rec["group"] == "ring_cut"),
            key=lambda lbl: int(lbl[1:]),
        ),
        "divertor_labels": [],
    }
    # Reconstruct the same ``self_intersecting_order`` the partition pipeline uses.
    tunefree_like = {
        "summary": {
            "divertor_labels": _divertor_label_order(midpoint_records),
            "ring_labels": summary_groups["ring_labels"],
        },
    }
    order = self_intersecting_order(tunefree_like)

    points_by_label = {label: np.asarray(records_by_label[label]["xy"], dtype=float) for label in order}
    spline, knots = build_interp_spline(points_by_label, order)

    # Identify which base face each consecutive midpoint pair lies in.
    label_to_edge = {rec["label"]: rec["edge"] for rec in midpoint_records}
    segments = []
    for index, (a, b) in enumerate(zip(order[:-1], order[1:])):
        face = infer_segment_face(
            type("Geom", (), {"metadata": base_geometry["metadata"]}),
            label_to_edge,
            a,
            b,
        )
        segments.append({"index": index, "start": a, "end": b, "parent_face": face})

    face_to_segments: dict[str, list[dict[str, Any]]] = {}
    for seg in segments:
        face_to_segments.setdefault(seg["parent_face"], []).append(seg)

    center_candidates = [face for face, segs in face_to_segments.items() if len(segs) == 2]
    if len(center_candidates) != 1:
        raise RuntimeError(f"expected exactly one center face with two cut segments, got {center_candidates}")
    center_face = center_candidates[0]

    # ------------------------------------------------------------------
    # 1. Split each "active" base edge at its cut endpoint.
    # ------------------------------------------------------------------
    edge_split_points: dict[str, float] = {}
    for rec in midpoint_records:
        edge_name = rec["edge"]
        if edge_name in edge_split_points:
            existing = edge_split_points[edge_name]
            if abs(existing - rec["parameter"]) > 1.0e-9:
                raise RuntimeError(
                    f"edge {edge_name} carries two distinct cut endpoints; per-face splitter would need extension"
                )
            continue
        edge_split_points[edge_name] = float(rec["parameter"])

    new_edges: dict[str, BSpline] = {}
    edge_split_map: dict[str, tuple[str, str]] = {}
    edge_sources: dict[str, str] = {}
    for edge_name, u_split in edge_split_points.items():
        parent_curve = base_edges[edge_name]
        pre = _reparam_bspline(parent_curve, 0.0, u_split)
        post = _reparam_bspline(parent_curve, u_split, 1.0)
        pre_name = f"{edge_name}_a"
        post_name = f"{edge_name}_b"
        new_edges[pre_name] = pre
        new_edges[post_name] = post
        edge_sources[pre_name] = f"split({edge_name})[0,{u_split:.6f}]"
        edge_sources[post_name] = f"split({edge_name})[{u_split:.6f},1]"
        edge_split_map[edge_name] = (pre_name, post_name)
    for edge_name, curve in base_edges.items():
        if edge_name in edge_split_points:
            continue
        new_edges[edge_name] = curve
        edge_sources[edge_name] = f"base_edge({edge_name})"

    # ------------------------------------------------------------------
    # 2. Promote each midpoint-spline segment to a cut edge.
    # ------------------------------------------------------------------
    cut_edge_for_segment: dict[int, str] = {}
    cut_segment_polylines: dict[int, np.ndarray] = {}
    for seg in segments:
        u_start, u_end = _segment_parameter_window(knots, seg["index"])
        cut_curve = _reparam_bspline(spline, u_start, u_end)
        cut_name = f"C_{seg['index']:02d}"
        new_edges[cut_name] = cut_curve
        edge_sources[cut_name] = f"midpoint_spline[{seg['start']}->{seg['end']}]"
        cut_edge_for_segment[seg["index"]] = cut_name
        sampled = np.asarray(cut_curve(np.linspace(0.0, 1.0, 200)), dtype=float)
        cut_segment_polylines[seg["index"]] = sampled

    # ------------------------------------------------------------------
    # 3. For the center face, split the two cut segments at their figure-8 intersection.
    # ------------------------------------------------------------------
    center_segs = face_to_segments[center_face]
    seg_a, seg_b = center_segs
    poly_a = cut_segment_polylines[seg_a["index"]]
    poly_b = cut_segment_polylines[seg_b["index"]]
    intersection_point, ia, ja, t_a, t_b = _polyline_self_intersection(poly_a, poly_b)
    cut_a_pre_name = f"C_{seg_a['index']:02d}_a"
    cut_a_post_name = f"C_{seg_a['index']:02d}_b"
    cut_b_pre_name = f"C_{seg_b['index']:02d}_a"
    cut_b_post_name = f"C_{seg_b['index']:02d}_b"
    cut_a_full = new_edges.pop(cut_edge_for_segment[seg_a["index"]])
    cut_b_full = new_edges.pop(cut_edge_for_segment[seg_b["index"]])
    # Re-parameterize using the underlying segment of the midpoint spline so the
    # split happens in spline parameter space, not polyline arclength space.
    u_seg_a = _segment_parameter_window(knots, seg_a["index"])
    u_seg_b = _segment_parameter_window(knots, seg_b["index"])
    u_split_a = u_seg_a[0] + t_a * (u_seg_a[1] - u_seg_a[0])
    u_split_b = u_seg_b[0] + t_b * (u_seg_b[1] - u_seg_b[0])
    new_edges[cut_a_pre_name] = _reparam_bspline(spline, u_seg_a[0], u_split_a)
    new_edges[cut_a_post_name] = _reparam_bspline(spline, u_split_a, u_seg_a[1])
    new_edges[cut_b_pre_name] = _reparam_bspline(spline, u_seg_b[0], u_split_b)
    new_edges[cut_b_post_name] = _reparam_bspline(spline, u_split_b, u_seg_b[1])
    edge_sources[cut_a_pre_name] = f"midpoint_spline[{seg_a['start']}->P]"
    edge_sources[cut_a_post_name] = f"midpoint_spline[P->{seg_a['end']}]"
    edge_sources[cut_b_pre_name] = f"midpoint_spline[{seg_b['start']}->P]"
    edge_sources[cut_b_post_name] = f"midpoint_spline[P->{seg_b['end']}]"

    # ------------------------------------------------------------------
    # 4. Build subfaces.
    # ------------------------------------------------------------------
    subfaces: list[dict[str, Any]] = []

    for face_id in sorted(base_face_meta.keys(), key=lambda f: int(f[1:])):
        face_meta = base_face_meta[face_id]
        face_segs = face_to_segments.get(face_id, [])
        if face_id == center_face:
            new_subfaces = _center_face_subfaces(
                face_id=face_id,
                face_meta=face_meta,
                segments=face_segs,
                records_by_label=records_by_label,
                edge_split_map=edge_split_map,
                cut_a_pre=cut_a_pre_name,
                cut_a_post=cut_a_post_name,
                cut_b_pre=cut_b_pre_name,
                cut_b_post=cut_b_post_name,
                seg_a=seg_a,
                seg_b=seg_b,
            )
        elif len(face_segs) == 1:
            new_subfaces = _one_cut_face_subfaces(
                face_id=face_id,
                face_meta=face_meta,
                segment=face_segs[0],
                records_by_label=records_by_label,
                edge_split_map=edge_split_map,
                cut_edge_for_segment=cut_edge_for_segment,
            )
        else:
            raise RuntimeError(f"face {face_id} has {len(face_segs)} cut segments, expected 0, 1, or 2")
        subfaces.extend(new_subfaces)

    # ------------------------------------------------------------------
    # 5. Write H5.
    # ------------------------------------------------------------------
    output_h5.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output_h5, "w") as h5:
        h5.attrs["schema"] = "spectrax.partition.subface_spline_topology.v1"
        h5.attrs["base_n_faces"] = len(base_face_meta)
        h5.attrs["n_subfaces"] = len(subfaces)
        h5.attrs["center_face"] = center_face
        topology = h5.create_group("topology")
        edges_group = topology.create_group("edges")
        for edge_name, curve in new_edges.items():
            eg = edges_group.create_group(edge_name)
            _write_edge(eg, curve, source=edge_sources.get(edge_name, "unknown"))
        faces_group = topology.create_group("faces")
        for subface in subfaces:
            fg = faces_group.create_group(subface["name"])
            _write_face(fg, subface["sides"], parent_face=subface["parent_face"], local_index=subface["local_index"])
            fg.attrs["parent_face"] = subface["parent_face"]
            fg.attrs["local_index"] = np.int64(subface["local_index"])
        h5.create_dataset(
            "intersection_point_xy",
            data=np.asarray(intersection_point, dtype=float),
        )

    return {
        "output_h5": str(output_h5),
        "n_edges": len(new_edges),
        "n_subfaces": len(subfaces),
        "center_face": center_face,
        "intersection_point": list(map(float, intersection_point)),
    }


def _divertor_label_order(midpoint_records: list[dict[str, Any]]) -> list[str]:
    """Reconstruct ``divertor_labels`` summary entry used by ``self_intersecting_order``."""
    by_group: dict[str, list[str]] = {}
    for rec in midpoint_records:
        by_group.setdefault(rec["group"], []).append(rec["label"])
    for key in by_group:
        by_group[key].sort(key=lambda lbl: int(lbl[1:]))
    divertor: list[str] = []
    divertor.extend(by_group.get("left_divertor_endpoint", ["k0"]))
    divertor.extend(by_group.get("left_divertor_internal", []))
    divertor.extend([lbl for lbl in by_group.get("center_quad_edge", []) if lbl == "k1"])
    divertor.extend([lbl for lbl in by_group.get("center_quad_edge", []) if lbl == "k2"])
    divertor.extend(by_group.get("right_divertor_internal", []))
    divertor.extend(by_group.get("right_divertor_endpoint", ["k3"]))
    return divertor


def _polyline_self_intersection(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, int, int, float, float]:
    """Find the (first non-endpoint) intersection of two polylines.

    Returns ``(point, ia, ib, t_a, t_b)`` where ``ia, ib`` are the segment
    indices of ``a`` and ``b`` containing the hit and ``t_a, t_b`` are the
    fractional positions within those segments.
    """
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
            best = (point, i, j, ta, tb)
            break
        if best is not None:
            break
    if best is None:
        raise RuntimeError("could not find center cut self-intersection")
    point, ia, ib, ta, tb = best
    # Convert to fractional arclength along the polyline (which we treat as the
    # spline parameter window in [0, 1]).
    t_a_global = _polyline_arclength_fraction_at_index(a, ia, ta)
    t_b_global = _polyline_arclength_fraction_at_index(b, ib, tb)
    return np.asarray(point, dtype=float), ia, ib, float(t_a_global), float(t_b_global)


def _one_cut_face_subfaces(
    *,
    face_id: str,
    face_meta: dict[str, Any],
    segment: dict[str, Any],
    records_by_label: dict[str, dict[str, Any]],
    edge_split_map: dict[str, tuple[str, str]],
    cut_edge_for_segment: dict[int, str],
) -> list[dict[str, Any]]:
    start_label = segment["start"]
    end_label = segment["end"]
    start_rec = records_by_label[start_label]
    end_rec = records_by_label[end_label]
    side_start = _face_side_of_label(face_meta, start_rec)
    side_end = _face_side_of_label(face_meta, end_rec)
    if side_end != _opposite_side(side_start):
        raise RuntimeError(
            f"face {face_id} cut from side {side_start} to side {side_end}; expected opposite sides"
        )

    cw_side_a = _adjacent_side_cw(side_start)  # full side between cut start and end (CW path)
    cw_side_b = _adjacent_side_cw(side_end)  # full side on the other CW path

    spec_start = face_meta["edges_clockwise"][side_start]
    spec_end = face_meta["edges_clockwise"][side_end]
    spec_cw_a = face_meta["edges_clockwise"][cw_side_a]
    spec_cw_b = face_meta["edges_clockwise"][cw_side_b]

    cut_edge_name = cut_edge_for_segment[segment["index"]]

    # Subface 0: CW from k_start, traverses side_start (k_start -> next corner),
    # cw_side_a (full), side_end (corner -> k_end), then cut reversed.
    sub_0_sides = [
        _sub_edge_for_corner(edge_split_map, spec_start["edge"], spec_start["orientation"], side_of_cut="post"),
        _full_side_edge(spec_cw_a["edge"], spec_cw_a["orientation"]),
        _sub_edge_for_corner(edge_split_map, spec_end["edge"], spec_end["orientation"], side_of_cut="pre"),
        (cut_edge_name, -1),
    ]
    # Subface 1: CW from k_end through cw_side_b back to k_start, then cut forward.
    sub_1_sides = [
        _sub_edge_for_corner(edge_split_map, spec_end["edge"], spec_end["orientation"], side_of_cut="post"),
        _full_side_edge(spec_cw_b["edge"], spec_cw_b["orientation"]),
        _sub_edge_for_corner(edge_split_map, spec_start["edge"], spec_start["orientation"], side_of_cut="pre"),
        (cut_edge_name, +1),
    ]
    return [
        {"name": f"{face_id}_S0", "sides": sub_0_sides, "parent_face": face_id, "local_index": 0},
        {"name": f"{face_id}_S1", "sides": sub_1_sides, "parent_face": face_id, "local_index": 1},
    ]


def _center_face_subfaces(
    *,
    face_id: str,
    face_meta: dict[str, Any],
    segments: list[dict[str, Any]],
    records_by_label: dict[str, dict[str, Any]],
    edge_split_map: dict[str, tuple[str, str]],
    cut_a_pre: str,
    cut_a_post: str,
    cut_b_pre: str,
    cut_b_post: str,
    seg_a: dict[str, Any],
    seg_b: dict[str, Any],
) -> list[dict[str, Any]]:
    if len(segments) != 2:
        raise RuntimeError(f"center face {face_id} expects two cut segments, got {len(segments)}")

    side_a_start = _face_side_of_label(face_meta, records_by_label[seg_a["start"]])
    side_a_end = _face_side_of_label(face_meta, records_by_label[seg_a["end"]])
    side_b_start = _face_side_of_label(face_meta, records_by_label[seg_b["start"]])
    side_b_end = _face_side_of_label(face_meta, records_by_label[seg_b["end"]])
    if side_a_end != _opposite_side(side_a_start):
        raise RuntimeError("center face cut a does not connect opposite sides")
    if side_b_end != _opposite_side(side_b_start):
        raise RuntimeError("center face cut b does not connect opposite sides")

    # Map each side index to (label_present_on_that_side, cut_half_to_P, cut_half_from_P).
    # We follow the CW order of sides: side 0, 1, 2, 3.  For each adjacent pair
    # (side i, side i+1) there is one corner subface containing the parent
    # corner between them.
    side_to_label = {
        side_a_start: seg_a["start"],
        side_a_end: seg_a["end"],
        side_b_start: seg_b["start"],
        side_b_end: seg_b["end"],
    }
    # cut_half identification: walking from each label "inward" along its cut
    # ends at the intersection P.  Choose the half of the cut that runs from
    # the label to P (always the "_a" half because cuts go from seg_X['start']
    # to seg_X['end'], split at P partway through).
    cut_half_to_P: dict[str, tuple[str, int]] = {
        seg_a["start"]: (cut_a_pre, +1),   # k_a_start -> P
        seg_a["end"]: (cut_a_post, -1),    # k_a_end -> P (cut_a_post is P -> k_a_end forward; reversed)
        seg_b["start"]: (cut_b_pre, +1),
        seg_b["end"]: (cut_b_post, -1),
    }
    cut_half_from_P: dict[str, tuple[str, int]] = {
        seg_a["start"]: (cut_a_pre, -1),   # P -> k_a_start  (reversed of cut_a_pre)
        seg_a["end"]: (cut_a_post, +1),    # P -> k_a_end (cut_a_post forward)
        seg_b["start"]: (cut_b_pre, -1),
        seg_b["end"]: (cut_b_post, +1),
    }

    subfaces: list[dict[str, Any]] = []
    for corner_side in range(4):
        label_at_side = side_to_label[corner_side]
        next_side = _adjacent_side_cw(corner_side)
        label_at_next_side = side_to_label[next_side]
        spec_corner = face_meta["edges_clockwise"][corner_side]
        spec_next = face_meta["edges_clockwise"][next_side]

        # CW traversal of subface:
        # 1. half of side ``corner_side`` from label_at_side to the corner.
        side_corner_post = _sub_edge_for_corner(
            edge_split_map, spec_corner["edge"], spec_corner["orientation"], side_of_cut="post"
        )
        # 2. half of side ``next_side`` from the corner to label_at_next_side.
        side_next_pre = _sub_edge_for_corner(
            edge_split_map, spec_next["edge"], spec_next["orientation"], side_of_cut="pre"
        )
        # 3. cut half from label_at_next_side to P.
        cut_to_P = cut_half_to_P[label_at_next_side]
        # 4. cut half from P to label_at_side.
        cut_from_P = cut_half_from_P[label_at_side]

        sides = [side_corner_post, side_next_pre, cut_to_P, cut_from_P]
        subfaces.append(
            {
                "name": f"{face_id}_C{corner_side}",
                "sides": sides,
                "parent_face": face_id,
                "local_index": corner_side,
            }
        )
    return subfaces
