"""Face packaging, logical orientations, and SStruct topology metadata."""

from __future__ import annotations

from typing import Any
import pickle

from .cad import reparameterize
from .common import OutputPaths, as_jsonable, line_bspline, natural_face_key, signed_area, write_json
from .io import write_step
from ..cuts import project_outer_breaks_to_inner_normals
from ..divertor import build_divertor_breaks
from ..ring import (
    smooth_strip_area_breaks,
    strip_area_metrics,
)
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import make_interp_spline

def sample_oriented(curve, orientation, n=300):
    u = np.linspace(0.0, 1.0, n)
    if orientation < 0:
        u = u[::-1]
    return curve(u)


SSTRUCT_SIDE_LABELS = ("j_min", "i_max", "j_max", "i_min")


def wrap_parameter(u):
    values = np.asarray(u, dtype=float)
    wrapped = values.copy()
    mask = (wrapped < 0.0) | (wrapped > 1.0)
    wrapped = np.where(mask, np.mod(wrapped, 1.0), wrapped)
    if np.isscalar(u):
        return float(wrapped)
    return wrapped


def curve_value(curve, u):
    return curve(wrap_parameter(u))


def curve_derivative_value(curve, u):
    return curve.derivative(1)(wrap_parameter(u))


def reparameterize_unwrapped(source, u0: float, u1: float, n_samples: int = 180):
    t = np.linspace(0.0, 1.0, n_samples)
    u = float(u0) + (float(u1) - float(u0)) * t
    values = curve_value(source, u)
    du_dt = float(u1) - float(u0)
    return make_interp_spline(
        t,
        values,
        k=min(3, n_samples - 1),
        bc_type=(
            [(1, curve_derivative_value(source, float(u0)) * du_dt)],
            [(1, curve_derivative_value(source, float(u1)) * du_dt)],
        ),
    )


def _logical_transform_new_to_old(transform: int, i: int, j: int, n: int = 8) -> tuple[int, int]:
    transforms = (
        (i, j),
        (j, n - i),
        (n - i, n - j),
        (n - j, i),
        (n - i, j),
        (i, n - j),
        (j, i),
        (n - j, n - i),
    )
    return transforms[transform]


def _side_from_directed_points(a: tuple[int, int], b: tuple[int, int], n: int = 8) -> tuple[int, int]:
    old_sides = (
        ((0, 0), (n, 0)),
        ((n, 0), (n, n)),
        ((n, n), (0, n)),
        ((0, n), (0, 0)),
    )
    for side, (start, end) in enumerate(old_sides):
        if a == start and b == end:
            return side, +1
        if a == end and b == start:
            return side, -1
    raise ValueError(f"logical transform did not map a side to a side: {a} -> {b}")


def sstruct_side_map(transform: int) -> list[tuple[int, int]]:
    """Return [(old_side, direction_sign), ...] for new logical sides."""
    n = 8
    new_side_endpoints = (
        ((0, 0), (n, 0)),
        ((n, 0), (n, n)),
        ((n, n), (0, n)),
        ((0, n), (0, 0)),
    )
    mapping = []
    for start, end in new_side_endpoints:
        old_start = _logical_transform_new_to_old(transform, *start, n=n)
        old_end = _logical_transform_new_to_old(transform, *end, n=n)
        mapping.append(_side_from_directed_points(old_start, old_end, n=n))
    return mapping


def transform_face_spec_for_sstruct(spec, transform: int):
    mapped = []
    for side, (old_side, sign) in enumerate(sstruct_side_map(transform)):
        edge, orientation = spec[old_side]
        mapped.append({"side": SSTRUCT_SIDE_LABELS[side], "edge": edge, "orientation": int(orientation * sign)})
    return mapped


def choose_sstruct_face_transforms(face_specs: dict[str, list[tuple[str, int]]]) -> tuple[dict[str, int], dict[str, Any]]:
    """Choose per-face logical transforms that minimize SStruct-unfriendly interfaces.

    The transform is geometry metadata only; it is consumed by the mesh generator
    as the logical side order.  The CAD/clockwise face definition remains intact.
    """
    face_ids = sorted(face_specs, key=natural_face_key)
    face_index = {face: i for i, face in enumerate(face_ids)}
    maps = [sstruct_side_map(transform) for transform in range(8)]
    old_to_new = []
    for mapping in maps:
        inverse = [0, 0, 0, 0]
        for new_side, (old_side, _) in enumerate(mapping):
            inverse[old_side] = new_side
        old_to_new.append(inverse)

    edge_uses: dict[str, list[tuple[str, int]]] = {}
    for face, spec in face_specs.items():
        for old_side, (edge, _) in enumerate(spec):
            edge_uses.setdefault(edge, []).append((face, old_side))
    interfaces = [(edge, uses[0], uses[1]) for edge, uses in edge_uses.items() if len(uses) == 2]

    # First solve the dimension-parity problem exactly.  This is tiny for our
    # 16-face tokamak decomposition and avoids doing anything per mesh point.
    best_mask = 0
    best_cross_dim = len(interfaces) + 1
    if len(face_ids) <= 24:
        for mask in range(1 << len(face_ids)):
            cross_dim = 0
            for _, (face_a, side_a), (face_b, side_b) in interfaces:
                parity_a = (side_a & 1) ^ ((mask >> face_index[face_a]) & 1)
                parity_b = (side_b & 1) ^ ((mask >> face_index[face_b]) & 1)
                cross_dim += int(parity_a != parity_b)
            if cross_dim < best_cross_dim:
                best_cross_dim = cross_dim
                best_mask = mask
                if cross_dim == 0:
                    break
    else:
        best_cross_dim = 0
        best_mask = 0

    allowed = {
        face: [
            transform
            for transform in range(8)
            if (old_to_new[transform][0] & 1) == ((best_mask >> face_index[face]) & 1)
        ]
        for face in face_ids
    }
    transforms = {face: allowed[face][0] for face in face_ids}

    def interface_records(candidate: dict[str, int]) -> list[dict[str, Any]]:
        records = []
        for edge, (face_a, side_a), (face_b, side_b) in interfaces:
            logical_a = old_to_new[candidate[face_a]][side_a]
            logical_b = old_to_new[candidate[face_b]][side_b]
            cross_dim = (logical_a & 1) != (logical_b & 1)
            opposite = (not cross_dim) and ((logical_b - logical_a) % 4 == 2)
            records.append(
                {
                    "edge": edge,
                    "face_a": face_a,
                    "side_a": SSTRUCT_SIDE_LABELS[logical_a],
                    "face_b": face_b,
                    "side_b": SSTRUCT_SIDE_LABELS[logical_b],
                    "same_logical_dimension": not cross_dim,
                    "opposite_sides": bool(opposite),
                }
            )
        return records

    def cost(candidate: dict[str, int]) -> tuple[int, int]:
        records = interface_records(candidate)
        cross_dim = sum(not record["same_logical_dimension"] for record in records)
        not_opposite = sum(record["same_logical_dimension"] and not record["opposite_sides"] for record in records)
        return cross_dim, not_opposite

    changed = True
    for _ in range(64):
        if not changed:
            break
        changed = False
        for face in face_ids:
            original = transforms[face]
            best_transform = original
            best_cost = cost(transforms)
            for transform in allowed[face]:
                transforms[face] = transform
                trial_cost = cost(transforms)
                if trial_cost < best_cost:
                    best_cost = trial_cost
                    best_transform = transform
            transforms[face] = best_transform
            changed |= best_transform != original

    records = interface_records(transforms)
    diagnostics = {
        "side_order": list(SSTRUCT_SIDE_LABELS),
        "transforms": transforms,
        "cross_dimension_interfaces": [record for record in records if not record["same_logical_dimension"]],
        "non_opposite_same_dimension_interfaces": [
            record for record in records if record["same_logical_dimension"] and not record["opposite_sides"]
        ],
        "n_cross_dimension_interfaces": sum(not record["same_logical_dimension"] for record in records),
        "n_non_opposite_same_dimension_interfaces": sum(
            record["same_logical_dimension"] and not record["opposite_sides"] for record in records
        ),
    }
    return transforms, diagnostics


def vertices_from_spec(edge_meta: dict[str, Any], spec) -> list[str]:
    verts = []
    for edge, orient in spec:
        meta = edge_meta[edge]
        verts.append(meta["start"] if orient > 0 else meta["end"])
    return verts


def package_faces(
    cad: dict[str, Any],
    quads: dict[str, Any],
    out: OutputPaths,
    make_plots: bool,
    write_step_file: bool,
    divertor_quads: int | None = None,
    center_edge_first_layer_fraction: float = 0.25,
) -> dict[str, Any]:
    if divertor_quads is not None and divertor_quads < 1:
        raise ValueError("divertor_quads must be >= 1 when explicitly supplied")
    base = dict(cad["curves"])
    if "ring_curves" in quads:
        base["L5"] = quads["ring_curves"]["L5"]
        base["L7"] = quads["ring_curves"]["L7"]
    qpts = cad["points"]
    qmeta = quads["metadata"]
    n_ring = int(qmeta["n_quads"])
    s_breaks = np.asarray([qmeta["cuts"][f"C{i}"]["s_on_L5"] for i in range(n_ring + 1)], dtype=float)
    t_breaks = np.asarray([qmeta["cuts"][f"C{i}"]["t_on_L7"] for i in range(n_ring + 1)], dtype=float)
    fixed_ring_indices = set(qmeta.get("cut_optimization", {}).get("fixed_interior_indices", []))
    fixed_ring_indices.update(qmeta.get("first_layer_center_quad_half_edge_constraint", {}).get("seed_cut_indices", []))
    s_breaks, t_breaks, ring_area_smoothing = smooth_strip_area_breaks(
        base["L5"],
        base["L7"],
        s_breaks,
        t_breaks,
        fixed_indices=fixed_ring_indices,
        label="ring",
    )
    ring_area_smoothed = bool(ring_area_smoothing.get("enabled") and ring_area_smoothing.get("success"))
    if ring_area_smoothed:
        ring_area_smoothing["after_smoothing"] = ring_area_smoothing.get("after", {})
        s_breaks, ring_projection = project_outer_breaks_to_inner_normals(
            base["L5"],
            base["L7"],
            s_breaks,
            t_breaks,
            fixed_indices=fixed_ring_indices,
            label="ring_area_smoothing_post_projection",
        )
        ring_area_smoothing["post_smoothing_projection"] = ring_projection
        ring_area_smoothing["after_projection"] = strip_area_metrics(base["L5"], base["L7"], s_breaks, t_breaks)
        ring_area_smoothing["after"] = ring_area_smoothing["after_projection"]

    vertices = {f"V{i}": np.asarray(qpts[f"q{i}"], dtype=float) for i in range(8)}
    vertex_meta = {f"V{i}": {"source": f"q{i}", "xy": vertices[f"V{i}"]} for i in range(8)}
    ring_orientation_name = qmeta.get("orientation", {}).get("selected", "")
    if "L5_reverse" in ring_orientation_name:
        ring_outer_start, ring_outer_end = "V6", "V5"
    else:
        ring_outer_start, ring_outer_end = "V5", "V6"
    ring_inner_start = ring_inner_end = "V7"
    ring_outer_vertices, ring_inner_vertices = [], []
    for i in range(n_ring + 1):
        if i == 0:
            a, b = ring_outer_start, ring_inner_start
        elif i == n_ring:
            a, b = ring_outer_end, ring_inner_end
        else:
            a = f"V{8 + i - 1}"
            b = f"V{8 + (n_ring - 1) + i - 1}"
            vertices[a] = np.asarray(curve_value(base["L5"], s_breaks[i]), dtype=float)
            vertices[b] = np.asarray(curve_value(base["L7"], t_breaks[i]), dtype=float)
            vertex_meta[a] = {"source": "L5", "parameter": s_breaks[i], "xy": vertices[a]}
            vertex_meta[b] = {"source": "L7", "parameter": t_breaks[i], "xy": vertices[b]}
        ring_outer_vertices.append(a)
        ring_inner_vertices.append(b)

    divertor = build_divertor_breaks(
        base,
        divertor_quads=divertor_quads,
        center_edge_first_layer_fraction=center_edge_first_layer_fraction,
    )
    left_outer_curve = divertor.left_outer_curve
    left_inner_curve = divertor.left_inner_curve
    right_outer_curve = divertor.right_outer_curve
    right_inner_curve = divertor.right_inner_curve
    divertor_auto = divertor.divertor_auto
    left_divertor_quads = divertor.left_divertor_quads
    right_divertor_quads = divertor.right_divertor_quads
    left_outer_breaks = divertor.left_outer_breaks
    left_inner_breaks = divertor.left_inner_breaks
    right_outer_breaks = divertor.right_outer_breaks
    right_inner_breaks = divertor.right_inner_breaks
    left_divertor_meta = divertor.left_divertor_meta
    right_divertor_meta = divertor.right_divertor_meta
    left_area_smoothing = divertor.left_area_smoothing
    right_area_smoothing = divertor.right_area_smoothing

    left_outer_vertices, left_inner_vertices = [], []
    right_outer_vertices, right_inner_vertices = [], []
    for i in range(max(left_divertor_quads, right_divertor_quads) + 1):
        if i <= left_divertor_quads:
            if i == 0:
                left_outer, left_inner = "V0", "V1"
            elif i == left_divertor_quads:
                left_outer, left_inner = "V6", "V2"
            else:
                left_outer = f"VDL{i}"
                left_inner = f"VDLI{i}"
                vertices[left_outer] = np.asarray(left_outer_curve(float(left_outer_breaks[i])), dtype=float)
                vertices[left_inner] = np.asarray(left_inner_curve(float(left_inner_breaks[i])), dtype=float)
                vertex_meta[left_outer] = {"source": "left_divertor_outer", "parameter": float(left_outer_breaks[i]), "xy": vertices[left_outer]}
                vertex_meta[left_inner] = {"source": "left_divertor_inner", "parameter": float(left_inner_breaks[i]), "xy": vertices[left_inner]}
            left_outer_vertices.append(left_outer)
            left_inner_vertices.append(left_inner)
        if i <= right_divertor_quads:
            if i == 0:
                right_outer, right_inner = "V2", "V5"
            elif i == right_divertor_quads:
                right_outer, right_inner = "V3", "V4"
            else:
                right_outer = f"VDR{i}"
                right_inner = f"VDRI{i}"
                vertices[right_outer] = np.asarray(right_outer_curve(float(right_outer_breaks[i])), dtype=float)
                vertices[right_inner] = np.asarray(right_inner_curve(float(right_inner_breaks[i])), dtype=float)
                vertex_meta[right_outer] = {"source": "right_divertor_outer", "parameter": float(right_outer_breaks[i]), "xy": vertices[right_outer]}
                vertex_meta[right_inner] = {"source": "right_divertor_inner", "parameter": float(right_inner_breaks[i]), "xy": vertices[right_inner]}
            right_outer_vertices.append(right_outer)
            right_inner_vertices.append(right_inner)

    edges, edge_meta = {}, {}

    def add_edge(name, curve, start, end, source):
        edges[name] = curve
        edge_meta[name] = {"source": source, "start": start, "end": end, "degree": int(curve.k), "uses": []}

    edge_counter = 0

    def next_edge_name():
        nonlocal edge_counter
        name = f"E{edge_counter}"
        edge_counter += 1
        return name

    left_cuts = []
    for i in range(left_divertor_quads + 1):
        if i == 0:
            curve, source = base["L0"], "L0"
        elif i == left_divertor_quads:
            curve, source = base["L8"], "L8"
        else:
            curve, source = line_bspline(vertices[left_outer_vertices[i]], vertices[left_inner_vertices[i]]), "left_divertor_cut"
        name = next_edge_name()
        add_edge(name, curve, left_outer_vertices[i], left_inner_vertices[i], source)
        left_cuts.append(name)
    left_inner_edges, left_outer_edges = [], []
    for i in range(left_divertor_quads):
        name = next_edge_name()
        add_edge(name, reparameterize(left_inner_curve, float(left_inner_breaks[i]), float(left_inner_breaks[i + 1])), left_inner_vertices[i], left_inner_vertices[i + 1], "left_divertor_inner_segment")
        left_inner_edges.append(name)
        name = next_edge_name()
        add_edge(name, reparameterize(left_outer_curve, float(left_outer_breaks[i + 1]), float(left_outer_breaks[i])), left_outer_vertices[i + 1], left_outer_vertices[i], "left_divertor_outer_segment")
        left_outer_edges.append(name)

    right_cuts = []
    for i in range(right_divertor_quads + 1):
        if i == 0:
            curve, source = base["L9"], "L9"
        elif i == right_divertor_quads:
            curve, source = base["L3"], "L3"
        else:
            curve, source = line_bspline(vertices[right_outer_vertices[i]], vertices[right_inner_vertices[i]]), "right_divertor_cut"
        name = next_edge_name()
        add_edge(name, curve, right_outer_vertices[i], right_inner_vertices[i], source)
        right_cuts.append(name)
    right_outer_edges, right_inner_edges = [], []
    for i in range(right_divertor_quads):
        name = next_edge_name()
        add_edge(name, reparameterize(right_outer_curve, float(right_outer_breaks[i]), float(right_outer_breaks[i + 1])), right_outer_vertices[i], right_outer_vertices[i + 1], "right_divertor_outer_segment")
        right_outer_edges.append(name)
        name = next_edge_name()
        add_edge(name, reparameterize(right_inner_curve, float(right_inner_breaks[i + 1]), float(right_inner_breaks[i])), right_inner_vertices[i + 1], right_inner_vertices[i], "right_divertor_inner_segment")
        right_inner_edges.append(name)

    ring_cuts = []
    for i in range(n_ring + 1):
        name = next_edge_name()
        cut_name = f"C{i}"
        cut_curve = quads.get("cuts", {}).get(cut_name)
        if ring_area_smoothed or cut_curve is None:
            cut_curve = line_bspline(vertices[ring_outer_vertices[i]], vertices[ring_inner_vertices[i]])
        add_edge(name, cut_curve, ring_outer_vertices[i], ring_inner_vertices[i], cut_name)
        ring_cuts.append(name)
    l5_edges = []
    for i in range(n_ring):
        name = next_edge_name()
        add_edge(name, reparameterize_unwrapped(base["L5"], s_breaks[i], s_breaks[i + 1]), ring_outer_vertices[i], ring_outer_vertices[i + 1], "L5_segment")
        l5_edges.append(name)
    l7_edges = []
    for i in range(n_ring):
        name = next_edge_name()
        add_edge(name, reparameterize_unwrapped(base["L7"], t_breaks[i], t_breaks[i + 1]), ring_inner_vertices[i], ring_inner_vertices[i + 1], "L7_segment")
        l7_edges.append(name)

    face_specs = {}
    face_counter = 0

    def next_face(spec):
        nonlocal face_counter
        name = f"F{face_counter}"
        face_counter += 1
        face_specs[name] = spec

    for i in range(left_divertor_quads):
        next_face([(left_cuts[i], +1), (left_inner_edges[i], +1), (left_cuts[i + 1], -1), (left_outer_edges[i], +1)])
    for i in range(right_divertor_quads):
        next_face([(right_outer_edges[i], +1), (right_cuts[i + 1], +1), (right_inner_edges[i], +1), (right_cuts[i], -1)])
    next_face([(left_cuts[-1], +1), (right_cuts[0], +1), (ring_cuts[-1], +1), (ring_cuts[0], -1)])
    for i in range(n_ring):
        next_face([(l5_edges[i], +1), (ring_cuts[i + 1], +1), (l7_edges[i], -1), (ring_cuts[i], -1)])

    sstruct_transforms, sstruct_diagnostics = choose_sstruct_face_transforms(face_specs)

    faces, face_meta = {}, {}
    for fname, spec in face_specs.items():
        parts = []
        for j, (ename, orient) in enumerate(spec):
            p = sample_oriented(edges[ename], orient, 300 if edge_meta[ename]["degree"] > 1 else 80)
            if j:
                p = p[1:]
            parts.append(p)
            edge_meta[ename]["uses"].append({"face": fname, "orientation": orient})
        poly = np.vstack(parts)
        faces[fname] = poly
        face_meta[fname] = {
            "vertices_clockwise": vertices_from_spec(edge_meta, spec),
            "edges_clockwise": [{"edge": e, "orientation": o} for e, o in spec],
            "edges_sstruct": transform_face_spec_for_sstruct(spec, sstruct_transforms[fname]),
            "sstruct_transform": int(sstruct_transforms[fname]),
            "signed_area": signed_area(poly),
            "area": abs(signed_area(poly)),
        }
    for ename, meta in edge_meta.items():
        meta["interface"] = len(meta["uses"]) == 2
        if meta["interface"]:
            meta["adjacent_faces"] = [u["face"] for u in meta["uses"]]

    metadata = {
        "format": "paccx_hypre.geometry.face_topology.v3",
        "parameters": {
            "ring_quads": n_ring,
            "divertor_quads": None if divertor_quads is None else int(divertor_quads),
            "divertor_quads_per_side": None if divertor_quads is None else int(divertor_quads),
            "left_divertor_quads": int(left_divertor_quads),
            "right_divertor_quads": int(right_divertor_quads),
            "divertor_auto": bool(divertor_auto),
            "center_edge_first_layer_fraction": float(center_edge_first_layer_fraction),
            "expected_faces": n_ring + left_divertor_quads + right_divertor_quads + 1,
        },
        "ring_endpoint_mapping": {
            "orientation": ring_orientation_name,
            "outer_start": ring_outer_start,
            "outer_end": ring_outer_end,
            "inner_start": ring_inner_start,
            "inner_end": ring_inner_end,
        },
        "area_smoothing": {
            "ring": ring_area_smoothing,
            "left_divertor": left_area_smoothing,
            "right_divertor": right_area_smoothing,
        },
        "divertor_optimization": {
            "left": left_divertor_meta,
            "right": right_divertor_meta,
        },
        "vertices": vertex_meta,
        "edges": edge_meta,
        "faces": face_meta,
        "interfaces": {k: v for k, v in edge_meta.items() if v["interface"]},
        "sstruct_logical_orientation": sstruct_diagnostics,
    }
    with out.faces_stem.with_suffix(".pkl").open("wb") as handle:
        pickle.dump({"vertices": vertices, "edges": edges, "faces": faces, "metadata": metadata}, handle)
    write_json(out.faces_stem.with_suffix(".json"), metadata)
    np.savez(out.faces_stem.with_suffix(".npz"), **vertices, **{k: c(np.linspace(0, 1, 300)) for k, c in edges.items()}, **faces)

    if write_step_file:
        write_step(edges, face_specs, out.faces_stem.with_suffix(".step"))

    if make_plots:
        fig, ax = plt.subplots(figsize=(10, 10), dpi=180)
        for ename, curve in edges.items():
            p = curve(np.linspace(0, 1, 220))
            ax.plot(p[:, 0], p[:, 1], "k-" if edge_meta[ename]["source"].startswith("C") else "C0-", lw=1.1)
            ax.text(p[len(p) // 2, 0], p[len(p) // 2, 1], ename, fontsize=6)
        for fname, poly in faces.items():
            center = poly.mean(axis=0)
            ax.text(center[0], center[1], f"{fname}\n{face_meta[fname]['area']:.4f}", ha="center", va="center", fontsize=7)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, lw=0.35)
        ax.set_title(f"{len(face_specs)} clockwise quadrilateral faces")
        fig.tight_layout()
        fig.savefig(out.faces_stem.with_suffix(".png"))
        plt.close(fig)

    return {"vertices": vertices, "edges": edges, "faces": faces, "metadata": metadata}
